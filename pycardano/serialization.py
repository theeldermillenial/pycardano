"""Defines CBOR serialization interfaces and provides useful serialization classes."""

from __future__ import annotations

import json
import os
import re
import threading
import types
import typing
from collections import OrderedDict, UserList, defaultdict
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field, fields
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from functools import partial, wraps
from inspect import getfullargspec, isclass
from io import BytesIO
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    Generic,
    Iterable,
    Iterator,
    List,
    Optional,
    Type,
    TypeVar,
    Union,
    cast,
    get_type_hints,
)
from weakref import WeakKeyDictionary

from cbor2 import CBOREncoder, CBORSimpleValue, CBORTag
from cbor2 import dumps as _cbor2_dumps
from cbor2 import undefined
from frozenlist import FrozenList
from pprintpp import pformat
from typeguard import typeguard_ignore

from pycardano._strict import (
    RECD,
    SUM,
    BigNum,
    IndefiniteBigNum,
    check_arity,
    check_tag,
    decode_context,
    decode_negative_bignum,
    decode_positive_bignum,
    decode_rational,
    decoding_cbor,
    decoding_protocol_version,
    recd,
    size_mismatch,
)
from pycardano.cbor import FrozenDict, cbor2
from pycardano.exception import DeserializeException, SerializeException
from pycardano.types import check_type, typechecked

__all__ = [
    "default_encoder",
    "Indefinite",
    "IndefiniteList",
    "IndefiniteFrozenList",
    "IndefiniteString",
    "IndefiniteByteString",
    "IndefiniteTextString",
    "IndefiniteDict",
    "IndefiniteFrozenDict",
    "DuplicateKeyMap",
    "resolve_duplicate_keys",
    "CBORDeserializeException",
    "Primitive",
    "CBORBase",
    "CBORSerializable",
    "ArrayCBORSerializable",
    "MapCBORSerializable",
    "DictCBORSerializable",
    "RawCBOR",
    "MemoList",
    "original_cbor",
    "decode_context",
    "list_hook",
    "limit_primitive_type",
    "OrderedSet",
    "NonEmptyOrderedSet",
    "CodedSerializable",
    "loads",
    "dumps",
    "ENCODERS",
]

T = TypeVar("T")

# Scalar leaf types that (de)serialize to themselves — the large majority of nodes
# in a typical tree. A single membership test replaces an ``isinstance`` cascade on
# the hot path. ``type(None)`` covers ``None``.
_SCALAR_TYPES = frozenset({int, str, bytes, bool, float, type(None)})


def _identity(x):
    return x


class Indefinite:
    """Marker for a value whose CBOR encoding used an indefinite-length header.

    The choice between a definite and an indefinite header is part of the encoding,
    and therefore part of every hash computed over it, so PyCardano carries it on the
    decoded value instead of discarding it.
    """


class CBORDeserializeException(DeserializeException, cbor2.CBORDecodeError):
    """The payload is not CBOR that :func:`loads` accepts.

    Raised for malformed input and for rejected duplicate map keys. It derives from
    both :class:`DeserializeException` and ``cbor2.CBORDecodeError`` so callers that
    catch either keep working.
    """


class IndefiniteList(Indefinite, UserList):
    # Original bytes when decoded as a hashed collection (see ``_Memo``).
    _cbor_memo: Optional[_Memo] = None

    def __init__(self, li: Primitive):  # type: ignore
        if isinstance(li, FrozenList):
            super().__init__(list(li))  # type: ignore
        else:
            super().__init__(li)  # type: ignore

    def __iter__(self):
        # UserList inherits Sequence.__iter__, which indexes one item at a time.
        return iter(self.data)


class MemoList(list):
    """A ``list`` decoded from CBOR that keeps its original bytes.

    Used for the definite-length, untagged form of collections Haskell hashes as a
    whole: the datums and the list form of the redeemers of a witness set, which
    enter the script integrity hash with their original bytes. It is a plain
    ``list`` in every other respect.
    """

    _cbor_memo: Optional[_Memo] = None


class IndefiniteFrozenList(FrozenList, IndefiniteList):  # type: ignore
    """Hashable counterpart of :class:`IndefiniteList`, used for map keys.

    A definite array in a map key decodes to a tuple. An indefinite one compares and
    hashes like the tuple of its items, so the two framings of the same key are the
    same key, as they are on the wire.
    """

    def __eq__(self, other):
        if isinstance(other, tuple):
            return tuple(self) == other
        return FrozenList.__eq__(self, other)

    def __ne__(self, other):
        if isinstance(other, tuple):
            return tuple(self) != other
        return FrozenList.__ne__(self, other)

    __hash__ = FrozenList.__hash__  # type: ignore[assignment]


class IndefiniteString(Indefinite):
    """Shared chunk bookkeeping for the two indefinite-length string types.

    An indefinite string is written as a header, a run of definite-length chunks and
    a break marker. The chunk lengths are part of the encoding, so they are recorded
    on decode and replayed on encode rather than renormalised.
    """

    CBOR_HEADER: ClassVar[bytes]
    chunks: tuple

    @classmethod
    def _default_chunks(cls, payload: bytes) -> tuple:
        """Chunking to use when a value is constructed without explicit lengths."""
        raise NotImplementedError

    @classmethod
    def _resolve_chunks(cls, payload: bytes, chunks: Optional[Iterable[int]]) -> tuple:
        resolved = cls._default_chunks(payload) if chunks is None else tuple(chunks)
        if sum(resolved) != len(payload):
            raise ValueError(
                f"Chunk lengths {resolved} do not add up to the {len(payload)} byte "
                f"value they describe."
            )
        return resolved

    def cbor_payload(self) -> bytes:
        """The bytes the chunk lengths are measured against."""
        raise NotImplementedError

    @staticmethod
    def _as_chunk(raw: bytes) -> Any:
        """One slice of the payload, in the form the encoder should write."""
        raise NotImplementedError

    def cbor_chunks(self) -> Iterable[Any]:
        payload = self.cbor_payload()
        start = 0
        for length in self.chunks:
            yield self._as_chunk(payload[start : start + length])
            start += length


class IndefiniteByteString(IndefiniteString, bytes):
    """A byte string that was CBOR encoded as indefinite length chunks."""

    CBOR_HEADER = b"\x5f"

    def __new__(cls, value: bytes, chunks: Optional[Iterable[int]] = None):
        self = super().__new__(cls, value)
        self.chunks = cls._resolve_chunks(bytes(value), chunks)
        return self

    @classmethod
    def _default_chunks(cls, payload: bytes) -> tuple:
        # Cardano splits byte strings longer than 64 bytes into 64 byte chunks.
        return tuple(
            min(64, len(payload) - start) for start in range(0, len(payload), 64)
        )

    def cbor_payload(self) -> bytes:
        return bytes(self)

    @staticmethod
    def _as_chunk(raw: bytes) -> bytes:
        return raw

    def __repr__(self):
        return f"IndefiniteByteString({bytes(self)!r}, chunks={self.chunks})"

    def __deepcopy__(self, memo):
        return IndefiniteByteString(bytes(self), self.chunks)

    def __reduce__(self):
        return (IndefiniteByteString, (bytes(self), self.chunks))


class IndefiniteTextString(IndefiniteString, str):
    """A text string that was CBOR encoded as indefinite length chunks.

    Chunk lengths count UTF-8 bytes, matching how the chunks appear on the wire.
    """

    CBOR_HEADER = b"\x7f"

    def __new__(cls, value: str, chunks: Optional[Iterable[int]] = None):
        self = super().__new__(cls, value)
        self.chunks = cls._resolve_chunks(str(value).encode("utf-8"), chunks)
        return self

    @classmethod
    def _default_chunks(cls, payload: bytes) -> tuple:
        return (len(payload),) if payload else ()

    def cbor_payload(self) -> bytes:
        return str(self).encode("utf-8")

    @staticmethod
    def _as_chunk(raw: bytes) -> str:
        return raw.decode("utf-8")

    def __repr__(self):
        return f"IndefiniteTextString({str(self)!r}, chunks={self.chunks})"

    def __deepcopy__(self, memo):
        return IndefiniteTextString(str(self), self.chunks)

    def __reduce__(self):
        return (IndefiniteTextString, (str(self), self.chunks))


class IndefiniteDict(Indefinite, dict):
    """A map that was CBOR encoded with an indefinite length header."""

    def __repr__(self):
        return f"IndefiniteDict({dict(self)!r})"

    def __deepcopy__(self, memo):
        return type(self)(
            {deepcopy(k, memo): deepcopy(v, memo) for k, v in self.items()}
        )


class IndefiniteFrozenDict(IndefiniteDict):
    """Hashable counterpart of :class:`IndefiniteDict`, used for map keys."""

    def __hash__(self):  # type: ignore[override]
        # Hash like the frozen mapping cbor2 decodes a definite map key to, so the
        # two framings of the same key are the same key, as they are on the wire.
        # Kept once computed (the map cannot change): a key nested in a key is
        # hashed when its own map is built, so hashing a key nested to any depth
        # (metadata keys are metadata, ``decodeMetadatum`` has no depth bound) takes
        # one level of recursion, not one per level.
        cached = self.__dict__.get("_hash")
        if cached is None:
            if FrozenDict is dict:
                cached = hash(frozenset(self.items()))
            else:
                cached = hash(FrozenDict(self))
            self.__dict__["_hash"] = cached
        return cached

    def __reduce__(self):
        # Without the cached hash: ``str`` hashes differ between processes.
        return (type(self), (dict(self),))

    def _immutable(self, *args, **kwargs):
        raise TypeError(f"{type(self).__name__} is immutable")

    __setitem__ = _immutable
    __delitem__ = _immutable
    clear = _immutable
    pop = _immutable  # type: ignore[assignment]
    popitem = _immutable  # type: ignore[assignment]
    setdefault = _immutable  # type: ignore[assignment]
    update = _immutable  # type: ignore[assignment]
    __ior__ = _immutable  # type: ignore[assignment]


class DuplicateKeyMap:
    """A CBOR map in which a key occurs more than once, kept as its pairs in the order
    they were encoded.

    :func:`loads` returns one for every map with a repeated key, since a ``dict``
    cannot hold it. Whether a repeated key is valid depends on what the map is, as
    in Haskell, where each decoder decides:

    * Plutus data and transaction metadatum maps are lists of pairs and keep every
      pair (plutus-core ``PlutusCore/Data.hs`` ``decodeMap``; cardano-ledger-core
      ``Metadata.hs`` ``decodeMapN``). They hold a :class:`DuplicateKeyMap` as it is.
    * Maps decoded with ``decodeMap`` (withdrawals, multi-assets, metadata labels,
      votes, ...) refuse a repeated key from protocol version 9 and keep the last
      entry before (``Map.fromList``, cardano-ledger-binary ``Decoder.hs``
      ``decodeMapByKey``); see :func:`resolve_duplicate_keys`.
    * The redeemer map keeps the last entry (``Map.fromList``, cardano-ledger-alonzo
      ``TxWits.hs`` ``decodeMapRedeemers``).
    * Records encoded as maps (transaction body, witness set, outputs, ...) refuse a
      repeated field at every version (``decodeSparse`` ``duplicateKey``,
      cardano-ledger-binary ``Decoding/Coders.hs``).

    It is immutable, hashable when its keys and values are, and encodes back to the
    same pairs in the same order, as a definite or an indefinite map as it came.
    """

    __slots__ = ("_pairs", "indefinite")

    _pairs: tuple
    indefinite: bool

    def __init__(self, pairs: Iterable[Any] = (), indefinite: bool = False):
        object.__setattr__(self, "_pairs", tuple((k, v) for k, v in pairs))
        object.__setattr__(self, "indefinite", bool(indefinite))

    def __setattr__(self, name, value):
        raise TypeError("DuplicateKeyMap is immutable")

    @property
    def pairs(self) -> tuple:
        """The ``(key, value)`` pairs, repeated keys included, in encoding order."""
        return self._pairs

    def items(self) -> tuple:
        return self._pairs

    def keys(self) -> tuple:
        return tuple(k for k, _ in self._pairs)

    def values(self) -> tuple:
        return tuple(v for _, v in self._pairs)

    def __iter__(self):
        return iter(self.keys())

    def __len__(self) -> int:
        return len(self._pairs)

    def __contains__(self, key: object) -> bool:
        return any(k == key for k, _ in self._pairs)

    def __getitem__(self, key: Any) -> Any:
        """The value of the last pair with ``key``."""
        for k, v in reversed(self._pairs):
            if k == key:
                return v
        raise KeyError(key)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, DuplicateKeyMap):
            return self._pairs == other._pairs
        return NotImplemented

    def __hash__(self):
        return hash((DuplicateKeyMap, self._pairs))

    def __repr__(self):
        kind = "indefinite, " if self.indefinite else ""
        return f"DuplicateKeyMap({kind}{list(self._pairs)!r})"

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return DuplicateKeyMap(deepcopy(list(self._pairs), memo), self.indefinite)

    def __reduce__(self):
        return (DuplicateKeyMap, (list(self._pairs), self.indefinite))

    def last_wins(self) -> dict:
        """The map ``Map.fromList`` builds from the pairs: the last value of each key.
        Keys keep the order of their first occurrence."""
        out = dict(self._pairs)
        return IndefiniteDict(out) if self.indefinite else out


def resolve_duplicate_keys(value: DuplicateKeyMap, what: str) -> dict:
    """A map with a repeated key, decoded as Haskell's ``decodeMap`` /
    ``decodeMapByKey`` decodes it (cardano-ledger-binary ``Decoding/Decoder.hs``):
    refused from protocol version 9 (``decodeMapLikeEnforceNoDuplicates``), the last
    entry of each key kept before (``Map.fromList``). Outside of a CBOR decode the
    last entry is kept."""
    if decoding_cbor() and decoding_protocol_version() >= 9:
        seen: set = set()
        for key, _ in value.pairs:
            if key in seen:
                raise DeserializeException(f"{what}: duplicate map key {key!r}")
            seen.add(key)
    return value.last_wins()


# cbor2 looks encoders up by exact type, so every concrete class has to be claimed
# for its representation to survive; the base classes above are not enough.
_INDEFINITE_TYPES = (
    IndefiniteList,
    IndefiniteFrozenList,
    IndefiniteByteString,
    IndefiniteTextString,
    IndefiniteDict,
    IndefiniteFrozenDict,
)


@dataclass
class ByteString:
    value: bytes

    def __hash__(self):
        return hash(self.value)

    def __eq__(self, other: object):
        if isinstance(other, ByteString):
            return self.value == other.value
        elif isinstance(other, bytes):
            return self.value == other
        else:
            return False


@dataclass
class RawCBOR:
    """A wrapper class for bytes that represents a CBOR value."""

    cbor: bytes


Primitive = Union[
    bytes,
    bytearray,
    str,
    int,
    float,
    Decimal,
    bool,
    None,
    tuple,
    list,
    IndefiniteList,
    dict,
    defaultdict,
    OrderedDict,
    datetime,
    re.Pattern,
    CBORSimpleValue,
    CBORTag,
    set,
    Fraction,
    frozenset,
    FrozenDict,
    FrozenList,
    IndefiniteFrozenList,
    ByteString,
    DuplicateKeyMap,
]

PRIMITIVE_TYPES = (
    bytes,
    bytearray,
    str,
    int,
    float,
    Decimal,
    bool,
    type(None),
    tuple,
    list,
    IndefiniteList,
    dict,
    defaultdict,
    OrderedDict,
    type(undefined),
    datetime,
    re.Pattern,
    CBORSimpleValue,
    CBORTag,
    set,
    frozenset,
    FrozenDict,
    Fraction,
    FrozenList,
    IndefiniteFrozenList,
    ByteString,
)
"""
A list of types that could be encoded by
`Cbor2 encoder <https://cbor2.readthedocs.io/en/latest/modules/encoder.html>`_ directly.
"""


class _ShapeMismatch(DeserializeException):
    """A value of the wrong Python type for a decoder (a list where a map is due, and
    so on). In a union it says only that this alternative does not apply."""


def limit_primitive_type(*allowed_types):
    """
    A helper function to validate primitive type given to from_primitive class methods

    Not exposed to public by intention.
    """

    def decorator(func):
        @wraps(func)
        def wrapper(cls, value: Primitive):
            if not isinstance(value, allowed_types):
                allowed_types_str = [
                    allowed_type.__name__ for allowed_type in allowed_types
                ]
                raise _ShapeMismatch(
                    f"{allowed_types_str} typed value is required for deserialization. Got {type(value)}: {value}"
                )
            return func(cls, value)

        return wrapper

    return decorator


CBORBase = TypeVar("CBORBase", bound="CBORSerializable")


def _write_indefinite_string(encoder: CBOREncoder, value: IndefiniteString) -> None:
    """Write an indefinite-length string as the exact chunks it was encoded with."""
    encoder.write(value.CBOR_HEADER)
    for chunk in value.cbor_chunks():
        encoder.encode(chunk)
    encoder.write(b"\xff")


def _normalize_immutable(value):
    """Convert the immutable containers cbor2 6.x produces inside
    CBORTag values (``tuple`` for arrays, :class:`cbor2.frozendict` for maps)
    back into the mutable ``list`` / ``dict`` types pycardano expects for
    ``Any``-typed payloads (e.g. transaction metadata).

    :class:`Indefinite` values (lists, maps and strings) are returned as they are,
    so that indefinite-length framing and string chunking survive re-encoding.

    Iterative, so a value nested to any depth converts (transaction metadata nests
    as deep as its transaction's size allows; Haskell's ``decodeMetadatum`` has no
    depth bound).
    """

    def convert(v):
        if isinstance(v, Indefinite):
            return v, None
        if isinstance(v, (tuple, list)):
            out = [None] * len(v)
            return out, (v, out)
        if isinstance(v, (FrozenDict, dict)):
            out = {}
            return out, (v, out)
        return v, None

    root, job = convert(value)
    todo = [job] if job is not None else []
    while todo:
        src, dst = todo.pop()
        items = src.items() if isinstance(dst, dict) else enumerate(src)
        for k, v in items:
            dst[k], job = convert(v)
            if job is not None:
                todo.append(job)
    return root


def default_encoder(
    encoder: CBOREncoder, value: Union[CBORSerializable, IndefiniteList]
):
    """A fallback function that encodes CBORSerializable to CBOR"""
    assert isinstance(
        value,
        (
            ByteString,
            CBORSerializable,
            Indefinite,
            RawCBOR,
            FrozenList,
            FrozenDict,
            DuplicateKeyMap,
        ),
    ), (
        f"Type of input value is not CBORSerializable, " f"got {type(value)} instead."
    )
    if isinstance(value, (IndefiniteList, IndefiniteFrozenList)):
        # Indefinite containers are selected globally by cbor2, so explicitly write
        # this container to preserve PyCardano's per-list representation.
        _encode_indefinite_list(encoder, value)
    elif isinstance(value, IndefiniteString):
        _write_indefinite_string(encoder, value)
    elif isinstance(value, IndefiniteDict):
        _encode_indefinite_dict(encoder, value)
    elif isinstance(value, ByteString):
        inner = value.value
        if isinstance(inner, IndefiniteByteString):
            # The wrapped value remembers how it arrived, so reuse those chunks.
            _write_indefinite_string(encoder, inner)
        elif len(inner) > 64:
            # Too long for a definite byte string, so fall back to the 64 byte
            # chunks Cardano uses.
            _write_indefinite_string(encoder, IndefiniteByteString(inner))
        else:
            encoder.encode(inner)
    elif isinstance(value, RawCBOR):
        encoder.write(value.cbor)
    elif isinstance(value, DuplicateKeyMap):
        _encode_duplicate_key_map(encoder, value)
    elif isinstance(value, FrozenList):
        encoder.encode(list(value))
    elif isinstance(value, FrozenDict):
        encoder.encode(dict(value))
    else:
        memo = value._cbor_memo
        if memo is not None:
            encoder.write(_memo_bytes(value, memo, validate=True))
            return
        token = _ENCODING.set(True)
        try:
            encoder.encode(value.to_validated_primitive())
        finally:
            _ENCODING.reset(token)


def _encode_indefinite_list(encoder: CBOREncoder, value: IndefiniteList) -> None:
    memo = value._cbor_memo
    if memo is not None:
        encoder.write(_memo_bytes(value, memo))
        return
    if _deep_encode(encoder, value):
        return
    _ENCODE_NESTING.depth += 1
    try:
        encoder.write(b"\x9f")
        # A plain IndefiniteList is a UserList: iterate its storage directly rather
        # than through the slow Sequence.__iter__. IndefiniteFrozenList has no usable
        # .data.
        items = value.data if type(value) is IndefiniteList else value
        encode = encoder.encode
        for item in items:
            encode(item)
        encoder.write(b"\xff")
    finally:
        _ENCODE_NESTING.depth -= 1


def _encode_indefinite_dict(encoder: CBOREncoder, value: IndefiniteDict) -> None:
    if _deep_encode(encoder, value):
        return
    _ENCODE_NESTING.depth += 1
    try:
        encoder.write(b"\xbf")
        encode = encoder.encode
        for item_key, item_value in value.items():
            encode(item_key)
            encode(item_value)
        encoder.write(b"\xff")
    finally:
        _ENCODE_NESTING.depth -= 1


def _encode_duplicate_key_map(encoder: CBOREncoder, value: DuplicateKeyMap) -> None:
    """Write every pair, in order, as a map of the length it came with."""
    if _deep_encode(encoder, value):
        return
    _ENCODE_NESTING.depth += 1
    try:
        pairs = value.pairs
        if value.indefinite:
            encoder.write(b"\xbf")
        else:
            encoder.write(_cbor_head_bytes(5, len(pairs)))
        encode = encoder.encode
        for item_key, item_value in pairs:
            encode(item_key)
            encode(item_value)
        if value.indefinite:
            encoder.write(b"\xff")
    finally:
        _ENCODE_NESTING.depth -= 1


# --- Encoding values nested to any depth -------------------------------------------
#
# cbor2 hands every indefinite-length container (and every map with a repeated key)
# to the writers above, which encode its items through cbor2 again: one Python frame
# per nesting level. Metadata nests to any depth (``decodeMetadatum`` has no depth
# bound), so once those writers are nested ``_ENCODE_NESTING_DEPTH`` deep in a thread
# the rest of the value is written by :func:`_write_nested`, which keeps the open
# containers on a stack. Both write the same bytes.
_ENCODE_NESTING_DEPTH = 64


class _EncodeNesting(threading.local):
    depth = 0


_ENCODE_NESTING = _EncodeNesting()


def _deep_encode(encoder: CBOREncoder, value: Any) -> bool:
    """Write ``value`` with :func:`_write_nested` when the writers are nested deep in
    this thread and the encoder writes containers plainly; ``False`` otherwise."""
    if _ENCODE_NESTING.depth < _ENCODE_NESTING_DEPTH:
        return False
    if (
        encoder.canonical
        or encoder.value_sharing
        or encoder.string_referencing
        or getattr(encoder, "indefinite_containers", False)
    ):
        return False
    _write_nested(encoder, value)
    return True


def _write_nested(encoder: CBOREncoder, root: Any) -> None:
    """Write ``root`` as cbor2 with :data:`ENCODERS` writes it, with the lists, tuples
    and maps (definite, indefinite or with repeated keys) open on a stack. Any other
    item goes to ``encoder.encode``. Only for an encoder that writes containers
    plainly (not canonical, no value sharing or string references)."""
    write, encode = encoder.write, encoder.encode
    stack: List[Iterator[Any]] = [iter((root,))]
    closers: List[bytes] = [b""]
    _ENCODE_NESTING.depth += 1
    try:
        while stack:
            item: Any = next(stack[-1], _DEEP_END)
            if item is _DEEP_END:
                stack.pop()
                write(closers.pop())
                continue
            t = type(item)
            if t is list or t is tuple or t is FrozenList:
                write(_cbor_head_bytes(4, len(item)))
                stack.append(iter(item))
                closers.append(b"")
            elif t is dict or t is FrozenDict:
                write(_cbor_head_bytes(5, len(item)))
                stack.append(_flat_pairs(item.items()))
                closers.append(b"")
            elif t is IndefiniteList or t is IndefiniteFrozenList:
                memo = item._cbor_memo
                if memo is not None:
                    write(_memo_bytes(item, memo))
                    continue
                write(b"\x9f")
                stack.append(iter(item.data if t is IndefiniteList else item))
                closers.append(b"\xff")
            elif t is IndefiniteDict or t is IndefiniteFrozenDict:
                write(b"\xbf")
                stack.append(_flat_pairs(item.items()))
                closers.append(b"\xff")
            elif t is DuplicateKeyMap:
                pairs = item.pairs
                write(b"\xbf" if item.indefinite else _cbor_head_bytes(5, len(pairs)))
                stack.append(_flat_pairs(pairs))
                closers.append(b"\xff" if item.indefinite else b"")
            elif t is CBORTag:
                write(_cbor_head_bytes(6, item.tag))
                stack.append(iter((item.value,)))
                closers.append(b"")
            else:
                encode(item)
    finally:
        _ENCODE_NESTING.depth -= 1


def _flat_pairs(pairs: Iterable[Any]) -> Iterator[Any]:
    for key, value in pairs:
        yield key
        yield value


def _cbor_head_bytes(major: int, argument: int) -> bytes:
    """The shortest CBOR head for ``argument`` (RFC 8949 preferred serialization)."""
    if argument < 24:
        return bytes([major << 5 | argument])
    for info, size in ((24, 1), (25, 2), (26, 4), (27, 8)):
        if argument < 1 << (8 * size):
            return bytes([major << 5 | info]) + argument.to_bytes(size, "big")
    raise SerializeException(f"CBOR argument {argument} does not fit 8 bytes")


# Per-type writers for the indefinite-length types, producing the same bytes as the
# matching branches of :func:`default_encoder` without its isinstance cascade. cbor2
# looks encoders up by exact type, so every concrete class is listed.
def _encode_memo_list(encoder: CBOREncoder, value: MemoList) -> None:
    memo = value._cbor_memo
    if memo is not None:
        encoder.write(_memo_bytes(value, memo))
        return
    encoder.encode(list(value))


ENCODERS: Dict[type, Callable[[CBOREncoder, Any], None]] = {
    MemoList: _encode_memo_list,
    IndefiniteList: _encode_indefinite_list,
    IndefiniteFrozenList: _encode_indefinite_list,
    IndefiniteByteString: _write_indefinite_string,
    IndefiniteTextString: _write_indefinite_string,
    IndefiniteDict: _encode_indefinite_dict,
    IndefiniteFrozenDict: _encode_indefinite_dict,
    DuplicateKeyMap: _encode_duplicate_key_map,
}


def dumps(obj: Any, **kwargs: Any) -> bytes:
    """Encode CBOR while preserving PyCardano's indefinite-length types.

    Encoders passed in ``encoders`` take precedence. When a custom ``default`` is
    given, the indefinite-length types are routed through it as well.
    """
    default = kwargs.get("default") or default_encoder
    kwargs["default"] = default
    extra = kwargs.pop("encoders", None)
    if default is default_encoder:
        if not extra:
            return _cbor2_dumps(obj, encoders=ENCODERS, **kwargs)
        encoders = {**ENCODERS, **extra}
    else:
        encoders = dict(extra or {})
        for indefinite_type in _INDEFINITE_TYPES:
            # cbor2 encodes these natively as their definite-length base types, so
            # each one has to be claimed explicitly for the representation to survive.
            encoders.setdefault(indefinite_type, default)
        # cbor2 cannot encode it at all, and a custom default need not know it.
        encoders.setdefault(DuplicateKeyMap, _encode_duplicate_key_map)
    return _cbor2_dumps(obj, encoders=encoders, **kwargs)


# --- Original bytes (Haskell ``MemoBytes``, audit fix 1) ---------------------------
#
# Haskell keeps the bytes a value was decoded from next to the value, and every hash
# and every re-serialization of it uses those bytes (``MemoBytes``,
# cardano-ledger-core ``MemoBytes/Internal.hs:112-116``; encoding writes
# ``encodePreEncoded`` of them, ``Internal.hs:167-168``). That is what a transaction
# id, a datum hash, a native script hash, an auxiliary data hash and the script
# integrity hash are computed over (``txIdTxBody``, ``Core.hs:674-675``;
# ``hashData``, ``Plutus/Data.hs:259-260``; ``hashScriptIntegrity`` over
# ``originalBytes``, ``Alonzo/Tx.hs:445-455``). Re-encoding with pycardano's encoder
# loses non-minimal integers and lengths, key order of records and indefinite-length
# records, so a hash taken over it can differ from Haskell's.
#
# A value decoded by ``from_cbor`` therefore records the exact byte span it came
# from. When it is encoded again, pycardano writes those bytes if the value is still
# the value they decode to, and its own encoding otherwise:
#
# 1. The value is encoded as before. If that gives the original bytes (the input was
#    already in pycardano's encoding, the common case), they are written.
# 2. Otherwise ``current`` is the value encoded with the memoized parts it contains
#    written as their own original bytes, and ``reference`` is the value freshly
#    decoded from the original bytes, encoded the same way (computed once, on first
#    need, and cached). ``current == reference`` means the value was not changed
#    since it was decoded, so the original bytes are written. Otherwise the value
#    was changed (Haskell builds a new ``MemoBytes`` from the canonical encoding in
#    that case, ``mkMemoized``, ``Internal.hs:291-293``) and ``current`` is written.

# True while a value is being encoded to bytes. ``to_primitive`` called by user code
# returns the structured primitive as before; only an encode writes original bytes.
_ENCODING: ContextVar[bool] = ContextVar("pycardano_encoding", default=False)


class _Memo:
    """The original bytes of a decoded value, and how to decode them again."""

    __slots__ = ("raw", "decode", "reference")

    def __init__(self, raw: bytes, decode: Callable[[bytes], Any]):
        self.raw = raw
        self.decode = decode
        self.reference: Optional[bytes] = None

    # The bytes and the decoder never change, so copies of a value share its memo.
    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        return (_Memo, (self.raw, self.decode))


def _encode_value(value: Any, parts: bool = True, validate: bool = False) -> bytes:
    """Encode ``value`` but not as its own original bytes. With ``parts``, the
    memoized values it contains are written as their original bytes."""
    token = _ENCODING.set(parts)
    try:
        if isinstance(value, CBORSerializable):
            primitive = (
                value.to_validated_primitive() if validate else value.to_primitive()
            )
        elif isinstance(value, MemoList):
            primitive = list(value)
        elif isinstance(value, IndefiniteList):
            primitive = IndefiniteList(list(value.data))
        else:
            primitive = value
        return _cbor2_dumps(primitive, encoders=ENCODERS, default=default_encoder)
    finally:
        _ENCODING.reset(token)


def _memo_bytes(value: Any, memo: _Memo, validate: bool = False) -> bytes:
    """The bytes to write for a memoized ``value``: its original bytes while it is
    unchanged, its current encoding otherwise."""
    raw = memo.raw
    if _encode_value(value, parts=False, validate=validate) == raw:
        return raw
    current = _encode_value(value)
    if current == raw:
        return raw
    reference = memo.reference
    if reference is None:
        reference = memo.reference = _encode_value(memo.decode(raw))
    return raw if current == reference else current


def _redecode(cls: Any, protocol_version: int, raw: bytes) -> Any:
    return cls.from_cbor(raw, protocol_version=protocol_version)


def set_memo(
    value: Any,
    data: bytes,
    start: int,
    end: int,
    decode: Optional[Callable[[bytes], Any]] = None,
) -> None:
    """Record ``data[start:end]`` as the original bytes of ``value``.

    ``decode(raw)`` must rebuild the value from those bytes exactly as it was built
    when it was decoded. By default it is ``type(value).from_cbor`` at the protocol
    version of the current decode.
    """
    raw = data if start == 0 and end == len(data) else data[start:end]
    if decode is None:
        decode = partial(_redecode, type(value), decoding_protocol_version())
    try:
        value._cbor_memo = _Memo(bytes(raw), decode)
    except AttributeError:  # a slotted class (user-defined Plutus data, say)
        pass


def original_cbor(value: Any) -> Optional[bytes]:
    """The bytes ``value`` was decoded from, when it keeps them (else ``None``).

    These are the bytes Haskell hashes. They are the bytes pycardano writes for the
    value while it is unchanged; :meth:`CBORSerializable.to_cbor` returns them then.
    """
    memo = getattr(value, "_cbor_memo", None)
    return None if memo is None else memo.raw


# --- Byte spans of CBOR items ------------------------------------------------------
#
# Needed to find the original bytes of the parts of a decoded value. The cbor2 fork
# exposes the item boundaries through ``CBORTokenReader.skip_item``; with a stock
# cbor2 a small pure-Python reader finds the same boundaries.

_TokenReader = getattr(cbor2, "CBORTokenReader", None)


def _cbor_head(data: bytes, offset: int) -> typing.Tuple[int, Optional[int], int]:
    """``(major type, argument, offset after the head)``; the argument is ``None``
    for an indefinite length."""
    initial = data[offset]
    major, info = initial >> 5, initial & 31
    offset += 1
    if info < 24:
        return major, info, offset
    if info < 28:
        n = 1 << (info - 24)
        return major, int.from_bytes(data[offset : offset + n], "big"), offset + n
    if info == 31:
        return major, None, offset
    raise DeserializeException(f"Invalid CBOR additional information {info}")


def _py_item_end(data: bytes, offset: int) -> int:
    """Where the item starting at ``offset`` ends, at any nesting depth: the open
    containers (and tags, and indefinite-length strings) are kept on a stack, each
    with the number of items it still holds (``None``: up to a break)."""
    stack: List[Optional[int]] = []
    while True:
        major, argument, offset = _cbor_head(data, offset)
        if major in (2, 3) and argument is not None:
            offset += argument
        elif major == 6:
            stack.append(1)
        elif major not in (0, 1, 7):
            if argument is None:
                stack.append(None)
            else:
                stack.append(argument if major == 4 else 2 * argument)
        while stack:
            remaining = stack[-1]
            if remaining is None:
                if data[offset] != 0xFF:
                    break
                offset += 1
                stack.pop()
            elif remaining:
                stack[-1] = remaining - 1
                break
            else:
                stack.pop()
        else:
            return offset


class CBORSpans:
    """Item boundaries in a CBOR byte string."""

    __slots__ = ("data", "_reader")

    def __init__(self, data: bytes):
        self.data = data
        self._reader = (
            _TokenReader(data, allow_indefinite=True, allow_non_preferred=True)
            if _TokenReader is not None
            else None
        )

    def end(self, offset: int) -> int:
        """Where the item starting at ``offset`` ends."""
        reader = self._reader
        if reader is None:
            return _py_item_end(self.data, offset)
        reader.position = offset
        return reader.skip_item()[1]

    def _container(self, offset: int, major: int) -> typing.Tuple[Optional[int], int]:
        data = self.data
        found, argument, offset = _cbor_head(data, offset)
        while found == 6:  # tags (258 on sets) around the container
            found, argument, offset = _cbor_head(data, offset)
        if found != major:
            raise DeserializeException(
                f"Expected CBOR major type {major}, got {found} at offset {offset}"
            )
        return argument, offset

    def items(self, offset: int) -> List[typing.Tuple[int, int]]:
        """The ``(start, end)`` of every element of the array at ``offset`` (tags
        around the array are skipped)."""
        count, offset = self._container(offset, 4)
        spans: List[typing.Tuple[int, int]] = []
        data = self.data
        while (count is None and data[offset] != 0xFF) or (
            count is not None and len(spans) < count
        ):
            end = self.end(offset)
            spans.append((offset, end))
            offset = end
        return spans

    def entries(self, offset: int) -> List[typing.Tuple[Any, int, int]]:
        """``(key, value start, value end)`` for every entry of the map at
        ``offset``. Unsigned integer keys are given as ``int``; other keys as
        ``None``."""
        count, offset = self._container(offset, 5)
        entries: List[typing.Tuple[Any, int, int]] = []
        data = self.data
        while (count is None and data[offset] != 0xFF) or (
            count is not None and len(entries) < count
        ):
            major, argument, after = _cbor_head(data, offset)
            key_end = self.end(offset)
            value_end = self.end(key_end)
            entries.append((argument if major == 0 else None, key_end, value_end))
            offset = value_end
        return entries


def _decode_ordered_set(value: Any, immutable: bool) -> CBORTag:
    return CBORTag(258, value)


@dataclass(frozen=True)
class _CBORShape:
    major_type: int
    indefinite: bool = False
    children: tuple = ()
    # Byte length of each chunk, for indefinite-length strings only.
    chunks: tuple = ()
    # The tag number, for tags only.
    tag: Optional[int] = None


# Major types that decode to a scalar. They carry no representation choice worth
# restoring, so every occurrence can share one shape instance instead of allocating
# a new one per decoded item.
_SCALAR_MAJOR_TYPES = frozenset((0, 1, 2, 3, 7))
_SCALAR_SHAPES = {
    major_type: _CBORShape(major_type) for major_type in _SCALAR_MAJOR_TYPES
}


def _read_argument(payload: memoryview, offset: int, subtype: int) -> tuple[int, int]:
    if subtype < 24:
        return subtype, offset

    length = 1 << (subtype - 24)
    return int.from_bytes(payload[offset : offset + length], "big"), offset + length


def _scan_cbor(payload: memoryview, offset: int = 0) -> tuple[_CBORShape, int]:
    """The shape of the CBOR item at ``offset``, and the offset just past it.

    Iterative: cborg, and with it plutus-core's ``decodeData``, has no nesting limit,
    and the 11.2.4 node accepts Plutus data nested 15000 deep, far past Python's
    recursion limit. The containers and tags still open are kept on a stack, innermost
    last, as ``[major_type, argument, child_shapes, remaining]``: ``remaining`` counts
    the child items still to come (a map's keys and values both count), and is
    ``None`` for an indefinite-length container, which a break byte closes.
    """
    stack: List[list] = []
    while True:
        initial_byte = payload[offset]
        offset += 1
        major_type, subtype = divmod(initial_byte, 32)

        if subtype == 31:
            argument = None
        else:
            argument, offset = _read_argument(payload, offset, subtype)

        shape: Optional[_CBORShape] = None
        if major_type in (0, 1, 7):
            shape = _SCALAR_SHAPES[major_type]
        elif major_type in (2, 3):
            if argument is None:
                # Chunks of an indefinite string are always definite strings of the
                # same major type, so their headers can be read directly.
                chunk_lengths: List[int] = []
                while payload[offset] != 0xFF:
                    chunk_subtype = payload[offset] % 32
                    offset += 1
                    chunk_length, offset = _read_argument(
                        payload, offset, chunk_subtype
                    )
                    chunk_lengths.append(chunk_length)
                    offset += chunk_length
                shape = _CBORShape(major_type, True, (), tuple(chunk_lengths))
                offset += 1
            else:
                shape = _SCALAR_SHAPES[major_type]
                offset += argument
        else:
            if major_type == 6:
                remaining: Optional[int] = 1
            elif argument is None:
                remaining = None
            else:
                remaining = argument if major_type == 4 else 2 * argument
            stack.append([major_type, argument, [], remaining])

        # Hand the item to the container it belongs to, closing every container and
        # tag it completes.
        while stack:
            frame = stack[-1]
            if shape is not None:
                frame[2].append(shape)
                if frame[3] is not None:
                    frame[3] -= 1
            if frame[3] is None:
                # An indefinite map's break can only come before a key.
                if (frame[0] == 5 and len(frame[2]) % 2) or payload[offset] != 0xFF:
                    break
                offset += 1
            elif frame[3]:
                break
            stack.pop()
            shape = _container_shape(frame)
        else:
            assert shape is not None
            return shape, offset


def _container_shape(frame: list) -> _CBORShape:
    major_type, argument, children, _ = frame
    if major_type == 4:
        return _CBORShape(major_type, argument is None, tuple(children))
    if major_type == 5:
        pairs = tuple(zip(children[0::2], children[1::2]))
        return _CBORShape(major_type, argument is None, pairs)
    return _CBORShape(major_type, children=(children[0],), tag=argument)


def _indefinite_bignum_shape(shape: _CBORShape) -> bool:
    """Whether ``shape`` is a bignum (tag 2 or 3) whose bytes are indefinite-length."""
    return (
        shape.major_type == 6
        and shape.tag in (2, 3)
        and shape.children[0].major_type == 2
        and shape.children[0].indefinite
    )


def _apply_number_shape(value: Any, shape: _CBORShape) -> Any:
    """The scan route's counterpart of what the hooked decode sees for bignums and
    rationals: there a bignum's indefinite-length bytes arrive as an
    :class:`IndefiniteByteString`, here they arrive joined.

    A bignum keeps that it was indefinite (:class:`IndefiniteBigNum`), and a tag-30
    rational with such a bignum among its elements is refused as
    :func:`~pycardano._strict.decode_rational` refuses it ("expected integer")."""
    if shape.tag == 30:
        content = shape.children[0]
        if content.major_type == 4 and any(
            _indefinite_bignum_shape(item) for item in content.children
        ):
            raise DeserializeException("expected integer")
        return value
    if type(value) is BigNum and _indefinite_bignum_shape(shape):
        return IndefiniteBigNum(value)
    return value


def _apply_scalar_shape(value: Any, shape: _CBORShape) -> Any:
    if shape.indefinite:
        if shape.major_type == 2 and isinstance(value, (bytes, bytearray)):
            return IndefiniteByteString(bytes(value), shape.chunks)
        if shape.major_type == 3 and isinstance(value, str):
            return IndefiniteTextString(value, shape.chunks)
    return value


def _build_array(items: list, indefinite: bool, immutable: bool) -> Any:
    if indefinite:
        if immutable:
            frozen_items = IndefiniteFrozenList(items)
            frozen_items.freeze()
            return frozen_items
        return IndefiniteList(items)

    return tuple(items) if immutable else items


def _build_map(items: list, indefinite: bool, immutable: bool) -> Any:
    # Keys and values alternate, in the order the map holds them.
    mapped_items = dict(zip(items[0::2], items[1::2]))
    if indefinite:
        return (
            IndefiniteFrozenDict(mapped_items)
            if immutable
            else IndefiniteDict(mapped_items)
        )

    return FrozenDict(mapped_items) if immutable else mapped_items


# The steps of _apply_cbor_shape's walk.
_VISIT, _BUILD_ARRAY, _BUILD_MAP, _BUILD_TAG = range(4)


def _apply_cbor_shape(value: Any, shape: _CBORShape, immutable: bool = False) -> Any:
    """``value`` with the representation ``shape`` records (indefinite lengths, ...).

    Iterative, as :func:`_scan_cbor` is, for data nested past Python's recursion
    limit. ``steps`` holds the work still to do, the next step last: visiting a value
    with its shape, or building a container (or tag) from the results of the visits
    of its children. ``results`` holds the finished values, in the order the items
    appear in the input, until the container they belong to takes them.
    """
    results: List[Any] = []
    steps: List[tuple] = [(_VISIT, value, shape, immutable)]
    while steps:
        step = steps.pop()
        kind = step[0]

        if kind == _BUILD_ARRAY or kind == _BUILD_MAP:
            _, count, indefinite, immutable = step
            start = len(results) - count
            items = results[start:]
            del results[start:]
            build = _build_array if kind == _BUILD_ARRAY else _build_map
            results.append(build(items, indefinite, immutable))
            continue

        if kind == _BUILD_TAG:
            results.append(CBORTag(step[1], results.pop()))
            continue

        _, value, shape, immutable = step
        major_type = shape.major_type

        if major_type in _SCALAR_MAJOR_TYPES:
            results.append(_apply_scalar_shape(value, shape))

        elif major_type == 4:
            # A semantic decoder may have replaced the array with an unrelated object,
            # so only walk into it when the decoded value still looks like the array we
            # scanned.
            if not isinstance(value, (list, tuple)) or len(value) != len(
                shape.children
            ):
                results.append(value)
                continue
            steps.append((_BUILD_ARRAY, len(value), shape.indefinite, immutable))
            # Pushed last to first, so the first item is visited first.
            for item, item_shape in reversed(tuple(zip(value, shape.children))):
                steps.append((_VISIT, item, item_shape, immutable))

        elif major_type == 5:
            if not isinstance(value, (dict, FrozenDict)) or len(value) != len(
                shape.children
            ):
                # Entries were lost on the way in, which is what duplicate keys do: a
                # decoded map holds one entry per distinct key, so the scanned shapes
                # can no longer be matched to the values they came from. The keys are
                # still correct, so hand the map back as decoded rather than guessing,
                # which would attribute a shape to the wrong value. The representation
                # of what is nested inside is not recoverable either way, which is why
                # loads() rejects duplicate keys unless a caller opts in.
                results.append(value)
                continue
            steps.append((_BUILD_MAP, 2 * len(value), shape.indefinite, immutable))
            paired_items = tuple(zip(value.items(), shape.children))
            for (key, item), (key_shape, item_shape) in reversed(paired_items):
                steps.append((_VISIT, item, item_shape, immutable))
                steps.append((_VISIT, key, key_shape, True))

        elif major_type == 6:
            if isinstance(value, CBORTag):
                steps.append((_BUILD_TAG, value.tag))
                steps.append((_VISIT, value.value, shape.children[0], immutable))
            elif shape.tag in (2, 3) or shape.tag == 30:
                results.append(_apply_number_shape(value, shape))
            else:
                # A semantic decoder consumed the tag and returned its content directly
                # (the self-describe tag is decoded this way). The scanned child shape
                # describes what is left, and the guards above ignore it if the decoder
                # returned something else entirely.
                steps.append((_VISIT, value, shape.children[0], immutable))

        else:
            results.append(value)

    return results[0]


class _DeferToScan(Exception):
    """Raised inside the hooked decode for input whose result only the scan reproduces."""


_new_object = object.__new__


def _hook_array(value: Any, indefinite: bool) -> Any:
    if not indefinite:
        return value
    if type(value) is not list:
        # Decoded as immutable: inside a map key, or the content of a cbor2 built-in
        # tag, whose decoder consumes it. IndefiniteFrozenList compares and hashes
        # like the tuple, so cbor2's duplicate key check sees the keys the scan
        # route's cbor2 pass sees.
        frozen = IndefiniteFrozenList(value)
        frozen.freeze()
        return frozen
    # The state IndefiniteList(value) builds, without copying a list nothing else
    # references.
    wrapped = _new_object(IndefiniteList)
    wrapped.data = value
    return wrapped


def _hook_string(value: Union[bytes, str], chunks: tuple) -> IndefiniteString:
    if isinstance(value, bytes):
        return IndefiniteByteString(value, chunks)
    return IndefiniteTextString(value, chunks)


def _hook_map(value: Any) -> IndefiniteDict:
    if type(value) is not dict:
        # Decoded as immutable, as above. IndefiniteFrozenDict compares and hashes
        # like cbor2's frozendict for the same reason.
        return IndefiniteFrozenDict(value)
    return IndefiniteDict(value)


def _defer_to_scan(value: Any, immutable: bool) -> Any:
    raise _DeferToScan


# cbor2 resolves these tags itself: 28 marks a value that 29 may reference again,
# 256 opens a string-reference namespace whose strings 25 may reference. The value
# then arrives without its tag (28, 256) or as a copy of another one (29, 25), so a
# ledger decoder would take, say, ``256(258([...]))`` for a set. cborg knows none of
# them and no ledger decoder skips a tag, so the 11.2.4 node refuses each one where
# a ledger value starts (for 256 in a set, ``Expecteg tag 258 but got tag 256``).
# Kept as plain tags, they are refused as any unexpected tag is.
_REFERENCE_TAGS = (25, 28, 29, 256)


def _keep_tag(tag: int) -> Callable[[Any, bool], Any]:
    def decode(value: Any, immutable: bool) -> CBORTag:
        return CBORTag(tag, value)

    return decode


def _decode_self_describe(value: Any, immutable: bool) -> Any:
    # cbor2's built-in decoder for this tag decodes the content as immutable even
    # outside of map keys. A registered decoder receives it decoded for its position.
    if decoding_cbor():
        # Under ``from_cbor`` the tag stays: Haskell's decoders (cborg's, and
        # cardano-ledger-binary's on top of them) never skip tag 55799, so every
        # ledger field, Plutus data and metadata refuse it as any unexpected tag
        # (``assertTag``: "Expecteg tag 30 but got tag 55799"; ``decodeWord64``:
        # "expected word"; ``decodeBytes``: "expected bytes").
        return CBORTag(55799, value)
    return value


# --- Tag 30 (rationals) ---------------------------------------------------------------
#
# The ledger reads a rational (a ``BoundedRatio``: pool margins, voting thresholds,
# protocol-parameter ratios) with cardano-ledger-binary's ``decodeRationalWithTag``
# below protocol version 12 (``Plain.hs:159-168``, through ``BoundedRatio``'s
# ``decCBOR``, cardano-ledger-core ``BaseTypes.hs:387-428``): ``assertTag 30``
# (``Plain.hs:180-189``), then a definite or indefinite array of exactly two
# elements, each read with cborg's ``decodeInteger``, and a denominator other than
# zero. ``decodeInteger`` takes a bignum only with the one-byte tag heads ``0xc2`` and
# ``0xc3``; a longer head for tag 2 or 3 (``d8 02``, ``d9 00 02``, ...) is "expected
# integer".
#
# cbor2 from the cbor2 fork's 6.3.0.post1 release reads tag 30 so, over the element
# heads, and refuses with Haskell's text after "error decoding rational: ". A
# semantic decoder for tag 30 would only see the elements after cbor2 has resolved
# their tags, which loses the head form, so with that cbor2 tag 30 is left to cbor2
# and its texts are mapped to Haskell's (``_haskell_rational_error``). Other cbor2
# builds (stock cbor2, whose ``Fraction(*value)`` takes ``[1, null]`` for 1) get
# :func:`~pycardano._strict.decode_rational`, which refuses all but the longer bignum
# heads as Haskell does.
_CBOR2_RATIONAL_ERROR = "error decoding rational: "


def _cbor2_reads_rationals_as_haskell() -> bool:
    """Whether cbor2's own tag 30 refuses ``30([1, null])`` and a numerator under a
    two-byte tag-2 head as ``decodeRationalWithTag`` does."""
    for probe in (b"\xd8\x1e\x82\x01\xf6", b"\xd8\x1e\x82\xd8\x02\x41\x01\x02"):
        try:
            cbor2.loads(probe)
        except cbor2.CBORDecodeError as exc:
            if str(exc) == _CBOR2_RATIONAL_ERROR + "expected integer":
                continue
        except Exception:  # pragma: no cover - a cbor2 that builds Fraction(1, None)
            pass
        return False
    return True


_CBOR2_READS_RATIONALS = _cbor2_reads_rationals_as_haskell()

# The semantic decoders both routes add to cbor2's. Bignums decode to ``BigNum``, an
# ``int`` that remembers its encoding, so that fixed-width integer fields can refuse
# them as Haskell's decodeWord* does.
_SEMANTIC_DECODERS: Dict[int, Callable[[Any, bool], Any]] = {
    2: decode_positive_bignum,
    3: decode_negative_bignum,
    **({} if _CBOR2_READS_RATIONALS else {30: decode_rational}),
}


def _haskell_rational_error(exc: Exception) -> Optional[str]:
    """Haskell's text for cbor2's refusal of a tag-30 rational, else ``None``."""
    text = str(exc)
    if text.startswith(_CBOR2_RATIONAL_ERROR):
        return text[len(_CBOR2_RATIONAL_ERROR) :]
    return None


# Tags whose decoded value no longer mirrors the wire structure in the way the scan
# route expects: regular expressions (35) and MIME messages (36) keep the decoded
# string inside the result. Deferring keeps both routes identical for them. The
# reference tags (25, 28, 29, 256) stay tags on both routes.
_HOOKED_SEMANTIC_DECODERS = {
    **_SEMANTIC_DECODERS,
    258: _decode_ordered_set,
    55799: _decode_self_describe,
    **{tag: _keep_tag(tag) for tag in _REFERENCE_TAGS},
    35: _defer_to_scan,
    36: _defer_to_scan,
}


# Passed as keyword arguments that cbor2 builds without these hooks do not accept.
_DECODE_HOOKS: Dict[str, Any] = {
    "array_hook": _hook_array,
    "indefinite_string_hook": _hook_string,
    "indefinite_map_hook": _hook_map,
}


def _cbor2_has_decode_hooks() -> bool:
    """Whether cbor2 reports array, indefinite string and indefinite map framing
    through decode hooks, and decodes unknown tag content as mutable outside of map
    keys. The hooked decode relies on both."""
    try:
        value = cbor2.loads(b"\xd8\x79\x81\x5f\xff", **_DECODE_HOOKS)
    except TypeError:
        return False
    return (
        isinstance(value, CBORTag)
        and type(value.value) is list
        and type(value.value[0]) is IndefiniteByteString
    )


_HAS_DECODE_HOOKS = _cbor2_has_decode_hooks()

# How many hooked decodes fell back to the scan route, by reason: "deferred" for input
# only the scan reproduces, "invalid" for input that fails to decode.
_HOOKED_DECODE_FALLBACKS: Dict[str, int] = {"deferred": 0, "invalid": 0}


def _max_depth(payload: bytes) -> int:
    """No nesting bound short of the input itself.

    cborg has no nesting limit: plutus-core's ``decodeData`` and cardano-ledger's
    decoders (``Timelock``, ...) take any depth the bytes hold, and the 11.2.4 node
    accepts a transaction with Plutus data nested 1000 deep or a native script nested
    2000 deep. cbor2 refuses more than ``max_depth`` (400 by default) containers; it
    decodes iteratively, so the bound can be the one the input sets: every level takes
    at least one byte.
    """
    return max(len(payload), 1) + 1


def _loads_hooked(payload: bytes) -> Any:
    """Decode in a single cbor2 pass, building indefinite-length types in the hooks."""
    stream = BytesIO(payload)
    value = cbor2.CBORDecoder(
        stream,
        semantic_decoders=_HOOKED_SEMANTIC_DECODERS,
        allow_duplicate_keys=False,
        max_depth=_max_depth(payload),
        **_DECODE_HOOKS,
    ).decode()
    if stream.read(1):
        raise _DeferToScan
    return value


def _loads_scan(payload: bytes, **kwargs: Any) -> Any:
    """Decode with cbor2, then restore representation from a byte scan of the input."""
    semantic_decoders = dict(kwargs.pop("semantic_decoders", {}))
    semantic_decoders.setdefault(258, _decode_ordered_set)
    for tag, decoder in _SEMANTIC_DECODERS.items():
        semantic_decoders.setdefault(tag, decoder)
    semantic_decoders.setdefault(55799, _decode_self_describe)
    for tag in _REFERENCE_TAGS:
        semantic_decoders.setdefault(tag, _keep_tag(tag))
    # Duplicate keys collapse into a single entry on decode, which loses data and
    # makes the original encoding impossible to reproduce. Reject them by default.
    kwargs.setdefault("allow_duplicate_keys", False)
    kwargs.setdefault("max_depth", _max_depth(payload))
    try:
        value = cbor2.loads(payload, semantic_decoders=semantic_decoders, **kwargs)
    except cbor2.CBORDecodeError as exc:
        cause = exc.__cause__
        if isinstance(cause, DeserializeException):
            # One of pycardano's own tag decoders refused the content (a rational, a
            # bignum): its text is the Haskell decoder's, not cbor2's wrapper's.
            raise CBORDeserializeException(*cause.args) from exc
        rational = _haskell_rational_error(exc)
        if rational is not None:
            # cbor2's tag 30 refused the rational: the text after its prefix is
            # ``decodeRationalWithTag``'s.
            raise CBORDeserializeException(rational) from exc
        raise CBORDeserializeException(*exc.args) from exc
    shape, offset = _scan_cbor(memoryview(payload))
    if offset != len(payload):
        raise DeserializeException(
            f"Trailing CBOR data: {len(payload) - offset} unexpected byte(s) follow "
            f"the top level value."
        )
    return _apply_cbor_shape(value, shape)


def _loads_strict_keys(payload: bytes, **kwargs: Any) -> Any:
    """Decode, refusing duplicate map keys (unless ``kwargs`` allow them)."""
    if _HAS_DECODE_HOOKS and not kwargs:
        try:
            return _loads_hooked(payload)
        except cbor2.CBORDecodeError as exc:
            # cbor2 wraps exceptions raised in hooks and semantic decoders. Input the
            # hooked decode defers on, and invalid input, take the scan route, which
            # produces the result, or the exception, for it.
            reason = (
                "deferred" if isinstance(exc.__cause__, _DeferToScan) else "invalid"
            )
            _HOOKED_DECODE_FALLBACKS[reason] += 1
        except _DeferToScan:
            _HOOKED_DECODE_FALLBACKS["invalid"] += 1
    return _loads_scan(payload, **kwargs)


def _is_duplicate_key_error(exc: BaseException) -> bool:
    return "Duplicate map key" in str(exc)


def loads(payload: bytes, **kwargs: Any) -> Any:
    """Decode CBOR while preserving order and indefinite-length containers.

    A map with a repeated key is returned as a :class:`DuplicateKeyMap`, which keeps
    every pair in order; every other map is a ``dict``. Whether the repeated key is
    valid is up to the decoder of the value the map is (see :class:`DuplicateKeyMap`),
    as in Haskell. Pass ``allow_duplicate_keys=False`` to refuse such a payload here,
    or ``allow_duplicate_keys=True`` to collapse each repeated key into its last
    entry (the representation of that map and of what is nested inside it is then
    not preserved).

    When the installed cbor2 reports indefinite-length framing through decode hooks,
    the representation is built during the single cbor2 pass. Otherwise, when cbor2
    options are passed, and for any input the hooked decode does not accept, the byte
    scan restores it after decoding. Both routes return the same values and raise the
    same exceptions.
    """
    if kwargs:
        return _loads_strict_keys(payload, **kwargs)
    try:
        return _loads_strict_keys(payload)
    except cbor2.CBORDecodeError as exc:
        if not _is_duplicate_key_error(exc):
            raise
    return _loads_with_duplicate_keys(payload)


# --- Maps with repeated keys --------------------------------------------------------
#
# cbor2 builds a dict per map, which cannot hold a repeated key. Such input is rare,
# so it is decoded again here, item by item: every item without a repeated key inside
# is decoded by cbor2 exactly as before, and only the containers that hold one are
# rebuilt in Python, the map with the repeated key as a DuplicateKeyMap.


def _loads_with_duplicate_keys(payload: bytes) -> Any:
    spans = CBORSpans(payload)
    end = spans.end(0)
    if end != len(payload):
        raise DeserializeException(
            f"Trailing CBOR data: {len(payload) - end} unexpected byte(s) follow "
            f"the top level value."
        )
    return _decode_item_with_duplicate_keys(payload, 0, end, spans, False)


def _decode_item_with_duplicate_keys(
    data: bytes, start: int, end: int, spans: CBORSpans, immutable: bool
) -> Any:
    """The item ``data[start:end]``, with each map that repeats a key as a
    :class:`DuplicateKeyMap`.

    Iterative, with the containers being rebuilt on a stack: metadata maps may repeat
    keys and nest to any depth (``decodeMetadatum`` has no depth bound). Each item is
    tried with cbor2 first and opened only when a repeated key is inside it, the
    items and pairs in order, as the recursive version did. An item known to hold
    the repeated key its container failed on (the only container in an array or in
    a map of one entry) is opened without the trial, which would fail on that key:
    a chain of such items nested to any depth is decoded once, not once per level.
    """
    stack: List[_DuplicateKeysFrame] = []

    def visit(start: int, end: int, immutable: bool, known: bool = False) -> Any:
        """The decoded item, or ``_DEEP_END`` after opening a frame for it."""
        if not known:
            try:
                if immutable:
                    # Decoded inside a map key, where cbor2 builds immutable containers.
                    (key,) = _loads_strict_keys(
                        b"\xa1" + data[start:end] + b"\xf6"
                    ).keys()
                    return key
                return _loads_strict_keys(data[start:end])
            except cbor2.CBORDecodeError as exc:
                if not _is_duplicate_key_error(exc):
                    raise
        # Only a container can hold a map, so the item is an array, a map or a tag.
        major, argument, offset = _cbor_head(data, start)
        if major == 4:
            items = spans.items(start)
            holders = [i for i, (s, _) in enumerate(items) if data[s] >> 5 in (4, 5, 6)]
            only = holders[0] if len(holders) == 1 else -1
            children: Iterator[typing.Tuple[int, int, bool, bool]] = (
                (s, e, immutable, i == only) for i, (s, e) in enumerate(items)
            )
        elif major == 5:
            children = _map_children(data, offset, argument, spans, immutable)
        elif major == 6:
            # Not known: the tag's own decoder may be what refused.
            children = iter(((offset, end, immutable, False),))
        else:
            raise DeserializeException(  # pragma: no cover - cbor2 reported a map here
                f"Unexpected CBOR major type {major} holding a map at offset {start}"
            )
        stack.append(_DuplicateKeysFrame(major, argument, immutable, children))
        return _DEEP_END

    result = visit(start, end, immutable)
    if result is not _DEEP_END:
        return result
    while True:
        frame = stack[-1]
        child = next(frame.children, None)
        if child is None:
            stack.pop()
            result = frame.finish()
            if not stack:
                return result
            stack[-1].add(result)
            continue
        result = visit(*child)
        if result is not _DEEP_END:
            frame.add(result)


def _map_children(
    data: bytes,
    offset: int,
    argument: Optional[int],
    spans: CBORSpans,
    immutable: bool,
) -> Iterator[typing.Tuple[int, int, bool, bool]]:
    """The keys (decoded immutable) and values of the map whose entries start at
    ``offset``, in order, each with whether it is known to hold the repeated key the
    map failed on: in a map of one entry, a key or value that is the only container
    of the two (one entry repeats no key)."""
    count = 0
    while (argument is None and data[offset] != 0xFF) or (
        argument is not None and count < argument
    ):
        key_end = spans.end(offset)
        value_end = spans.end(key_end)
        key_holds = value_holds = False
        if argument == 1 or (
            argument is None and count == 0 and data[value_end] == 0xFF
        ):
            key_holds = data[offset] >> 5 in (4, 5, 6)
            value_holds = data[key_end] >> 5 in (4, 5, 6)
            if key_holds and value_holds:
                key_holds = value_holds = False
        yield offset, key_end, True, key_holds
        yield key_end, value_end, immutable, value_holds
        offset = value_end
        count += 1


class _DuplicateKeysFrame:
    """An array, map or tag :func:`_decode_item_with_duplicate_keys` is rebuilding."""

    __slots__ = (
        "major",
        "argument",
        "immutable",
        "children",
        "items",
        "seen",
        "repeated",
        "key",
    )

    def __init__(self, major, argument, immutable, children):
        self.major = major
        self.argument = argument
        self.immutable = immutable
        self.children = children
        self.items: List[Any] = []
        self.seen: set = set()
        self.repeated = False
        self.key: Any = _DEEP_NONE

    def add(self, item: Any) -> None:
        if self.major != 5:
            self.items.append(item)
        elif self.key is _DEEP_NONE:
            self.key = item
        else:
            key, self.key = self.key, _DEEP_NONE
            if key in self.seen:
                self.repeated = True
            self.seen.add(key)
            self.items.append((key, item))

    def finish(self) -> Any:
        argument, immutable, items = self.argument, self.immutable, self.items
        if self.major == 4:
            return _hook_array(tuple(items) if immutable else items, argument is None)
        if self.major == 5:
            if self.repeated:
                return DuplicateKeyMap(items, indefinite=argument is None)
            if argument is None:
                return (
                    IndefiniteFrozenDict(items) if immutable else IndefiniteDict(items)
                )
            return FrozenDict(items) if immutable else dict(items)
        (value,) = items
        if argument == 55799 and not decoding_cbor():
            return value
        if argument == 258:
            return _decode_ordered_set(value, immutable)
        return CBORTag(cast(int, argument), value)


# --- Primitives of values nested to any depth --------------------------------------
#
# ``CBORSerializable._to_primitive`` converts a value by recursing once per nesting
# level. Transaction metadata nests as deep as its transaction's size allows (Haskell's
# ``decodeMetadatum``, cardano-ledger-core ``Metadata.hs``, has no depth bound; the
# 11.2.4 node adopted preview transactions whose metadata nests lists about 16,050
# deep), so past ``_DFS_RECURSION_DEPTH`` open containers the rest of a subtree is
# converted by :func:`_deep_primitive`, which keeps the open containers on a stack.
# Shallow values, the hot path, keep the recursive walk.
_DFS_RECURSION_DEPTH = 64

_DEEP_END = object()
_DEEP_NONE = object()


class _DeepFrame:
    """A container :func:`_deep_primitive` is converting: its children still to visit
    (each with the ``freeze`` flag it is converted with) and what was built so far."""

    __slots__ = ("kind", "value", "freeze", "children", "out", "pending")

    def __init__(self, kind, value, freeze, children, out):
        self.kind = kind
        self.value = value
        self.freeze = freeze
        self.children = children
        self.out = out
        self.pending = _DEEP_NONE


def _deep_primitive(root: Any, freeze: bool, encoding: bool) -> Any:
    """``_dfs(root, freeze)`` of :meth:`CBORSerializable._to_primitive`, without
    recursion.

    Each container is converted as ``_dfs`` converts it, with its children visited in
    the order ``_dfs`` evaluates them (an indefinite map's key before its value, a
    definite map's value before its key, as Python evaluates ``{k: v}`` and
    ``d[k] = v``) and each entry inserted as soon as it is converted, so the result,
    the memoized bytes written and the first exception raised are the recursive
    walk's.
    """
    stack: List[_DeepFrame] = []

    def visit(value: Any, freeze: bool) -> Any:
        """The converted value of a leaf, or ``_DEEP_END`` after opening a frame."""
        children: Iterator[typing.Tuple[Any, bool]]
        while True:
            tv = type(value)
            if tv in _SCALAR_TYPES:
                return value
            if isinstance(value, CBORSerializable):
                if encoding:
                    memo = value._cbor_memo
                    if memo is not None:
                        return RawCBOR(_memo_bytes(value, memo))
                if type(value).to_primitive is CBORSerializable.to_primitive:
                    value = value._to_primitive()
                else:
                    value = value.to_primitive()
                continue
            if isinstance(value, IndefiniteDict):
                children = (
                    pair for k, v in value.items() for pair in ((k, True), (v, freeze))
                )
                stack.append(_DeepFrame("indefinite map", value, freeze, children, {}))
            elif isinstance(value, (dict, OrderedDict, defaultdict)):
                out = type(value)()
                if hasattr(value, "default_factory"):
                    out.setdefault(value.default_factory)
                children = (
                    pair for k, v in value.items() for pair in ((v, freeze), (k, True))
                )
                stack.append(_DeepFrame("map", value, freeze, children, out))
            elif isinstance(value, set):
                children = ((v, True) for v in value)
                stack.append(_DeepFrame("set", value, freeze, children, set()))
            elif isinstance(value, tuple):
                children = ((v, freeze) for v in value)
                stack.append(_DeepFrame("tuple", value, freeze, children, []))
            elif isinstance(
                value, (IndefiniteFrozenList, FrozenList, IndefiniteList, list)
            ):
                if encoding and (tv is MemoList or tv is IndefiniteList):
                    memo = cast(Any, value)._cbor_memo
                    if memo is not None:
                        return RawCBOR(_memo_bytes(value, memo))
                src = cast(Any, value).data if tv is IndefiniteList else value
                children = ((v, freeze) for v in src)
                stack.append(_DeepFrame("list", value, freeze, children, []))
            elif isinstance(value, CBORTag):
                children = iter(((value.value, freeze),))
                stack.append(_DeepFrame("tag", value, freeze, children, []))
            else:
                return value
            return _DEEP_END

    def add(frame: _DeepFrame, item: Any) -> None:
        kind = frame.kind
        if kind == "indefinite map" or kind == "map":
            if frame.pending is _DEEP_NONE:
                frame.pending = item
            else:
                if kind == "map":  # the value came first
                    frame.out[item] = frame.pending
                else:
                    frame.out[frame.pending] = item
                frame.pending = _DEEP_NONE
        elif kind == "set":
            frame.out.add(item)
        else:
            frame.out.append(item)

    def finish(frame: _DeepFrame) -> Any:
        kind, value, freeze, out = frame.kind, frame.value, frame.freeze, frame.out
        if kind == "indefinite map":
            if freeze or isinstance(value, IndefiniteFrozenDict):
                return IndefiniteFrozenDict(out)
            return IndefiniteDict(out)
        if kind == "map":
            return FrozenDict(out) if freeze else out
        if kind == "set":
            return frozenset(out) if freeze else out
        if kind == "tuple":
            return tuple(out)
        if kind == "tag":
            return CBORTag(value.tag, out[0])
        if not (freeze or isinstance(value, (IndefiniteFrozenList, FrozenList))):
            return IndefiniteList(out) if isinstance(value, IndefiniteList) else out
        is_indefinite = isinstance(value, (IndefiniteFrozenList, IndefiniteList))
        fl = IndefiniteFrozenList(out) if is_indefinite else FrozenList(out)
        fl.freeze()
        return fl

    result = visit(root, freeze)
    if result is not _DEEP_END:
        return result
    while True:
        frame = stack[-1]
        child: Any = next(frame.children, _DEEP_END)
        if child is _DEEP_END:
            stack.pop()
            result = finish(frame)
            if not stack:
                return result
            add(stack[-1], result)
            continue
        result = visit(*child)
        if result is not _DEEP_END:
            add(frame, result)


@typechecked
class CBORSerializable:
    """
    CBORSerializable standardizes the interfaces a class should implement in order for it to be serialized to and
    deserialized from CBOR.

    Two required interfaces to implement are :meth:`to_primitive` and :meth:`from_primitive`.
    :meth:`to_primitive` converts an object to a CBOR primitive type (see :const:`Primitive`), which could be then
    encoded by CBOR library. :meth:`from_primitive` restores an object from a CBOR primitive type.

    To convert a CBORSerializable to CBOR, use :meth:`to_cbor`.
    To restore a CBORSerializable from CBOR, use :meth:`from_cbor`.

    .. note::
        :meth:`to_primitive` needs to return a pure CBOR primitive type, meaning that the returned value and all its
        child elements have to be CBOR primitives, which could mean a good amount of work. An alternative but simpler
        approach is to implement :meth:`to_shallow_primitive` instead. `to_shallow_primitive` allows the returned object
        to be either CBOR :const:`Primitive` or a :class:`CBORSerializable`, as long as the :class:`CBORSerializable`
        does not refer to itself, which could cause infinite loops.
    """

    # No instance dict at this level, so that subclasses which declare ``__slots__``
    # (hashes, transaction inputs) are really slotted. Subclasses that do not
    # declare ``__slots__`` still get a ``__dict__`` as before.
    __slots__ = ()

    # The original bytes of a value decoded by ``from_cbor``, for the types Haskell
    # memoizes (see ``_Memo``). A class attribute, so that a value without them and
    # slotted classes pay nothing.
    _cbor_memo: ClassVar[Optional[_Memo]] = None

    # Whether ``from_cbor`` records the original bytes of values of this class.
    _MEMOIZE: ClassVar[bool] = False

    @property
    @typeguard_ignore
    def original_cbor(self) -> Optional[bytes]:
        """The bytes this value was decoded from, when it keeps them, else ``None``.

        Values of the types Haskell memoizes (``MemoBytes``) keep them when they are
        decoded with :meth:`from_cbor`: transaction bodies, transaction outputs,
        witness sets, redeemers, Plutus data, native scripts and auxiliary data. While
        the value is unchanged, :meth:`to_cbor` returns exactly these bytes and every
        hash of the value is computed over them.
        """
        memo = self._cbor_memo
        return None if memo is None else memo.raw

    @typeguard_ignore
    def _attach_cbor_memo(
        self, data: bytes, start: int, end: int, spans: Optional[CBORSpans] = None
    ) -> None:
        """Record the original bytes ``data[start:end]`` of this decoded value and
        of the memoized values inside it. Called by :meth:`from_cbor`. ``spans``
        may be passed to reuse a reader over ``data``."""
        if self._MEMOIZE:
            set_memo(self, data, start, end)

    def to_shallow_primitive(self) -> Union[Primitive, CBORSerializable]:
        """
        Convert the instance to a CBOR primitive. If the primitive is a container, e.g. list, dict, the type of
        its elements could be either a Primitive or a CBORSerializable.

        Returns:
            :const:`Primitive`: A CBOR primitive.

        Raises:
            SerializeException: When the object could not be converted to CBOR primitive
                types.
        """
        raise NotImplementedError(
            f"'to_shallow_primitive()' is not implemented by {self.__class__}."
        )

    @typeguard_ignore
    def to_primitive(self) -> Primitive:
        """Convert the instance and its elements to CBOR primitives recursively.

        Returns:
            :const:`Primitive`: A CBOR primitive.

        Raises:
            SerializeException: When the object or its elements could not be converted to
                CBOR primitive types.
        """
        # Delegate to a private, *un-annotated* worker so the recursive descent is not
        # instrumented. The public method keeps its ``-> Primitive`` annotation for
        # readers and type checkers, but is excluded from runtime type checking: the
        # typeguard check of the whole returned tree against the ``Primitive`` Union
        # cost more than the conversion itself, and it ran on every hash and every
        # de-duplication of a set element during decode. ``validate`` still checks
        # field types before encoding. The produced value is byte-for-byte identical.
        return self._to_primitive()

    def _to_primitive(self):
        # NOTE: intentionally un-annotated so the ``@typechecked`` class decorator does
        # not wrap this hot recursive worker with a return-type check.
        result = self.to_shallow_primitive()
        # While encoding to bytes, memoized values inside are written as their
        # original bytes (see ``_Memo``).
        encoding = _ENCODING.get()

        limit = _DFS_RECURSION_DEPTH

        def _dfs(value, freeze=False, depth=0):
            tv = type(value)
            # Fast path for scalar leaves (the large majority of nodes), skipping the
            # isinstance cascade below.
            if tv in _SCALAR_TYPES:
                return value
            if depth > limit:
                # ``depth`` containers are open: the rest of the subtree is converted
                # the same way without recursion (see ``_deep_primitive``).
                return _deep_primitive(value, freeze, encoding)
            depth += 1
            if isinstance(value, CBORSerializable):
                if encoding:
                    memo = value._cbor_memo
                    if memo is not None:
                        return RawCBOR(_memo_bytes(value, memo))
                # Preserve polymorphic dispatch: subclasses that override
                # ``to_primitive`` must run their override (and its own type check).
                # For everything that uses the base implementation, recurse through the
                # cheap un-annotated worker to avoid redundant typeguard return checks.
                if type(value).to_primitive is CBORSerializable.to_primitive:
                    return _dfs(value._to_primitive(), freeze, depth)
                return _dfs(value.to_primitive(), freeze, depth)
            elif isinstance(value, IndefiniteDict):
                # Rebuild through a plain dict (IndefiniteFrozenDict rejects item
                # assignment) and keep the indefinite-length header when frozen.
                _items = {
                    _dfs(k, True, depth): _dfs(v, freeze, depth)
                    for k, v in value.items()
                }
                if freeze or isinstance(value, IndefiniteFrozenDict):
                    return IndefiniteFrozenDict(_items)
                return IndefiniteDict(_items)
            elif isinstance(value, (dict, OrderedDict, defaultdict)):
                _dict = type(value)()
                if hasattr(value, "default_factory"):
                    _dict.setdefault(value.default_factory)
                for k, v in value.items():
                    _dict[_dfs(k, True, depth)] = _dfs(v, freeze, depth)
                if freeze:
                    return FrozenDict(_dict)
                return _dict
            elif isinstance(value, set):
                _set = set(_dfs(v, True, depth) for v in value)
                if freeze:
                    return frozenset(_set)
                return _set
            elif isinstance(value, tuple):
                return tuple(_dfs(v, freeze, depth) for v in value)
            elif isinstance(
                value, (IndefiniteFrozenList, FrozenList, IndefiniteList, list)
            ):
                if encoding and (tv is MemoList or tv is IndefiniteList):
                    memo = value._cbor_memo
                    if memo is not None:
                        return RawCBOR(_memo_bytes(value, memo))
                # Iterate the underlying storage for a plain IndefiniteList (a UserList)
                # to avoid the slow collections.abc.Sequence.__iter__ generator. Must use
                # an identity check: IndefiniteFrozenList is a subclass with no usable .data.
                src = value.data if tv is IndefiniteList else value
                _list = [_dfs(v, freeze, depth) for v in src]

                already_frozen = isinstance(value, (IndefiniteFrozenList, FrozenList))
                should_freeze = already_frozen or freeze

                if not should_freeze:
                    return (
                        IndefiniteList(_list)
                        if isinstance(value, IndefiniteList)
                        else _list
                    )

                is_indefinite = isinstance(
                    value, (IndefiniteFrozenList, IndefiniteList)
                )
                fl = IndefiniteFrozenList(_list) if is_indefinite else FrozenList(_list)
                fl.freeze()
                return fl
            elif isinstance(value, CBORTag):
                return CBORTag(value.tag, _dfs(value.value, freeze, depth))
            else:
                return value

        return _dfs(result)

    def validate(self):
        """Validate the data stored in the current instance. Defaults to always pass.

        Raises:
            InvalidDataException: When the data is invalid.
        """
        type_hints = _cached_type_hints(self.__class__)

        def _check_recursive(value, type_hint):
            if type_hint is Any:
                return True

            if isinstance(value, CBORSerializable):
                value.validate()

            origin = getattr(type_hint, "__origin__", None)
            if origin is None:
                return isinstance(value, type_hint)
            elif origin is ClassVar:
                return _check_recursive(value, type_hint.__args__[0])
            elif origin is Union:
                return any(_check_recursive(value, arg) for arg in type_hint.__args__)
            elif origin is Dict or isinstance(value, (dict, FrozenDict)):
                key_type, value_type = type_hint.__args__
                return all(
                    _check_recursive(k, key_type) and _check_recursive(v, value_type)
                    for k, v in value.items()
                )
            elif origin in (list, set, tuple, frozenset, OrderedSet):
                if value is None:
                    return True
                args = type_hint.__args__
                if len(args) == 1:
                    return all(_check_recursive(item, args[0]) for item in value)
                elif len(args) > 1:
                    return all(
                        _check_recursive(item, arg) for item, arg in zip(value, args)
                    )
            return True  # We don't know how to check this type

        for field_name, field_type in type_hints.items():
            field_value = getattr(self, field_name)
            if not _check_recursive(field_value, field_type):
                raise TypeError(
                    f"Field '{field_name}' should be of type {field_type}, "
                    f"got {repr(field_value)} instead."
                )

    def to_validated_primitive(self):
        """Convert the instance and its elements to CBOR primitives recursively with data validated by :meth:`validate`
        method.

        Returns:
            :const:`Primitive`: A CBOR primitive.

        Raises:
            SerializeException: When the object or its elements could not be converted to
                CBOR primitive types.
        """
        # NOTE: intentionally un-annotated return type so the ``@typechecked`` class
        # decorator does not re-validate the result against the large ``Primitive`` Union.
        # ``to_primitive`` (called below) already return-checks the value exactly once.
        self.validate()
        return self.to_primitive()

    @classmethod
    def from_primitive(
        cls: Type[CBORBase], value: Any, type_args: Optional[tuple] = None
    ) -> CBORBase:
        """Turn a CBOR primitive to its original class type.

        Args:
            cls (CBORBase): The original class type.
            value (:const:`Primitive`): A CBOR primitive.
            type_args (Optional[tuple]): Type arguments for the class.

        Returns:
            CBORBase: A CBOR serializable object.

        Raises:
            DeserializeException: When the object could not be restored from primitives.
        """
        raise NotImplementedError(
            f"'from_primitive()' is not implemented by {cls.__name__}."
        )

    def to_cbor(self) -> bytes:
        """Encode a Python object into CBOR bytes.

        Returns:
            bytes: Python object encoded in cbor bytes.

        Examples:
            >>> class Test(CBORSerializable):
            ...     def __init__(self, number1, number2):
            ...         self.number1 = number1
            ...         self.number2 = number2
            ...
            ...     def to_primitive(value):
            ...         return [value.number1, value.number2]
            ...
            ...     @classmethod
            ...     def from_primitive(cls, value):
            ...         return cls(value[0], value[1])
            ...
            ...     def __repr__(self):
            ...         return f"Test({self.number1}, {self.number2})"
            >>> a = Test(1, 2)
            >>> a.to_cbor().hex()
            '820102'
        """
        return dumps(self, default=default_encoder)

    def to_cbor_hex(self) -> str:
        """Encode a Python object into CBOR hex.

        Returns:
            str: Python object encoded in cbor hex string.
        """
        return self.to_cbor().hex()

    @classmethod
    @typeguard_ignore
    def from_cbor(
        cls: Type[CBORBase],
        payload: Union[str, bytes],
        *,
        protocol_version: Optional[int] = None,
    ) -> CBORBase:
        """Restore a CBORSerializable object from a CBOR.

        The CBOR rules of the Haskell ledger apply: exact record sizes, bytes where the
        CDDL says bytes, integer domains, and the rules of the decoder version
        ``protocol_version``. Values of the types Haskell memoizes keep their original
        bytes (:attr:`original_cbor`), and their hashes are computed over them.

        Args:
            payload (Union[str, bytes]): CBOR bytes or hex string to restore from.
            protocol_version (Optional[int]): The major protocol version to decode at,
                as Haskell's decoder ``Version``. The node decodes a transaction at its
                era's ``eraProtVerLow`` (9 for Conway, 7 for Babbage, 5 for Alonzo, ...).
                Defaults to 9, Conway.

        Returns:
            CBORBase: Restored CBORSerializable object of the specific subclass type.

        Examples:

            Basic use case:

            >>> class Test(CBORSerializable):
            ...     def __init__(self, number1, number2):
            ...         self.number1 = number1
            ...         self.number2 = number2
            ...
            ...     def to_primitive(value):
            ...         return [value.number1, value.number2]
            ...
            ...     @classmethod
            ...     def from_primitive(cls, value):
            ...         return cls(value[0], value[1])
            ...
            ...     def __repr__(self):
            ...         return f"Test({self.number1}, {self.number2})"
            >>> a = Test(1, 2)
            >>> cbor_hex = a.to_cbor_hex()
            >>> print(Test.from_cbor(cbor_hex))
            Test(1, 2)

            For a CBORSerializable that has CBORSerializables as attributes, we will need to pass
            each child value to the :meth:`from_primitive` method of its corresponding CBORSerializable. Example:

            >>> class TestParent(CBORSerializable):
            ...     def __init__(self, number1, test):
            ...         self.number1 = number1
            ...         self.test = test
            ...
            ...     def to_shallow_primitive(value): # Implementing `to_shallow_primitive` simplifies the work.
            ...         return [value.number1, value.test]
            ...
            ...     @classmethod
            ...     def from_primitive(cls, value):
            ...         test = Test.from_primitive(value[1]) # Restore test by passing `value[1]` to
            ...                                              # `Test.from_primitive`
            ...         return cls(value[0], test)
            ...
            ...     def __repr__(self):
            ...         return f"TestParent({self.number1}, {self.test})"
            >>> a = Test(1, 2)
            >>> b = TestParent(3, a)
            >>> b
            TestParent(3, Test(1, 2))
            >>> cbor_hex = b.to_cbor_hex()
            >>> cbor_hex
            '8203820102'
            >>> print(TestParent.from_cbor(cbor_hex))
            TestParent(3, Test(1, 2))

        """
        if type(payload) is str:
            payload = bytes.fromhex(payload)

        if not isinstance(payload, bytes):
            raise DeserializeException(
                f"from_cbor expects bytes or a hex string, got {type(payload).__name__}"
            )

        # Mark the decode as coming from CBOR for the duration of the call, so that
        # ``from_primitive`` methods apply the CBOR rules (exact record sizes, bytes
        # where the CDDL says bytes, version gates) rather than their Python
        # conveniences.
        with decode_context(protocol_version):
            value = loads(payload)
            obj = cls.from_primitive(value)
            if isinstance(obj, CBORSerializable):
                obj._attach_cbor_memo(payload, 0, len(payload))
            return obj

    def __repr__(self):
        return pformat(
            {k: v for k, v in vars(self).items() if k != "_cbor_memo"}, indent=2
        )

    @property
    def json_type(self) -> str:
        """
        Return the class name of the CBORSerializable object.

        This property provides a default string representing the type of the object for use in JSON serialization.

        Returns:
            str: The class name of the object.
        """
        return self.__class__.__name__

    @property
    def json_description(self) -> str:
        """
        Return the docstring of the CBORSerializable object's class.

        This property provides a default string description of the object for use in JSON serialization.

        Returns:
            str: The docstring of the object's class.
        """
        return self.__class__.__doc__ or "Generated with PyCardano"

    def to_json(
        self,
        key_type: Optional[str] = None,
        description: Optional[str] = None,
        **kwargs,
    ) -> str:
        """
        Convert the CBORSerializable object to a JSON string containing type, description, and CBOR hex.

        This method returns a JSON representation of the object, including its type, description, and CBOR hex encoding.

        Args:
            key_type (str): The type to use in the JSON output. Defaults to the class name.
            description (str): The description to use in the JSON output. Defaults to the class docstring.
            **kwargs: Extra key word arguments to be passed to `json.dumps()`

        Returns:
            str: The JSON string representation of the object.
        """
        if "indent" not in kwargs:
            kwargs["indent"] = 2

        return json.dumps(
            {
                "type": key_type or self.json_type,
                "description": description or self.json_description,
                "cborHex": self.to_cbor_hex(),
            },
            **kwargs,
        )

    @classmethod
    def from_json(cls: Type[CBORSerializable], data: str) -> CBORSerializable:
        """
        Load a CBORSerializable object from a JSON string containing its CBOR hex representation.

        Args:
            data (str): The JSON string to load the object from.

        Returns:
            CBORSerializable: The loaded CBORSerializable object.

        Raises:
            DeserializeException: If the loaded object is not of the expected type.
        """
        obj = json.loads(data)

        k = cls.from_cbor(obj["cborHex"])

        if not isinstance(k, cls):
            raise DeserializeException(
                f"Expected type {cls.__name__} but got {type(k).__name__}."
            )

        return k

    def save(
        self,
        path: str,
        key_type: Optional[str] = None,
        description: Optional[str] = None,
        **kwargs,
    ):
        """
        Save the CBORSerializable object to a file in JSON format.

        This method writes the object's JSON representation to the specified file path.
         It raises an error if the file already exists and is not empty.

        Args:
            path (str): The file path to save the object to.
            key_type (str, optional): The type to use in the JSON output. Defaults to the class name.
            description (str, optional): The description to use in the JSON output. Defaults to the class docstring.
            **kwargs: Extra key word arguments to be passed to `json.dumps()`

        Raises:
            IOError: If the file already exists and is not empty.
        """
        if os.path.isfile(path) and os.stat(path).st_size > 0:
            raise IOError(f"File {path} already exists!")
        with open(path, "w") as f:
            f.write(self.to_json(key_type=key_type, description=description, **kwargs))

    @classmethod
    def load(cls, path: str):
        """
        Load a CBORSerializable object from a file containing its JSON representation.

        Args:
            path (str): The file path to load the object from.

        Returns:
            CBORSerializable: The loaded CBORSerializable object.
        """
        with open(path) as f:
            return cls.from_json(f.read())


# Resolving type hints and introspecting from_primitive signatures is expensive and
# is otherwise repeated on every (de)serialization. Both depend only on the class, so
# cache them. WeakKeyDictionary lets dynamically-created classes be garbage collected.
_TYPE_HINTS_CACHE: "WeakKeyDictionary[type, Dict[str, Any]]" = WeakKeyDictionary()
_ACCEPTS_TYPE_ARGS_CACHE: "WeakKeyDictionary[type, bool]" = WeakKeyDictionary()


def _cached_type_hints(cls: type) -> Dict[str, Any]:
    """Return ``get_type_hints(cls)``, memoized per class."""
    hints = _TYPE_HINTS_CACHE.get(cls)
    if hints is None:
        hints = get_type_hints(cls)
        _TYPE_HINTS_CACHE[cls] = hints
    return hints


def _accepts_type_args(t: type) -> bool:
    """Whether ``t.from_primitive`` declares a ``type_args`` parameter, memoized per class.

    ``t`` may be a typing generic alias (e.g. ``OrderedSet[int]``) which is not always
    weakly referenceable, so only concrete classes are cached.
    """
    if not isclass(t):
        return "type_args" in getfullargspec(t.from_primitive).args  # type: ignore[attr-defined]
    accepts = _ACCEPTS_TYPE_ARGS_CACHE.get(t)
    if accepts is None:
        accepts = "type_args" in getfullargspec(t.from_primitive).args
        _ACCEPTS_TYPE_ARGS_CACHE[t] = accepts
    return accepts


_FIELDS_CACHE: "WeakKeyDictionary[type, tuple]" = WeakKeyDictionary()


def _cached_fields(cls: type) -> tuple:
    """Return ``dataclasses.fields(cls)``, memoized per class. The field set is
    class-invariant, so recomputing it on every (de)serialization is wasted work."""
    flds = _FIELDS_CACHE.get(cls)
    if flds is None:
        flds = fields(cls)
        _FIELDS_CACHE[cls] = flds
    return flds


# A "decode plan" is a callable ``plan(v) -> restored`` that resolves the per-field
# type dispatch once and is then reused for every value of that field type. The
# dispatch (issubclass / __origin__ / isinstance / try-except chains) depends only on
# the field TYPE, not on the value, so it is hoisted out of the per-value hot path.
#
# Plans are memoized per type. The cache is a WeakKeyDictionary so dynamically-created
# classes (and the typing aliases that reference them, e.g. ``List[SomeClass]``) are
# collected with their owning class. Types that are not weakly referenceable fall back
# to building the plan on the fly without caching, preserving behavior exactly.
_DECODE_PLAN_CACHE: "WeakKeyDictionary[Any, Callable[[Any], Any]]" = WeakKeyDictionary()


def _build_decode_plan(t: typing.Type) -> Callable[[Any], Any]:
    """Resolve the decode strategy for type ``t`` once and return a ``plan(v)`` callable.

    The returned callable reproduces exactly the branch of the original
    ``_restore_typed_primitive`` chain that ``t`` would have taken, including the same
    DeserializeException cases, the same Union fallback order, and list/dict/Optional
    handling and IndefiniteList preservation.
    """

    is_cbor_serializable = False
    try:
        is_cbor_serializable = issubclass(t, CBORSerializable)
    except TypeError:
        # Handle the case when t is a generic alias
        origin = typing.get_origin(t)
        if origin is not None:
            try:
                is_cbor_serializable = issubclass(origin, CBORSerializable)
            except TypeError:
                pass

    # NOTE: the original chain tests ``t is Any or (t in PRIMITIVE_TYPES and
    # isinstance(v, t))`` first. For ``Any`` the value always passes through. For a
    # primitive type, the value passes through only when ``isinstance(v, t)`` holds,
    # otherwise the original code falls through to the remaining branches (which, for a
    # primitive ``t``, ultimately raise). We must preserve that fall-through, so primitive
    # types that are ALSO special-cased below (ByteString, IndefiniteList) resolve to the
    # combined behavior rather than a pure pass-through.
    if t is Any:
        return _identity

    in_primitive = t in PRIMITIVE_TYPES

    if is_cbor_serializable:
        # ``t`` is a CBORSerializable (possibly a generic alias). Resolve type_args once.
        # ``from_primitive`` and ``args`` are bound once here and captured by the closure,
        # so the per-value path does no attribute lookup or argspec work.
        from_primitive = t.from_primitive
        if _accepts_type_args(t):
            args = typing.get_args(t)

            def plan(v):
                return from_primitive(v, type_args=args)

        else:

            def plan(v):
                return from_primitive(v)

        if (
            in_primitive
        ):  # pragma: no cover - no CBORSerializable type is a PRIMITIVE_TYPE
            # Defensive mirror of the original short-circuit for a CBORSerializable that
            # is also a primitive type. No such type exists, so this never executes.
            def plan_primitive_cbor(v, _t=t, _plan=plan):
                return v if isinstance(v, _t) else _plan(v)

            return plan_primitive_cbor
        return plan

    has_origin = hasattr(t, "__origin__")
    origin = t.__origin__ if has_origin else None

    if has_origin and origin is list:
        t_args = t.__args__
        if len(t_args) != 1:  # pragma: no cover - typing guarantees exactly one arg
            # Defensive: defer the error to call time to match the original.
            def plan_bad_list(v, _t_args=t_args):
                raise DeserializeException(
                    f"List types need exactly one type argument, but got {_t_args}"
                )

            return plan_bad_list
        sub_plan = _decode_plan(t_args[0])

        def plan_list(v, _sub=sub_plan):
            # Tolerate the ``tuple`` cbor2 6.x yields for arrays nested in a CBORTag
            # value (immutable decode); the original feat/cbor2 path normalized it to a
            # ``list``. IndefiniteList is a list subclass and is preserved as-is.
            if not isinstance(v, (list, tuple, IndefiniteList)):
                raise _ShapeMismatch(f"Expected type list but got {type(v)}")
            restored = [_sub(w) for w in v]
            if isinstance(v, tuple):
                return list(restored)
            return v.__class__(restored)

        if (
            in_primitive
        ):  # pragma: no cover - a List[...] alias is never a PRIMITIVE_TYPE

            def plan_primitive_list(v, _t=t, _plan=plan_list):
                return v if isinstance(v, _t) else _plan(v)

            return plan_primitive_list
        return plan_list

    if isclass(t) and t == ByteString:
        # ByteString is in PRIMITIVE_TYPES, so the original returns ``v`` unchanged when
        # ``isinstance(v, ByteString)``; only a raw ``bytes`` reaches the ByteString
        # branch and gets wrapped. Anything else raises.
        def plan_bytestring(v):
            if isinstance(v, ByteString):
                return v
            if not isinstance(v, bytes):
                raise DeserializeException(f"Expected type bytes but got {type(v)}")
            return ByteString(v)

        return plan_bytestring

    if has_origin and origin is dict:
        t_args = t.__args__
        if len(t_args) != 2:  # pragma: no cover - typing guarantees exactly two args

            def plan_bad_dict(v, _t_args=t_args):
                raise DeserializeException(
                    f"Dict types need exactly two type arguments, but got {_t_args}"
                )

            return plan_bad_dict
        key_plan = _decode_plan(t_args[0])
        val_plan = _decode_plan(t_args[1])

        def plan_dict(v, _kp=key_plan, _vp=val_plan, _what=str(t)):
            if type(v) is DuplicateKeyMap:
                pairs = v.pairs
                v = resolve_duplicate_keys(v, _what)
                if decoding_cbor():
                    # Every pair decodes; the last entry of a key is kept.
                    return {_kp(key): _vp(val) for key, val in pairs}
            # Tolerate the cbor2 6.x ``frozendict`` for maps nested in a CBORTag value.
            if not isinstance(v, (dict, FrozenDict)):
                raise _ShapeMismatch(f"Expected dict type but got {type(v)}")
            return {_kp(key): _vp(val) for key, val in v.items()}

        if (
            in_primitive
        ):  # pragma: no cover - a Dict[...] alias is never a PRIMITIVE_TYPE

            def plan_primitive_dict(v, _t=t, _plan=plan_dict):
                return v if isinstance(v, _t) else _plan(v)

            return plan_primitive_dict
        return plan_dict

    if has_origin and (origin is Union or origin is Optional):
        t_args = t.__args__
        sub_plans = [_decode_plan(a) for a in t_args]
        present = [p for a, p in zip(t_args, sub_plans) if a is not type(None)]
        if len(present) == 1 and len(sub_plans) == 2:
            # ``Optional[X]``: a value that is not None can only be an X, so X's own
            # error is the error (as Haskell's ``decodeNullStrictMaybe`` and
            # optional record fields report the field decoder's failure).
            def plan_optional(v, _present=present[0]):
                return None if v is None else _present(v)

            return plan_optional

        def plan_union(v, _subs=sub_plans, _t_args=t_args):
            errors = []
            for sub in _subs:
                try:
                    return sub(v)
                except _ShapeMismatch:
                    pass
                except DeserializeException as e:
                    errors.append(e)
            if len(errors) == 1 or (
                errors and all(str(e) == str(errors[0]) for e in errors)
            ):
                # Only one alternative takes a value of this shape, or all that take
                # it fail the same way (a plain list of certificates is both a list
                # and, before version 9, a set): that error is the error.
                raise errors[0]
            raise (DeserializeException if errors else _ShapeMismatch)(
                f"Cannot deserialize object: \n{v}\n in any valid type from {_t_args}."
            )

        codes = [getattr(a, "_CODE", None) if isclass(a) else None for a in t_args]
        if all(type(c) is int for c in codes) and len(set(codes)) == len(codes):
            # A sum of coded records (certificates): the tag selects the alternative,
            # as Haskell's ``decodeRecordSum`` does, and its own error is the error.
            unknown_key = getattr(t_args[0], "_haskell_unknown_key", None)

            def plan_coded(
                v,
                _by_code=dict(zip(codes, sub_plans)),
                _any=plan_union,
                _unknown=unknown_key,
            ):
                if (
                    isinstance(v, (list, tuple, IndefiniteList))
                    and v
                    and type(v[0]) is int
                ):
                    sub = _by_code.get(v[0])
                    if sub is not None:
                        return sub(v)
                    if _unknown is not None and decoding_cbor() and v[0] >= 0:
                        raise _unknown(v[0])
                return _any(v)

            return plan_coded
        return plan_union

    if isclass(t) and issubclass(t, IndefiniteList):
        # IndefiniteList is in PRIMITIVE_TYPES: original returns ``v`` unchanged when it
        # is already an instance; otherwise it constructs ``t(v)``.
        def plan_indefinite(v, _t=t):
            if isinstance(v, _t):
                return v
            try:
                return _t(v)
            except TypeError:
                raise DeserializeException(
                    f"Can not initialize IndefiniteList from {v}"
                )

        return plan_indefinite

    if in_primitive:
        # Plain primitive type (int, bytes, str, ...): pass through when the value
        # matches, otherwise the original chain raised at the end.
        def plan_primitive(v, _t=t):
            if isinstance(v, _t):
                return v
            raise _ShapeMismatch(f"Cannot deserialize object: \n{v}\n to type {_t}.")

        return plan_primitive

    def plan_unsupported(v, _t=t):
        raise DeserializeException(f"Cannot deserialize object: \n{v}\n to type {_t}.")

    return plan_unsupported


_UNION_ORIGINS: tuple = (Union,) + (
    (types.UnionType,) if hasattr(types, "UnionType") else ()
)


def _contains_union(t: Any) -> bool:
    """Whether ``t`` is a ``Union`` or has one among its (nested) type arguments."""
    if typing.get_origin(t) in _UNION_ORIGINS:
        return True
    return any(_contains_union(a) for a in typing.get_args(t))


def _decode_plan(t: typing.Type) -> Callable[[Any], Any]:
    """Return a memoized decode plan for ``t``, building it on first use.

    Types containing a ``Union`` are not shared through the cache: ``Union`` equality
    and hash ignore member order (``Union[A, B] == Union[B, A]``), but a union plan
    tries its members in declaration order, so a cached plan for one ordering would
    be served for the other. Each field still memoizes its own plan through
    ``_lazy_field_handler``.
    """
    if _contains_union(t):
        return _build_decode_plan(t)
    try:
        plan = _DECODE_PLAN_CACHE.get(t)
    except TypeError:  # pragma: no cover - real field types are hashable
        # ``t`` is not hashable; should not happen for real field types, but be safe.
        return _build_decode_plan(t)
    if plan is not None:
        return plan
    plan = _build_decode_plan(t)
    try:
        _DECODE_PLAN_CACHE[t] = plan
    except TypeError:  # pragma: no cover - real field types are weakly referenceable
        # ``t`` is not weakly referenceable on this interpreter; skip caching.
        pass
    return plan


def _lazy_field_handler(t: typing.Type) -> Callable[[Any], Any]:
    """Return a handler ``h(v)`` that decodes a field value of type ``t``.

    The decode plan for ``t`` is resolved on first use rather than eagerly, exactly
    mirroring the original lazy behavior: a field that is never decoded (e.g. an absent
    optional whose annotation cannot even be turned into a plan) never triggers plan
    construction. After the first call the resolved plan is invoked directly.
    """
    box: List[Callable[[Any], Any]] = []

    def handler(v):
        if box:
            return box[0](v)
        plan = _decode_plan(t)
        box.append(plan)
        return plan(v)

    return handler


def _restore_typed_primitive(
    t: typing.Type, v: Primitive
) -> Union[Primitive, CBORSerializable]:
    """Try to restore a value back to its original type based on information given in field.

    Args:
        f (type): A type
        v (:const:`Primitive`): A CBOR primitive.

    Returns:
        Union[:const:`Primitive`, CBORSerializable]: A CBOR primitive or a CBORSerializable.
    """
    return _decode_plan(t)(v)


# Per-class plan for restoring an ArrayCBORSerializable from a list of primitives. Each
# entry is ``(field_name, handler)`` where ``handler(v)`` restores one field's value.
# Resolving the field list, type hints, and the per-field decode strategy depends only on
# the class, so it is computed once and reused for every instance.
_ARRAY_FIELD_PLAN_CACHE: (
    "WeakKeyDictionary[type, List[typing.Tuple[str, Callable[[Any], Any]]]]"
) = WeakKeyDictionary()

# Per-class ``(min, max)`` element count of the CBOR array. Every init field is one
# element; trailing fields marked ``optional`` may be left out. Haskell decodes
# records with an exact size (``decodeRecordNamed``), so anything outside the range
# is refused instead of being ignored or stored as ``unknown_field<n>``.
_ARRAY_ARITY_CACHE: "WeakKeyDictionary[type, typing.Tuple[int, int]]" = (
    WeakKeyDictionary()
)


def _array_arity(cls: type) -> typing.Tuple[int, int]:
    arity = _ARRAY_ARITY_CACHE.get(cls)
    if arity is None:
        init_fields = [f for f in _cached_fields(cls) if f.init]
        required = sum(1 for f in init_fields if not f.metadata.get("optional"))
        arity = (required, len(init_fields))
        try:
            _ARRAY_ARITY_CACHE[cls] = arity
        except TypeError:  # pragma: no cover - real classes are weakly referenceable
            pass
    return arity


def _array_field_plan(
    cls: type,
) -> List[typing.Tuple[str, Callable[[Any], Any]]]:
    plan = _ARRAY_FIELD_PLAN_CACHE.get(cls)
    if plan is not None:
        return plan
    type_hints = _cached_type_hints(cls)
    plan = []
    for f in _cached_fields(cls):
        if not f.init:
            continue
        # Preserve the original lazy resolution of the (possibly string) annotation to a
        # concrete type, including the in-place mutation of ``f.type`` other code relies on.
        if not isclass(f.type):
            f.type = type_hints[f.name]
        if "object_hook" in f.metadata:
            hook = f.metadata["object_hook"]
            handler: Callable[[Any], Any] = hook
        else:
            handler = _lazy_field_handler(cast(Any, f.type))
        plan.append((f.name, handler))
    try:
        _ARRAY_FIELD_PLAN_CACHE[cls] = plan
    except TypeError:  # pragma: no cover - real classes are weakly referenceable
        pass
    return plan


# Per-class plan for restoring a MapCBORSerializable. Maps each CBOR key to
# ``(field_name, handler)`` where ``handler(v)`` restores the value for that field.
_MAP_FIELD_PLAN_CACHE: (
    "WeakKeyDictionary[type, Dict[Any, typing.Tuple[str, Callable[[Any], Any]]]]"
) = WeakKeyDictionary()


def _is_optional_key(cls: type, key: Any) -> bool:
    """Whether ``key`` is a field of map-encoded ``cls`` marked ``"optional": True``."""
    return any(
        f.metadata.get("key", f.name) == key and f.metadata.get("optional", False)
        for f in _cached_fields(cls)
    )


def _map_field_plan(
    cls: type,
) -> Dict[Any, typing.Tuple[str, Callable[[Any], Any]]]:
    plan = _MAP_FIELD_PLAN_CACHE.get(cls)
    if plan is not None:
        return plan
    type_hints = _cached_type_hints(cls)
    plan = {}
    for f in _cached_fields(cls):
        if not f.init:  # pragma: no cover - map serializable fields are init fields
            continue
        key = f.metadata.get("key", f.name)
        if not isclass(f.type):
            f.type = type_hints[f.name]
        if "object_hook" in f.metadata:
            handler: Callable[[Any], Any] = f.metadata["object_hook"]
        else:
            handler = _lazy_field_handler(cast(Any, f.type))
        plan[key] = (f.name, handler)
    try:
        _MAP_FIELD_PLAN_CACHE[cls] = plan
    except TypeError:  # pragma: no cover - real classes are weakly referenceable
        pass
    return plan


ArrayBase = TypeVar("ArrayBase", bound="ArrayCBORSerializable")
"""A generic type that is bounded by ArrayCBORSerializable."""


@dataclass(repr=False)
class ArrayCBORSerializable(CBORSerializable):
    """
    A base class that can serialize its child `dataclass <https://docs.python.org/3/library/dataclasses.html>`_
    into a `CBOR array <https://datatracker.ietf.org/doc/html/rfc8610#section-3.4>`_.

    The class is useful when the position of each item in a list have its own semantic meaning.

    Examples:

        Basic usages:

        >>> from dataclasses import dataclass
        >>> @dataclass
        ... class Test1(ArrayCBORSerializable):
        ...     a: str
        ...     b: str=None
        >>> @dataclass
        ... class Test2(ArrayCBORSerializable):
        ...     c: str
        ...     test1: Test1
        >>> t = Test2(c="c", test1=Test1(a="a"))
        >>> t
        Test2(c='c', test1=Test1(a='a', b=None))
        >>> cbor_hex = t.to_cbor_hex() # doctest: +SKIP
        >>> cbor_hex # doctest: +SKIP
        '826163826161f6'
        >>> Test2.from_cbor(cbor_hex) # doctest: +SKIP
        Test2(c='c', test1=Test1(a='a', b=None))

        A value of `None` will be encoded as nil (#7.22) in cbor. This will become a problem if the field is meant to be
        optional. To exclude an optional attribute from cbor, we can use `field` constructor with a metadata field
        "optional" set to True and default value set to `None`.

        .. Note::
            In ArrayCBORSerializable, all non-optional fields have to be declared before any optional field.

        Example:

        >>> from dataclasses import dataclass, field
        >>> @dataclass
        ... class Test1(ArrayCBORSerializable):
        ...     a: str
        ...     b: str=field(default=None, metadata={"optional": True})
        >>> @dataclass
        ... class Test2(ArrayCBORSerializable):
        ...     c: str
        ...     test1: Test1
        >>> t = Test2(c="c", test1=Test1(a="a"))
        >>> t
        Test2(c='c', test1=Test1(a='a', b=None))
        >>> t.to_primitive() # Notice below that attribute "b" is not included in converted primitive.
        ['c', ['a']]
        >>> cbor_hex = t.to_cbor_hex() # doctest: +SKIP
        >>> cbor_hex # doctest: +SKIP
        '826163816161'
        >>> Test2.from_cbor(cbor_hex) # doctest: +SKIP
        Test2(c='c', test1=Test1(a='a', b=None))
    """

    __slots__ = ()

    def to_shallow_primitive(self) -> Primitive:
        """
        Returns:
            :const:`Primitive`: A CBOR primitive.

        Raises:
            SerializeException: When the object could not be converted to CBOR primitive
                types.
        """
        primitives = []
        for f in _cached_fields(type(self)):
            val = getattr(self, f.name)
            if val is None and f.metadata.get("optional"):
                continue
            primitives.append(val)
        return primitives

    _HASKELL_DECODER: ClassVar[Optional[typing.Tuple[str, str]]] = None
    """How Haskell decodes this record on the CBOR decode path, as ``(kind, name)``:

    * ``(RECD, "")``: ``decode (RecD ..)``; the size is checked before the fields and
      an indefinite-length array is refused;
    * ``(RECORD, name)``: ``decodeRecordNamed name``; definite or indefinite, the size
      is checked after the fields;
    * ``None``: the element count is checked before the fields, with pycardano's
      text.

    See :func:`pycardano._strict.size_mismatch` and :func:`pycardano._strict.recd`.
    """

    @classmethod
    @limit_primitive_type(list, tuple, IndefiniteList)
    def from_primitive(
        cls: Type[ArrayBase], values: Union[list, tuple, IndefiniteList]
    ) -> ArrayBase:
        """Restore a primitive value to its original class type.

        Args:
            cls (ArrayBase): The original class type.
            values (List[Primitive]): A list whose elements are CBOR primitives.

        Returns:
            :const:`ArrayBase`: Restored object.

        Raises:
            DeserializeException: When the object could not be restored from primitives.
        """
        field_plan = _array_field_plan(cls)
        low, high = _array_arity(cls)
        n_values = len(values)
        haskell = cls._HASKELL_DECODER if decoding_cbor() else None
        if haskell is not None and haskell[0] == RECD:
            recd(values, high)
        elif not low <= n_values <= high and decoding_cbor():
            # On the CBOR decode path the element count must match the record, as
            # Haskell's ``decodeRecordNamed`` requires. Python callers of
            # ``from_primitive`` keep the lenient behaviour below.
            if haskell is None:
                check_arity(cls.__name__, values, low, high)
            elif n_values < low:
                size_mismatch(haskell[0], haskell[1], values, low)

        restored_vals = [handler(v) for (_, handler), v in zip(field_plan, values)]
        if haskell is not None and n_values > high:
            # ``decodeRecordNamed`` decodes the fields, then finds the excess.
            size_mismatch(haskell[0], haskell[1], values, high)
        obj = cls(*restored_vals)
        n_fields = len(field_plan)
        for i in range(n_fields, n_values):
            setattr(obj, f"unknown_field{i - n_fields}", values[i])
        return obj

    def __repr__(self):
        return super().__repr__()


MapBase = TypeVar("MapBase", bound="MapCBORSerializable")
"""A generic type that is bounded by MapCBORSerializable."""


@dataclass(repr=False)
class MapCBORSerializable(CBORSerializable):
    """
    A base class that can serialize its child `dataclass <https://docs.python.org/3/library/dataclasses.html>`_
    into a `CBOR Map <https://datatracker.ietf.org/doc/html/rfc8610#section-3.5.1>`_.

    The class is useful when each key in a map have its own semantic meaning.

    Examples:

        Basic usage:

        >>> from dataclasses import dataclass, field
        >>> @dataclass
        ... class Test1(MapCBORSerializable):
        ...     a: str=""
        ...     b: str=""
        >>> @dataclass
        ... class Test2(MapCBORSerializable):
        ...     c: str=None
        ...     test1: Test1=field(default_factory=Test1)
        >>> t = Test2(test1=Test1(a="a"))
        >>> t
        Test2(c=None, test1=Test1(a='a', b=''))
        >>> t.to_primitive()
        {'c': None, 'test1': {'a': 'a', 'b': ''}}
        >>> cbor_hex = t.to_cbor_hex() # doctest: +SKIP
        >>> cbor_hex # doctest: +SKIP
        'a26163f6657465737431a261616161616260'
        >>> Test2.from_cbor(cbor_hex) # doctest: +SKIP
        Test2(c=None, test1=Test1(a='a', b=''))

        In the example above, all keys in the map share the same name as their corresponding attributes. However,
        sometimes we want to use different keys when serializing some attributes, this could be achieved by adding a
        "key" value to the metadata of a field. Example:

        >>> from dataclasses import dataclass, field
        >>> @dataclass
        ... class Test1(MapCBORSerializable):
        ...     a: str=field(default="", metadata={"key": "0"})
        ...     b: str=field(default="", metadata={"key": "1"})
        >>> @dataclass
        ... class Test2(MapCBORSerializable):
        ...     c: str=field(default=None, metadata={"key": "0", "optional": True})
        ...     test1: Test1=field(default_factory=Test1, metadata={"key": "1"})
        >>> t = Test2(test1=Test1(a="a"))
        >>> t
        Test2(c=None, test1=Test1(a='a', b=''))
        >>> t.to_primitive()
        {'1': {'0': 'a', '1': ''}}
        >>> cbor_hex = t.to_cbor_hex() # doctest: +SKIP
        >>> cbor_hex # doctest: +SKIP
        'a16131a261306161613160'
        >>> Test2.from_cbor(cbor_hex) # doctest: +SKIP
        Test2(c=None, test1=Test1(a='a', b=''))
    """

    def to_shallow_primitive(self) -> Primitive:
        primitives = {}
        for f in _cached_fields(type(self)):
            if "key" in f.metadata:
                key = f.metadata["key"]
            else:
                key = f.name
            if key in primitives:
                raise SerializeException(f"Key: '{key}' already exists in the map.")
            val = getattr(self, f.name)
            if val is None and f.metadata.get("optional"):
                continue
            primitives[key] = val
        return primitives

    @classmethod
    @limit_primitive_type(dict, FrozenDict, DuplicateKeyMap)
    def from_primitive(cls: Type[MapBase], values: Union[dict, FrozenDict]) -> MapBase:
        """Restore a primitive value to its original class type.

        Args:
            cls (MapBase): The original class type.
            values (:const:`Primitive`): A CBOR primitive.

        Returns:
            :const:`MapBase`: Restored object.

        Raises:
            :class:`pycardano.exception.DeserializeException`: When the object could not be restored from primitives.
        """
        if type(values) is DuplicateKeyMap:
            # A record encoded as a map refuses a repeated field at every protocol
            # version (``decodeSparse``, ``duplicateKey``, cardano-ledger-binary
            # ``Decoding/Coders.hs``; ``decodeSparseKeyed``, ``Decoder.hs``).
            seen: set = set()
            for key in values:
                if key in seen:
                    raise DeserializeException(
                        f"{cls.__name__}: duplicate field key {key!r}"
                    )
                seen.add(key)
        field_plan = _map_field_plan(cls)

        kwargs = {}
        for key in values:
            entry = field_plan.get(key)
            if entry is None:
                raise DeserializeException(f"Unexpected map key {key} in CBOR.")
            field_name, handler = entry
            value = values[key]
            if value is None and decoding_cbor() and _is_optional_key(cls, key):
                # An optional field is encoded by leaving its key out, never as null.
                # Haskell's map-encoded records (``SparseKeyed``, cardano-ledger-binary
                # ``Decoding/Coders.hs``: the transaction body, the post-Alonzo output,
                # the Alonzo auxiliary data, the parameter updates) run the field's own
                # decoder on whatever follows the key, and none accepts null
                # (``decodeBytes``, ``decodeWord8``, ``decodeListLenOrIndef``, ...). So
                # a null under an optional key is refused, not read as "absent".
                raise DeserializeException(
                    f"{cls.__name__}: field {key!r} is null (expected a value)"
                )
            kwargs[field_name] = handler(value)
        return cls(**kwargs)

    def __repr__(self):
        return super().__repr__()


DictBase = TypeVar("DictBase", bound="DictCBORSerializable")
"""A generic type that is bounded by DictCBORSerializable."""


class DictCBORSerializable(CBORSerializable):
    """A dictionary class where all keys share the same type and all values share the same type.

    Examples:

        >>> @dataclass
        ... class Test1(ArrayCBORSerializable):
        ...     a: int
        ...     b: str
        >>>
        >>> class Test2(DictCBORSerializable):
        ...     KEY_TYPE = str
        ...     VALUE_TYPE = Test1
        >>>
        >>> t = Test2()
        >>> t["x"] = Test1(a=1, b="x")
        >>> t["y"] = Test1(a=2, b="y")
        >>> primitives = t.to_primitive()
        >>> deserialized = Test2.from_primitive(primitives)
        >>> assert t == deserialized
        >>> t[1] = 2
        Traceback (most recent call last):
         ...
        typeguard.TypeCheckError: int is not an instance of str
    """

    KEY_TYPE = Type[Any]
    VALUE_TYPE = Type[Any]

    def __init__(self, *args, **kwargs):
        self.data = dict(*args, **kwargs)

    def __getattr__(self, item):
        return getattr(self.data, item)

    def __setitem__(self, key: Any, value: Any):
        check_type(key, self.KEY_TYPE)
        check_type(value, self.VALUE_TYPE)
        self.data[key] = value

    def __getitem__(self, key):
        return self.data[key]

    def __eq__(self, other):
        if isinstance(other, DictCBORSerializable):
            return self.data == other.data
        else:
            return False

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        return iter(self.data)

    def __delitem__(self, key):
        del self.data[key]

    def __repr__(self):
        return self.data.__repr__()

    def __copy__(self):
        copied = self.__class__(self)
        if self._cbor_memo is not None:
            copied._cbor_memo = self._cbor_memo
        return copied

    def __deepcopy__(self, memo):
        copied = self.__class__(deepcopy(self.data, memo))
        if self._cbor_memo is not None:
            copied._cbor_memo = self._cbor_memo
        return copied

    def validate(self):
        for key, value in self.data.items():
            if isinstance(key, CBORSerializable):
                key.validate()
            if isinstance(value, CBORSerializable):
                value.validate()

    def to_shallow_primitive(self) -> dict:
        # Sort keys in a map according to https://datatracker.ietf.org/doc/html/rfc7049#section-3.9
        def _get_sortable_val(key):
            if isinstance(key, CBORSerializable):
                cbor_bytes = key.to_cbor()
            else:
                cbor_bytes = dumps(key)
            return len(cbor_bytes), cbor_bytes

        return dict(sorted(self.data.items(), key=lambda x: _get_sortable_val(x[0])))

    @classmethod
    def _resolve_duplicate_keys(cls, value: DuplicateKeyMap) -> dict:
        """The map to restore from a map with a repeated key. By default Haskell's
        ``decodeMap``: refused from protocol version 9, the last entry kept before."""
        return resolve_duplicate_keys(value, cls.__name__)

    @classmethod
    @limit_primitive_type(dict, FrozenDict, DuplicateKeyMap)
    def from_primitive(cls: Type[DictBase], value: Union[dict, FrozenDict]) -> DictBase:
        """Restore a primitive value to its original class type.

        Args:
            cls (DictBase): The original class type.
            value (:const:`Primitive`): A CBOR primitive.

        Returns:
            :const:`DictBase`: Restored object.

        Raises:
            DeserializeException: When the object could not be restored from primitives.
        """
        items: Iterable[typing.Tuple[Any, Any]]
        if type(value) is DuplicateKeyMap:
            pairs = cast(DuplicateKeyMap, value).pairs
            value = cls._resolve_duplicate_keys(cast(DuplicateKeyMap, value))
            # Haskell decodes every pair before ``Map.fromList`` keeps the last
            # entry of a key, so the entries it drops must decode too.
            items = pairs if decoding_cbor() else value.items()
        else:
            items = value.items()
        restored = cls()
        for k, v in items:
            k = (
                cls.KEY_TYPE.from_primitive(k)  # type: ignore
                if isclass(cls.KEY_TYPE) and issubclass(cls.KEY_TYPE, CBORSerializable)
                else k
            )
            v = (
                cls.VALUE_TYPE.from_primitive(v)  # type: ignore
                if isclass(cls.VALUE_TYPE)
                and issubclass(cls.VALUE_TYPE, CBORSerializable)
                else _normalize_immutable(v)
            )
            restored[k] = v
        return restored

    def copy(self) -> DictCBORSerializable:
        return self.__class__(self)


@typechecked
def list_hook(
    cls: Type[CBORBase],
) -> Callable[[List[Primitive]], List[CBORBase]]:
    """A factory that generates a Callable which turns a list of Primitive to a list of CBORSerializables.

    Args:
        cls (CBORBase): The type of CBORSerializable the list will be converted to.

    Returns:
        Callable[[List[Primitive]], List[CBORBase]]: An Callable that restores a list of Primitive to a list of
            CBORSerializables.
    """
    return lambda vals: [cls.from_primitive(v) for v in vals]


# Element decode plans for OrderedSet, keyed by the identity of the element type.
# ``_decode_plan`` does not cache Union types (Union equality ignores member order),
# but the element type of a field is one fixed object, so its identity is a safe key.
# The type is kept in the value so its id cannot be reused while cached.
_ORDERED_SET_ELEMENT_PLANS: Dict[int, typing.Tuple[Any, Any]] = {}


def _ordered_set_element_plan(type_arg: Any) -> Optional[Callable[[Any], Any]]:
    if type_arg is None or type_arg is Any:
        return None
    cached = _ORDERED_SET_ELEMENT_PLANS.get(id(type_arg))
    if cached is not None and cached[0] is type_arg:
        return cached[1]
    plan: Callable[[Any], Any]
    if isclass(type_arg) and issubclass(type_arg, CBORSerializable):
        plan = type_arg.from_primitive
    else:
        plan = _decode_plan(type_arg)
    _ORDERED_SET_ELEMENT_PLANS[id(type_arg)] = (type_arg, plan)
    return plan


class OrderedSet(Generic[T], CBORSerializable):
    def __init__(
        self,
        iterable: Optional[Union[List[T], IndefiniteList]] = None,
        use_tag: bool = True,
    ):
        super().__init__()
        self._dict: Dict[Any, int] = {}
        self._list: List[T] = []
        self._use_tag = use_tag
        self._is_indefinite_list = False
        if iterable:
            self._is_indefinite_list = isinstance(iterable, IndefiniteList)
            self.extend(iterable)

    # Sentinel used to namespace CBOR-bytes de-dup keys (for unhashable elements) so
    # they can never collide with a hashable element used directly as a dict key.
    _CBOR_KEY = object()

    def _dedup_key(self, item):
        """De-duplication key for an element. Hashable elements (the common case:
        TransactionInput, key hashes, etc.) are used directly as the dict key — fast,
        and consistent with their value equality. Unhashable elements (e.g. list-valued
        plutus data) fall back to their CBOR bytes, the original behavior, namespaced by
        a sentinel so they cannot collide with a hashable key."""
        try:
            hash(item)
        except RecursionError:
            raise
        except (TypeError, RuntimeError):
            # TypeError: ordinary unhashable value. RuntimeError: cbor2 6.x raises this
            # for a CBORTag whose value is not hashable.
            # Encode the primitive form directly: the bytes are the same as
            # ``dumps(item)``, without running ``validate`` on every element of a set.
            if isinstance(item, CBORSerializable):
                # A type may give these bytes without cbor2's encoder, which
                # recurses once per nesting level (native scripts, any depth).
                encode = getattr(type(item), "_dedup_cbor", None)
                if encode is not None:
                    return (self._CBOR_KEY, encode(item))
                item = item.to_primitive()
            return (self._CBOR_KEY, dumps(item, default=default_encoder))
        return item

    def append(self, item: T) -> None:
        # Compute the de-dup key once. Membership check + insertion previously each
        # re-encoded the element via dumps(), which dominated decode of set-heavy
        # transactions; hashable elements now avoid CBOR encoding entirely.
        key = self._dedup_key(item)
        if key in self._dict:
            return
        self._list.append(item)
        self._dict[key] = len(self._list) - 1

    # Namespaces the key of an element that equals an earlier one by value but has
    # other original bytes (see ``_append_by_original_bytes``).
    _BYTES_KEY = object()

    def _append_by_original_bytes(self, item: T, raw: bytes) -> None:
        """Append a decoded element that keeps its original bytes ``raw``, as a set
        Haskell keys by a hash of those bytes (``TxDats``, the witness set's native
        scripts): an element equal by value to an earlier one but encoded otherwise
        (a definite and an indefinite array, say) is another element."""
        key = self._dedup_key(item)
        index = self._dict.get(key)
        if index is not None:
            if original_cbor(self._list[index]) == raw:
                return
            key = (self._BYTES_KEY, raw)
            if key in self._dict:
                return
        self._list.append(item)
        self._dict[key] = len(self._list) - 1

    def extend(self, items: Iterable[T]) -> None:
        self._is_indefinite_list = isinstance(items, IndefiniteList)
        for item in items:
            self.append(item)

    def remove(self, item: T) -> None:
        key = self._dedup_key(item)
        if key not in self._dict:
            return
        index = self._dict.pop(key)
        self._list.pop(index)
        # Update the indices in the dictionary
        for key, idx in self._dict.items():
            if idx > index:
                self._dict[key] = idx - 1

    def __contains__(self, item: object) -> bool:
        return self._dedup_key(item) in self._dict

    def __iter__(self):
        return iter(self._list)

    def __getitem__(self, index: int) -> T:
        return self._list[index]

    def __len__(self) -> int:
        return len(self._list)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, OrderedSet):
            if isinstance(other, list):
                return list(self) == other
            return False
        return list(self) == list(other)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({list(self)})"

    def to_shallow_primitive(
        self,
    ) -> Union[CBORTag, List[T], IndefiniteList, FrozenList, IndefiniteFrozenList]:
        fields: Union[IndefiniteFrozenList, FrozenList]
        if self._is_indefinite_list:
            fields = IndefiniteFrozenList(list(self))
        else:
            fields = FrozenList(self)
        fields.freeze()
        if self._use_tag:
            return CBORTag(
                258,
                fields,
            )
        return fields

    @classmethod
    def from_primitive(
        cls: Type[OrderedSet[T]], value: Primitive, type_args: Optional[tuple] = None
    ) -> OrderedSet[T]:
        assert (
            type_args is None or len(type_args) == 1
        ), "OrderedSet should have exactly one type argument"
        # Retrieve the type arguments from the class
        type_arg = type_args[0] if type_args else None
        # Elements are decoded through the same plan as any other field of that type.
        # A Union element type (e.g. ``Certificate``) used to be left as raw
        # primitives, so certificates in a tagged set were never decoded or checked.
        element_plan = _ordered_set_element_plan(type_arg)

        if isinstance(value, CBORTag) and value.tag == 258:
            inner = value.value
            if element_plan is not None:
                inner = [element_plan(v) for v in value.value]
            return cls(inner, use_tag=True)

        use_tag = isinstance(value, set)

        if isinstance(value, (list, tuple, set)):
            if element_plan is not None:
                value = [element_plan(v) for v in value]

            # If the value is a set, we know it is coming from a CBORTag (#6.258)
            return cls(list(value), use_tag=use_tag)

        raise ValueError(f"Cannot deserialize {value} to {cls}")

    def __deepcopy__(self, memo):
        copied = self.__class__(deepcopy(list(self), memo), use_tag=self._use_tag)
        copied._is_indefinite_list = self._is_indefinite_list
        if self._cbor_memo is not None:
            copied._cbor_memo = self._cbor_memo
        return copied

    def __hash__(self):
        return hash(self.to_shallow_primitive())


class NonEmptyOrderedSet(OrderedSet[T]):
    def __init__(
        self,
        iterable: Optional[Union[List[T], IndefiniteList]] = None,
        use_tag: bool = True,
    ):
        super().__init__(iterable, use_tag)

    def validate(self):
        if not self:
            raise ValueError("NonEmptyOrderedSet cannot be empty")

    @classmethod
    def from_primitive(
        cls: Type[NonEmptyOrderedSet[T]],
        value: Primitive,
        type_args: Optional[tuple] = None,
    ) -> NonEmptyOrderedSet[T]:
        result = cast(NonEmptyOrderedSet[T], super().from_primitive(value, type_args))
        if not result:
            raise ValueError("NonEmptyOrderedSet cannot be empty")
        return result


# --- Collection rules of the Haskell decoders (audit fixes 7 and 13) ---------------

_SET_TAG = 258

SET = "set"
"""``decodeSet`` (cardano-ledger-binary ``Decoding/Decoder.hs:931-955``): from version
9 the 258 tag is allowed and duplicates are refused ("Final number of elements ...
does not match the total count that was decoded", ``decodeListLikeEnforceNoDuplicates``,
``Decoder.hs:1018-1034``); from 2 to 8 the tag is refused and duplicates are dropped."""

OSET = "oset"
"""``OSet`` (cardano-data ``Data/OSet/Strict.hs:109-116``, Conway certificates and
proposal procedures): the tag is allowed and duplicates are refused. Before Conway
(version < 9) these fields were plain lists (``decodeStrictSeq``)."""

WITNESSES = "witnesses"
"""Key, bootstrap and native script witnesses and datums of a witness set
(cardano-ledger-alonzo ``TxWits.hs:343-363,630-648,733-753``): from version 9 the tag
is allowed and the collection must not be empty, duplicates are allowed (the
no-duplicate decoders start at version 12, Dijkstra); before 9 a plain list."""

SCRIPTS = "scripts"
"""Plutus scripts of a witness set (``TxWits.hs:776-801``, ``scriptDecoderV9``): from
version 9 the tag is allowed, duplicates are refused and the collection must not be
empty; before 9 a plain list."""


def _set_elements(name: str, value: Any) -> typing.Tuple[Any, bool]:
    """The elements of a CBOR set or list, and whether it carried the 258 tag."""
    if isinstance(value, CBORTag):
        if value.tag != _SET_TAG:
            raise DeserializeException(f"{name}: unexpected CBOR tag {value.tag}")
        return value.value, True
    return value, False


def _duplicate_count(decoded: Any, n_elements: int) -> int:
    if isinstance(decoded, OrderedSet):
        distinct = len(decoded)
    else:
        distinct = len(OrderedSet(list(decoded), use_tag=False))
    return n_elements - distinct


def set_field_hook(
    name: str, field_type: Any, kind: str, non_empty: bool = False
) -> Callable[[Any], Any]:
    """A field ``object_hook`` that decodes a set-like field as before and applies the
    Haskell rules of ``kind`` (``SET``, ``OSET``, ``WITNESSES`` or ``SCRIPTS``) on the
    CBOR decode path. ``non_empty`` adds the Conway decoders' guard for a field that
    must not be empty when present (version 9 on)."""
    plan = _lazy_field_handler(field_type)

    def hook(value: Any) -> Any:
        if not decoding_cbor():
            return plan(value)
        elements, tagged = _set_elements(name, value)
        conway = decoding_protocol_version() >= 9
        if tagged and not conway:
            # Before version 9 these are decoded with ``decodeList``/``decodeSet``
            # without the tag: cborg reports "expected list len or indef".
            raise DeserializeException(
                f"{name}: the set tag 258 is not allowed before protocol version 9"
            )
        if not isinstance(elements, (list, tuple, IndefiniteList, FrozenList)):
            raise DeserializeException(
                f"{name}: expected an array, got {type(elements).__name__}"
            )
        n_elements = len(elements)
        if conway and n_elements == 0 and (non_empty or kind in (WITNESSES, SCRIPTS)):
            raise DeserializeException(f"{name} must be non-empty when supplied")
        decoded = plan(value)
        if kind == WITNESSES:
            return decoded
        duplicates = _duplicate_count(decoded, n_elements)
        if duplicates:
            if conway:
                raise DeserializeException(
                    f"{name}: Final number of elements: {n_elements - duplicates} "
                    f"does not match the total count that was decoded: {n_elements}"
                )
            if kind == SET and isinstance(decoded, list):
                # ``Set.fromList``: duplicates are dropped before version 9.
                decoded = type(decoded)(OrderedSet(list(decoded), use_tag=False))
        return decoded

    return hook


def non_empty_hook(
    name: str, handler: Callable[[Any], Any], always: bool = False
) -> Callable[[Any], Any]:
    """A field ``object_hook`` running ``handler`` and refusing an empty result on the
    CBOR decode path: from version 9 (a Conway body guard, ``fieldGuarded`` in
    ``ConwayTxBodyRaw``) or, with ``always``, at every version."""

    def hook(value: Any) -> Any:
        decoded = handler(value)
        if (
            decoding_cbor()
            and (always or decoding_protocol_version() >= 9)
            and not len(decoded)
        ):
            raise DeserializeException(f"{name} must be non-empty when supplied")
        return decoded

    return hook


def attach_element_memos(
    container: Any,
    data: bytes,
    item_spans: List[typing.Tuple[int, int]],
    decode_one: Callable[[bytes], Any],
    own_decode: bool = False,
    spans: Optional[CBORSpans] = None,
    by_original_bytes: bool = False,
) -> None:
    """Give each element of a decoded collection the original bytes of its item.

    ``item_spans`` are the items on the wire, in order, and ``decode_one(raw)`` decodes one
    item as the collection's decoder did. When an ``OrderedSet`` dropped duplicates,
    each element is matched to the first item it was decoded from. With
    ``own_decode``, ``decode_one`` is also what rebuilds an element from its bytes
    (otherwise the element's own ``from_cbor``). With ``by_original_bytes``, an
    ``OrderedSet`` is one Haskell keys by a hash of each element's bytes: it is
    rebuilt so that items equal by value but encoded otherwise stay apart.
    """
    elements = list(container)
    if (
        by_original_bytes
        and isinstance(container, OrderedSet)
        and len(elements) != len(item_spans)
    ):
        raws = [data[start:end] for start, end in item_spans]
        if len(set(raws)) > len(elements):
            container._list = []
            container._dict = {}
            for (start, end), raw in zip(item_spans, raws):
                element = decode_one(raw)
                if own_decode:
                    set_memo(element, data, start, end, decode_one)
                elif isinstance(element, CBORSerializable):
                    element._attach_cbor_memo(data, start, end, spans)
                container._append_by_original_bytes(element, raw)
            return
    if len(elements) == len(item_spans):
        pairs: Iterable[typing.Tuple[Any, typing.Tuple[int, int]]] = zip(
            elements, item_spans
        )
    elif isinstance(container, OrderedSet):
        matched = []
        taken = set()
        for span in item_spans:
            index = container._dict.get(
                container._dedup_key(decode_one(data[span[0] : span[1]]))
            )
            if index is not None and index not in taken:
                taken.add(index)
                matched.append((elements[index], span))
        pairs = iter(matched)
    else:
        return
    for element, (start, end) in pairs:
        if own_decode:
            set_memo(element, data, start, end, decode_one)
        elif isinstance(element, CBORSerializable):
            element._attach_cbor_memo(data, start, end, spans)


@dataclass(repr=False)
class CodedSerializable(ArrayCBORSerializable):
    """A base class for CBORSerializable types that have a specific code.

    This class provides a mechanism to validate the type of the object based on its first element.

    Examples:
        >>> from dataclasses import dataclass, field
        >>> @dataclass
        ... class TestCoded(CodedSerializable):
        ...     _CODE = 1
        ...     value: str
        >>>
        >>> # Create and serialize an instance
        >>> test = TestCoded("hello")
        >>> primitives = test.to_primitive()
        >>> primitives
        [1, 'hello']
        >>>
        >>> # Deserialize valid data
        >>> restored = TestCoded.from_primitive(primitives)
        >>> restored.value
        'hello'
        >>>
        >>> # Attempting to deserialize with wrong code raises exception
        >>> invalid_data = [2, "hello"]
        >>> TestCoded.from_primitive(invalid_data)  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
            ...
        DeserializeException: Invalid TestCoded type 2
    """

    _CODE: int = field(init=False)

    _HASKELL_SUM: ClassVar[Optional[str]] = None
    """The name of the sum type in Haskell, for the size errors of
    ``decodeRecordSum``; the class name when not set."""

    @classmethod
    def _haskell_sum_name(cls) -> str:
        return cls._HASKELL_SUM or cls.__name__

    @classmethod
    @limit_primitive_type(list, tuple, IndefiniteList)
    def from_primitive(
        cls: Type[CodedSerializable], values: Union[list, tuple, IndefiniteList]
    ) -> CodedSerializable:
        if not values or check_tag(cls.__name__, values[0]) != cls._CODE:
            raise DeserializeException(
                f"Invalid {cls.__name__} type {values[0] if values else None}"
            )
        if not decoding_cbor():
            # Cast using Type[CodedSerializable] instead of cls directly
            return cast(Type[CodedSerializable], super()).from_primitive(values[1:])
        # ``decodeRecordSum`` (cardano-ledger-binary ``Decoding/Decoder.hs:660-665``):
        # the array, definite or indefinite, then the tag, the tag's fields, and only
        # then the size check.
        name = cls._haskell_sum_name()
        low, high = _array_arity(cls)
        n_fields = len(values) - 1
        if n_fields < low:
            size_mismatch(SUM, name, values, 1 + low)
        obj = cast(Type[CodedSerializable], super()).from_primitive(
            list(values[1 : 1 + high])
        )
        if n_fields > high:
            size_mismatch(SUM, name, values, 1 + high)
        return obj
