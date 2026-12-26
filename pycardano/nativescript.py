"""Cardano native script"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Iterator, List, Optional, Type, Union, cast

from frozenlist import FrozenList
from nacl.encoding import RawEncoder
from nacl.hash import blake2b

from pycardano._cborg import cborg_int64, cborg_word, expect_list
from pycardano._strict import (
    SUM,
    decoding_cbor,
    decoding_protocol_version,
    era_name,
    invalid_key,
    size_mismatch,
)
from pycardano.exception import DeserializeException
from pycardano.hash import SCRIPT_HASH_SIZE, ScriptHash, VerificationKeyHash
from pycardano.serialization import (
    _ENCODING,
    _SCALAR_TYPES,
    ArrayCBORSerializable,
    CBORSerializable,
    IndefiniteFrozenList,
    IndefiniteList,
    MemoList,
    Primitive,
    RawCBOR,
    _array_arity,
    _array_field_plan,
    _cached_fields,
    _memo_bytes,
    _ShapeMismatch,
    limit_primitive_type,
    list_hook,
)
from pycardano.types import JsonDict

__all__ = [
    "NativeScript",
    "ScriptPubkey",
    "ScriptAll",
    "ScriptAny",
    "ScriptNofK",
    "InvalidBefore",
    "InvalidHereAfter",
]


@dataclass
class NativeScript(ArrayCBORSerializable):
    """A native script (``Timelock``, cardano-ledger-allegra ``Scripts.hs``).

    A decoded native script keeps its original bytes (``Timelock`` is ``MemoBytes``,
    ``Scripts.hs:267``), and its hash is taken over them (``hashScript``,
    cardano-ledger-core ``Core.hs:615``).
    """

    json_tag: ClassVar[str]
    json_field: ClassVar[str]

    _MEMOIZE: ClassVar[bool] = True

    @classmethod
    @limit_primitive_type(list, tuple, IndefiniteList)
    def from_primitive(
        cls: Type[NativeScript], value: Union[list, tuple, IndefiniteList]
    ) -> Union[
        ScriptPubkey, ScriptAll, ScriptAny, ScriptNofK, InvalidBefore, InvalidHereAfter
    ]:
        """Decode a native script, nested to any depth (see :func:`_decode`)."""
        return cast(
            Union[
                ScriptPubkey,
                ScriptAll,
                ScriptAny,
                ScriptNofK,
                InvalidBefore,
                InvalidHereAfter,
            ],
            _decode(value),
        )

    def _to_primitive(self):
        """The primitive of the script, built without recursion (see :func:`_encode`).

        Intentionally un-annotated, as the base implementation is."""
        return _encode(self)

    def _dedup_cbor(self) -> bytes:
        """``dumps(self.to_primitive())``, written without recursion: the key an
        ``OrderedSet`` (the witness set's scripts) de-duplicates the script by."""
        return _primitive_cbor(self.to_primitive())

    def hash(self) -> ScriptHash:
        cbor_bytes = cast(bytes, self.to_cbor())
        return ScriptHash(
            blake2b(bytes(1) + cbor_bytes, SCRIPT_HASH_SIZE, encoder=RawEncoder)
        )

    @classmethod
    def from_dict(
        cls: Type[NativeScript], script_json: JsonDict
    ) -> Union[
        ScriptPubkey, ScriptAll, ScriptAny, ScriptNofK, InvalidBefore, InvalidHereAfter
    ]:
        """Parse a standard native script dictionary (potentially parsed from a JSON file)."""
        script_primitive = cls._script_json_to_primitive(script_json)
        return cls.from_primitive(script_primitive)

    @classmethod
    def _script_json_to_primitive(
        cls: Type[NativeScript], script_json: JsonDict
    ) -> List[Primitive]:
        """Serialize a standard JSON native script into a primitive array"""
        script_type: str = script_json["type"]
        native_script: List[Primitive] = [JSON_TAG_TO_INT[script_type]]

        for key, value in script_json.items():
            if key == "type":
                continue
            elif key == "scripts":
                native_script.append(cls._script_jsons_to_primitive(value))
            else:
                native_script.append(value)
        return native_script

    @classmethod
    def _script_jsons_to_primitive(
        cls: Type[NativeScript], script_jsons: List[JsonDict]
    ) -> List[List[Primitive]]:
        """Parse a list of JSON scripts into a list of primitive arrays"""
        native_script = [cls._script_json_to_primitive(i) for i in script_jsons]
        return native_script

    def to_dict(self) -> JsonDict:
        """Export to standard native script dictionary (potentially to dump to a JSON file)."""
        script: JsonDict = {}
        for name, value in self.__dict__.items():
            if name == "_cbor_memo":
                continue
            script["type"] = self.json_tag

            if isinstance(value, list):
                script["scripts"] = [i.to_dict() for i in value]
            elif isinstance(value, int):
                script[self.json_field] = value
            else:
                script[self.json_field] = str(value)

        return script


@dataclass
class ScriptPubkey(NativeScript):
    json_tag: ClassVar[str] = "sig"
    json_field: ClassVar[str] = "keyHash"
    _TYPE: int = field(default=0, init=False)

    key_hash: VerificationKeyHash


@dataclass
class ScriptAll(NativeScript):
    json_tag: ClassVar[str] = "all"
    json_field: ClassVar[str] = "scripts"
    _TYPE: int = field(default=1, init=False)

    native_scripts: List[
        Union[
            ScriptPubkey,
            ScriptAll,
            ScriptAny,
            ScriptNofK,
            InvalidBefore,
            InvalidHereAfter,
        ]
    ] = field(metadata={"object_hook": list_hook(NativeScript)})


@dataclass
class ScriptAny(NativeScript):
    json_tag: ClassVar[str] = "any"
    json_field: ClassVar[str] = "scripts"
    _TYPE: int = field(default=2, init=False)

    native_scripts: List[
        Union[
            ScriptPubkey,
            ScriptAll,
            ScriptAny,
            ScriptNofK,
            InvalidBefore,
            InvalidHereAfter,
        ]
    ] = field(metadata={"object_hook": list_hook(NativeScript)})


@dataclass
class ScriptNofK(NativeScript):
    json_tag: ClassVar[str] = "atLeast"
    json_field: ClassVar[str] = "required"
    _TYPE: int = field(default=3, init=False)

    n: int

    native_scripts: List[
        Union[
            ScriptPubkey,
            ScriptAll,
            ScriptAny,
            ScriptNofK,
            InvalidBefore,
            InvalidHereAfter,
        ]
    ] = field(metadata={"object_hook": list_hook(NativeScript)})


@dataclass
class InvalidBefore(NativeScript):
    json_tag: ClassVar[str] = "after"
    json_field: ClassVar[str] = "slot"
    _TYPE: int = field(default=4, init=False)

    before: int


@dataclass
class InvalidHereAfter(NativeScript):
    json_tag: ClassVar[str] = "before"
    json_field: ClassVar[str] = "slot"
    _TYPE: int = field(default=5, init=False)

    after: int


_SCRIPT_TYPES = {
    c._TYPE: c  # type: ignore[attr-defined]
    for c in (
        ScriptPubkey,
        ScriptAll,
        ScriptAny,
        ScriptNofK,
        InvalidBefore,
        InvalidHereAfter,
    )
}

JSON_TAG_TO_INT = {
    ScriptPubkey.json_tag: ScriptPubkey._TYPE,
    ScriptAll.json_tag: ScriptAll._TYPE,
    ScriptAny.json_tag: ScriptAny._TYPE,
    ScriptNofK.json_tag: ScriptNofK._TYPE,
    InvalidBefore.json_tag: InvalidBefore._TYPE,
    InvalidHereAfter.json_tag: InvalidHereAfter._TYPE,
}


# --- Decoding -------------------------------------------------------------------------
#
# Haskell decodes a native script with ``DecCBOR (Annotator (TimelockRaw era))``
# (cardano-ledger-allegra ``Scripts.hs:246-259``) and, below version 3, Shelley's
# ``DecCBOR (Annotator (MultiSigRaw era))`` (cardano-ledger-shelley
# ``Scripts.hs:271-285``). The scripts inside ``RequireAllOf``, ``RequireAnyOf`` and
# ``RequireMOf`` are ``decodeStrictSeq`` of the same decoder (``decodeNoBytesTimelock``,
# ``Scripts.hs:289-291``), with no nesting bound: the 11.2.4 node accepts a script
# nested 15000 deep. The walk below therefore keeps the scripts being decoded on an
# explicit stack instead of the Python call stack, and visits the fields in Haskell's
# order (depth first, left to right), so the first failure is the one Haskell meets.


class _Frame:
    """One script being decoded: its class, its field values, the fields restored so
    far and, while its sub-scripts are being decoded, those and the ones done."""

    __slots__ = ("value", "cls", "size", "values", "plan", "restored", "subs", "done")

    def __init__(self, value: Any, cls: type, size: int, values: Any):
        self.value = value
        self.cls = cls
        self.size = size
        self.values = values
        self.plan = _array_field_plan(cls)
        self.restored: List[Any] = []
        self.subs: Any = None
        self.done: List[NativeScript] = []


_SCRIPTS_FIELD = "native_scripts"


def _open(value: Any, cbor: bool) -> _Frame:
    """Read the tag and check the size of one script, before its fields."""
    if not isinstance(value, (list, tuple, IndefiniteList)):
        # ``limit_primitive_type`` of ``from_primitive``, for a sub-script.
        raise _ShapeMismatch(
            "['list', 'tuple', 'IndefiniteList'] typed value is required for "
            f"deserialization. Got {type(value)}: {value}"
        )
    script_type = value[0] if value else None
    script_cls = _SCRIPT_TYPES.get(script_type) if type(script_type) is int else None
    if script_cls is None:
        if cbor and type(script_type) is int:
            if decoding_protocol_version() < 3:
                raise invalid_key("(Annotator (MultiSigRaw ShelleyEra))", script_type)
            raise invalid_key(f"(Annotator (TimelockRaw * {era_name()}))", script_type)
        raise DeserializeException(f"Unknown script type indicator: {script_type}")
    if not cbor:
        # Python callers keep ``ArrayCBORSerializable.from_primitive``'s lenient
        # reading of the fields after the tag.
        return _Frame(value, script_cls, 0, value[1:])
    # ``Summands "TimelockRaw"`` and, for Shelley, ``decodeRecordSum "MultiSig"``
    # (``decodeRecordSum``, cardano-ledger-binary ``Decoder.hs:660-665``): a definite
    # or an indefinite array; the tag, its fields, then the size. Shelley's
    # ``MultiSig`` has no time locks: tags 4 and 5 are unknown keys there.
    if decoding_protocol_version() < 3:
        if cast(int, script_type) > ScriptNofK._TYPE:
            raise invalid_key("(Annotator (MultiSigRaw ShelleyEra))", script_type)
        name = "MultiSig"
    else:
        name = "TimelockRaw"
    size = 1 + _array_arity(script_cls)[1]
    if len(value) < size:
        size_mismatch(SUM, name, value, size)
    return _Frame(value, script_cls, size, list(value[1:size]))


def _field(frame: _Frame, name: str, value: Any, handler: Any, cbor: bool) -> Any:
    """A field other than the sub-scripts. On the CBOR path a count is ``Int``
    (``decodeInt``: "expected int") and a slot is ``SlotNo`` (``decodeWord64``:
    "expected word"); a bignum, a bool or a value outside the type is refused."""
    if cbor:
        if frame.cls is ScriptNofK and name == "n":
            return cborg_int64(value)
        if frame.cls is InvalidBefore or frame.cls is InvalidHereAfter:
            return cborg_word(value)
    return handler(value)


def _close(frame: _Frame, cbor: bool) -> NativeScript:
    """Build the script from its restored fields, then check its size (Haskell checks
    the size of a sum after its fields)."""
    values = frame.values
    obj = frame.cls(*frame.restored)
    if cbor:
        name = "MultiSig" if decoding_protocol_version() < 3 else "TimelockRaw"
        size_mismatch(SUM, name, frame.value, frame.size)
    else:
        n_fields = len(frame.plan)
        for i in range(n_fields, len(values)):
            setattr(obj, f"unknown_field{i - n_fields}", values[i])
    return obj


def _decode(value: Any) -> NativeScript:
    """``value``, a decoded CBOR array, as a native script, iteratively."""
    cbor = decoding_cbor()
    stack = [_open(value, cbor)]
    while True:
        frame = stack[-1]
        subs = frame.subs
        if subs is not None:
            # Decoding the sub-scripts of ``frame``, one at a time.
            if len(frame.done) < len(subs):
                stack.append(_open(subs[len(frame.done)], cbor))
                continue
            frame.restored.append(frame.done)
            frame.subs = None
        values = frame.values
        restored = frame.restored
        n = min(len(frame.plan), len(values))
        while len(restored) < n:
            name, handler = frame.plan[len(restored)]
            if name == _SCRIPTS_FIELD:
                # ``decodeStrictSeq`` (``Decoder.hs:1146-1148``): a definite or an
                # indefinite array (``decodeListLenOrIndef``).
                subs = values[len(restored)]
                frame.subs = expect_list(subs) if cbor else list(subs)
                break
            restored.append(_field(frame, name, values[len(restored)], handler, cbor))
        if frame.subs is not None:
            continue
        script = _close(frame, cbor)
        stack.pop()
        if not stack:
            return script
        stack[-1].done.append(script)


# --- Encoding to a primitive ------------------------------------------------------
#
# ``CBORSerializable._to_primitive`` recurses once per nesting level. A decoded
# witness set needs the primitive of each of its native scripts (``OrderedSet``'s
# de-duplication key of an unhashable element), so a deep script would stop the
# decode. :func:`_encode` builds the same primitive with an explicit stack: each
# script is ``to_shallow_primitive`` with its fields converted as ``_dfs`` converts
# them, and its sub-scripts' primitives in a container of the same kind.


def _value(value: Any, encoding: bool) -> Any:
    """A field other than the sub-scripts (a tag, a count, a slot, a key hash)."""
    if type(value) in _SCALAR_TYPES or not isinstance(value, CBORSerializable):
        return value
    memo = value._cbor_memo
    if encoding and memo is not None:
        return RawCBOR(_memo_bytes(value, memo))
    return value.to_primitive()


def _container(subs: Any, prims: List[Any]) -> Any:
    """``_dfs`` of the list holding the sub-scripts, given their primitives."""
    if isinstance(subs, (IndefiniteFrozenList, FrozenList)):
        indefinite = isinstance(subs, IndefiniteFrozenList)
        frozen = IndefiniteFrozenList(prims) if indefinite else FrozenList(prims)
        frozen.freeze()
        return frozen
    if isinstance(subs, tuple):
        return tuple(prims)
    return IndefiniteList(prims) if isinstance(subs, IndefiniteList) else prims


class _EncodeFrame:
    __slots__ = ("script", "subs", "prims")

    def __init__(self, script: NativeScript, subs: Any):
        self.script = script
        self.subs = subs
        self.prims: List[Any] = []


def _subs_of(script: NativeScript) -> Optional[Any]:
    return getattr(script, _SCRIPTS_FIELD, None)


def _encode(script: NativeScript) -> Any:
    """The primitive ``CBORSerializable._to_primitive`` gives for ``script``."""
    encoding = _ENCODING.get()
    stack = [_EncodeFrame(script, _subs_of(script))]
    while True:
        frame = stack[-1]
        subs = frame.subs
        prims = frame.prims
        if subs is not None and len(prims) < len(subs):
            sub = subs[len(prims)]
            if not isinstance(sub, NativeScript):
                prims.append(_value(sub, encoding))
                continue
            memo = sub._cbor_memo
            if encoding and memo is not None:
                # Written as its own original bytes, as ``_dfs`` writes it.
                prims.append(RawCBOR(_memo_bytes(sub, memo)))
                continue
            stack.append(_EncodeFrame(sub, _subs_of(sub)))
            continue
        node = frame.script
        primitive = []
        for f in _cached_fields(type(node)):
            if f.name == "_cbor_memo":
                continue
            val = getattr(node, f.name)
            if f.name == _SCRIPTS_FIELD and subs is not None:
                if encoding and type(subs) in (MemoList, IndefiniteList):
                    memo = subs._cbor_memo
                    if memo is not None:
                        primitive.append(RawCBOR(_memo_bytes(subs, memo)))
                        continue
                primitive.append(_container(subs, prims))
            elif val is None and f.metadata.get("optional"):
                continue
            else:
                primitive.append(_value(val, encoding))
        stack.pop()
        if not stack:
            return primitive
        stack[-1].prims.append(primitive)


def _head(major: int, argument: int) -> bytes:
    if argument < 24:
        return bytes([major << 5 | argument])
    for info, size in ((24, 1), (25, 2), (26, 4), (27, 8)):
        if argument < 1 << (8 * size):
            return bytes([major << 5 | info]) + argument.to_bytes(size, "big")
    raise ValueError(argument)


def _primitive_cbor(primitive: Any) -> bytes:
    """The bytes ``dumps`` writes for a native script's primitive (integers, byte
    strings, arrays and original bytes), with the open arrays on a stack. Anything
    else is left to ``dumps``."""
    from pycardano.serialization import default_encoder, dumps

    out = bytearray()
    stack: List[Iterator[Any]] = [iter((primitive,))]
    closers: List[bytes] = [b""]
    while stack:
        item: Any = next(stack[-1], _END)
        if item is _END:
            stack.pop()
            out += closers.pop()
            continue
        t = type(item)
        if t is int and -(1 << 64) <= item < 1 << 64:
            out += _head(0, item) if item >= 0 else _head(1, -1 - item)
        elif t is bytes:
            out += _head(2, len(item)) + item
        elif t is list or t is tuple or t is FrozenList:
            out += _head(4, len(item))
            stack.append(iter(item))
            closers.append(b"")
        elif t is IndefiniteList:
            out += b"\x9f"
            stack.append(iter(item.data))
            closers.append(b"\xff")
        elif t is RawCBOR:
            out += item.cbor
        else:
            out += dumps(item, default=default_encoder)
    return bytes(out)


_END = object()
