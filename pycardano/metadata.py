from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, List, Optional, Type, Union

from cbor2 import CBORTag
from nacl.encoding import RawEncoder
from nacl.hash import blake2b

from pycardano._strict import RECD, decoding_cbor, decoding_protocol_version
from pycardano.cbor import FrozenDict
from pycardano.exception import DeserializeException, InvalidArgumentException
from pycardano.hash import AUXILIARY_DATA_HASH_SIZE, AuxiliaryDataHash
from pycardano.nativescript import NativeScript
from pycardano.plutus import PlutusV1Script, PlutusV2Script, PlutusV3Script
from pycardano.serialization import (
    ArrayCBORSerializable,
    CBORSerializable,
    CBORSpans,
    DictCBORSerializable,
    DuplicateKeyMap,
    IndefiniteList,
    MapCBORSerializable,
    Primitive,
    _cbor_head,
    limit_primitive_type,
    list_hook,
)

__all__ = [
    "Metadata",
    "ShelleyMarryMetadata",
    "AlonzoMetadata",
    "AuxiliaryData",
    "check_metadata",
]


# --- Validity of metadata on the wire -----------------------------------------------
#
# Haskell decodes a metadatum with ``decodeMetadatum`` (cardano-ledger-core
# ``Metadata.hs:154-218``), and the metadata as a ``Map Word64 Metadatum``
# (``decodeMap`` of ``decodeWord64`` labels). It accepts less than CBOR does, so these
# checks run over the original bytes of metadata decoded from CBOR:
#
# * integers only as major types 0 and 1 (``TypeUInt`` to ``TypeNInt64``): a bignum
#   is refused even when its value would fit ("Unsupported token type TypeInteger");
# * byte and text strings, definite or indefinite, of at most 64 bytes in all from
#   protocol version 3 on (``checkSizes = dv > natVersion @2``);
# * lists and maps of metadata, definite or indefinite, keys repeated or not;
# * nothing else: no tag, no simple value, no float;
# * labels are ``Word64``: an unsigned integer of major type 0.


_END = object()


def _metadata_error(offset: int, message: str) -> DeserializeException:
    return DeserializeException(f"Invalid metadata at byte {offset}: {message}")


def _check_metadatum(data: bytes, offset: int, check_sizes: bool) -> int:
    """Check the metadatum at ``data[offset:]``; returns where it ends.

    Iterative, so a metadatum nested to any depth is checked (Haskell's
    ``decodeMetadatum`` has no depth bound; a 16 KiB transaction can nest about 16,000
    lists): ``open`` holds, per enclosing list or map, the items still to read (``None``
    for an indefinite one, which ends at its break). The items are visited in the
    recursive order, so the first refused item is the one the recursive check named.
    """
    open_: list = []
    pos = offset
    while True:
        if open_ and open_[-1] is None and data[pos] == 0xFF:
            open_.pop()
            pos += 1
        elif open_ and open_[-1] == 0:
            open_.pop()
        else:
            major, argument, after = _cbor_head(data, pos)
            if open_ and open_[-1] is not None:
                open_[-1] -= 1
            if major in (0, 1):
                pos = after
            elif major in (2, 3):
                if argument is not None:
                    size, end = argument, after + argument
                else:
                    size, end = 0, after
                    while data[end] != 0xFF:
                        _, length, chunk = _cbor_head(data, end)
                        size += length  # type: ignore[operator]
                        end = chunk + length  # type: ignore[operator]
                    end += 1
                if check_sizes and size > 64:
                    kind = "bytes" if major == 2 else "text"
                    raise _metadata_error(
                        pos, f"{kind} .size (0..64): {kind} exceeds 64 bytes"
                    )
                pos = end
            elif major in (4, 5):
                per_entry = 1 if major == 4 else 2
                open_.append(None if argument is None else argument * per_entry)
                pos = after
            else:
                kind = "a tag" if major == 6 else "a simple value or float"
                raise _metadata_error(pos, f"Unsupported token type: {kind}")
        if not open_:
            return pos


def check_metadata(data: bytes, start: int, protocol_version: int) -> int:
    """Refuse the metadata map at ``data[start:]`` unless Haskell decodes it at
    ``protocol_version`` (``Word64`` labels, ``decodeMetadatum`` values). The bytes
    must be well-formed CBOR (decoded once already). Returns where the map ends.

    Raises:
        DeserializeException: When Haskell would refuse the metadata.
    """
    check_sizes = protocol_version > 2
    major, count, offset = _cbor_head(data, start)
    if major != 5:
        raise _metadata_error(start, "expected a map")
    n = 0
    while (count is None and data[offset] != 0xFF) or (count is not None and n < count):
        if data[offset] >> 5 != 0:
            raise _metadata_error(offset, "label: expected word")
        offset = _check_metadatum(data, _cbor_head(data, offset)[2], check_sizes)
        n += 1
    return offset + 1 if count is None else offset


def _check_auxiliary_data(data: bytes, start: int, protocol_version: int) -> None:
    """The metadata in auxiliary data of any era: a metadata map (Shelley),
    ``[metadata, scripts]`` (Allegra) or ``259({0: metadata, ...})`` (Alonzo)."""
    major = data[start] >> 5
    if major == 5:
        check_metadata(data, start, protocol_version)
        return
    spans = CBORSpans(data)
    if major == 4:
        check_metadata(data, spans.items(start)[0][0], protocol_version)
        return
    for key, value_start, _ in spans.entries(start):
        if key == 0:
            check_metadata(data, value_start, protocol_version)


class Metadata(DictCBORSerializable):
    KEY_TYPE = int  # transaction_metadatum_label, see https://github.com/cardano-foundation/CIPs/tree/master/CIP-0010
    VALUE_TYPE = Any

    MAX_ITEM_SIZE = 64
    INTERNAL_TYPES = (dict, list, int, bytes, str)

    def _validate(self):
        def _validate_type_and_size(root):
            # Depth first, in order, with the open lists and maps on a stack: metadata
            # nests to any depth (``decodeMetadatum`` has no depth bound).
            stack = [iter((root,))]
            while stack:
                data = next(stack[-1], _END)
                if data is _END:
                    stack.pop()
                    continue
                if not isinstance(data, self.INTERNAL_TYPES):
                    raise InvalidArgumentException(
                        f"A value in Metadata has to be one of {self.INTERNAL_TYPES}, "
                        f"got {type(data)} instead."
                    )
                if isinstance(data, bytes):
                    if len(data) > self.MAX_ITEM_SIZE:
                        raise InvalidArgumentException(
                            f"The size of {data} exceeds {self.MAX_ITEM_SIZE} bytes."
                            "Use pycardano.serialization.ByteString for long bytes."
                        )
                elif isinstance(data, str):
                    if len(data.encode("utf-8")) > self.MAX_ITEM_SIZE:
                        raise InvalidArgumentException(
                            f"The size of {data} exceeds {self.MAX_ITEM_SIZE} bytes."
                        )
                elif isinstance(data, list):
                    stack.append(iter(data))
                elif isinstance(data, dict):
                    stack.append(iter(data.values()))

        for k in self:
            if not isinstance(k, self.KEY_TYPE):
                raise InvalidArgumentException(
                    f"Keys in the first layer of Metadata has to be {self.KEY_TYPE}, "
                    f"got {type(k)} instead."
                )
            _validate_type_and_size(self[k])

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._validate()

    def _attach_cbor_memo(
        self, data: bytes, start: int, end: int, spans: Optional[CBORSpans] = None
    ) -> None:
        check_metadata(data, start, decoding_protocol_version())
        super()._attach_cbor_memo(data, start, end, spans)


@dataclass
class ShelleyMarryMetadata(ArrayCBORSerializable):
    # ``[metadata, [native scripts]]``: ``decode (RecD AllegraTxAuxDataRaw ..)``
    # (cardano-ledger-allegra ``TxAuxData.hs:185-210``), a definite array of exactly
    # two.
    _HASKELL_DECODER = (RECD, "")

    metadata: Metadata
    native_scripts: Optional[List[NativeScript]] = field(
        default=None, metadata={"object_hook": list_hook(NativeScript)}
    )

    def _attach_cbor_memo(
        self, data: bytes, start: int, end: int, spans: Optional[CBORSpans] = None
    ) -> None:
        _check_auxiliary_data(data, start, decoding_protocol_version())
        super()._attach_cbor_memo(data, start, end, spans)


@dataclass
class AlonzoMetadata(MapCBORSerializable):
    TAG: ClassVar[int] = 259

    metadata: Optional[Metadata] = field(
        default=None, metadata={"optional": True, "key": 0}
    )
    native_scripts: Optional[List[NativeScript]] = field(
        default=None,
        metadata={"optional": True, "key": 1, "object_hook": list_hook(NativeScript)},
    )
    plutus_v1_scripts: Optional[List[PlutusV1Script]] = field(
        default=None, metadata={"optional": True, "key": 2}
    )
    plutus_v2_scripts: Optional[List[PlutusV2Script]] = field(
        default=None, metadata={"optional": True, "key": 3}
    )
    plutus_v3_scripts: Optional[List[PlutusV3Script]] = field(
        default=None, metadata={"optional": True, "key": 4}
    )

    def to_primitive(self) -> Primitive:
        return CBORTag(AlonzoMetadata.TAG, super(AlonzoMetadata, self).to_primitive())

    def _attach_cbor_memo(
        self, data: bytes, start: int, end: int, spans: Optional[CBORSpans] = None
    ) -> None:
        _check_auxiliary_data(data, start, decoding_protocol_version())
        super()._attach_cbor_memo(data, start, end, spans)

    @classmethod
    @limit_primitive_type(CBORTag)
    def from_primitive(cls: Type[AlonzoMetadata], value: CBORTag) -> AlonzoMetadata:
        if not hasattr(value, "tag"):
            raise DeserializeException(
                f"{value} does not match the data schema of AlonzoMetadata."
            )
        elif value.tag != cls.TAG:
            raise DeserializeException(
                f"Expect CBOR tag: {cls.TAG}, got {value.tag} instead."
            )
        return super(AlonzoMetadata, cls).from_primitive(value.value)


@dataclass
class AuxiliaryData(CBORSerializable):
    """Auxiliary data of a transaction.

    Decoded auxiliary data keeps its original bytes (``AlonzoTxAuxData`` is
    ``MemoBytes``, cardano-ledger-alonzo ``TxAuxData.hs:329``), and its hash is taken
    over them (``hashTxAuxData``, cardano-ledger-core ``Core.hs:506-507``).
    """

    _MEMOIZE: ClassVar[bool] = True

    data: Union[Metadata, ShelleyMarryMetadata, AlonzoMetadata]

    def to_primitive(self) -> Primitive:
        return self.data.to_primitive()

    def _attach_cbor_memo(
        self, data: bytes, start: int, end: int, spans: Optional[CBORSpans] = None
    ) -> None:
        _check_auxiliary_data(data, start, decoding_protocol_version())
        super()._attach_cbor_memo(data, start, end, spans)

    @classmethod
    def from_primitive(
        cls: Type[AuxiliaryData], value: Primitive, type_args: Optional[tuple] = None
    ) -> AuxiliaryData:
        if decoding_cbor() and isinstance(value, (list, tuple, IndefiniteList)):
            # An array is the Shelley-MA form and nothing else (``peekTokenType``,
            # cardano-ledger-allegra ``TxAuxData.hs:185-210``), so its error is the
            # error.
            return AuxiliaryData(ShelleyMarryMetadata.from_primitive(value))
        candidates: List[Type[CBORSerializable]] = [
            AlonzoMetadata,
            ShelleyMarryMetadata,
            Metadata,
        ]
        if isinstance(value, (dict, FrozenDict, DuplicateKeyMap)):
            # Only the Shelley form is a map. The other two would refuse it with a
            # text holding the value's repr, which recurses once per nesting level
            # of the metadata (any depth, ``decodeMetadatum`` has no bound).
            candidates = [Metadata]
        for t in candidates:
            # The schema of metadata in different eras are mutually exclusive, so we can try deserializing
            # them one by one without worrying about mismatch.
            try:
                return AuxiliaryData(t.from_primitive(value))  # type: ignore
            except DeserializeException:
                pass
        raise DeserializeException(f"Couldn't parse auxiliary data: {value}")

    def hash(self) -> AuxiliaryDataHash:
        return AuxiliaryDataHash(
            blake2b(self.to_cbor(), AUXILIARY_DATA_HASH_SIZE, encoder=RawEncoder)  # type: ignore
        )
