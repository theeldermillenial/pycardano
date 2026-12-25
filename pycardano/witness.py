"""Transaction witness."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Any, List, Optional, Type, Union

from pprintpp import pformat

from pycardano._strict import (
    EXPECTED_STRING,
    RECORD,
    InvalidByteSizeException,
    check_arity,
    check_bytes,
    decode_context,
    decoding_cbor,
    decoding_protocol_version,
    size_mismatch,
)
from pycardano.cbor import FrozenDict
from pycardano.exception import DeserializeException
from pycardano.key import ExtendedVerificationKey, VerificationKey
from pycardano.nativescript import NativeScript
from pycardano.plutus import (
    PlutusV1Script,
    PlutusV2Script,
    PlutusV3Script,
    RawPlutusData,
    Redeemers,
    check_plutus_data,
    check_redeemers_data,
)
from pycardano.serialization import (
    SCRIPTS,
    WITNESSES,
    ArrayCBORSerializable,
    CBORSpans,
    DuplicateKeyMap,
    IndefiniteList,
    MapCBORSerializable,
    MemoList,
    NonEmptyOrderedSet,
    OrderedSet,
    _lazy_field_handler,
    attach_element_memos,
    limit_primitive_type,
    loads,
    set_field_hook,
    set_memo,
)

__all__ = ["VerificationKeyWitness", "BootstrapWitness", "TransactionWitnessSet"]

ED25519_VKEY_SIZE = 32
ED25519_SIGNATURE_SIZE = 64


@dataclass(repr=False)
class VerificationKeyWitness(ArrayCBORSerializable):
    vkey: Union[VerificationKey, ExtendedVerificationKey]
    signature: bytes

    @property
    def json_type(self) -> str:
        return "TxWitness ConwayEra"

    @property
    def json_description(self) -> str:
        return "Key Witness ShelleyEra"

    def __post_init__(self):
        # When vkey is in extended format, we need to convert it to non-extended, so it can match the
        # key hash of the input address we are trying to spend.
        if isinstance(self.vkey, ExtendedVerificationKey):
            self.vkey = self.vkey.to_non_extended()
        # Haskell decodes both with ``decodeFixedSized``: an Ed25519 key is exactly 32
        # bytes and a signature exactly 64 ("PinnedSizedBytes 64: wrong length",
        # cardano-ledger-core ``Keys/WitVKey.hs`` and ``Binary/Crypto.hs``). A witness
        # with a 63- or 65-byte signature must not decode or be built.
        if len(self.vkey.payload) != ED25519_VKEY_SIZE:
            raise InvalidByteSizeException(
                f"VerificationKeyWitness vkey: wrong length, expected "
                f"{ED25519_VKEY_SIZE} bytes but got {len(self.vkey.payload)}"
            )
        if not isinstance(self.signature, bytes):
            raise InvalidByteSizeException(
                f"VerificationKeyWitness signature: expected bytes, got "
                f"{type(self.signature).__name__}"
            )
        if len(self.signature) != ED25519_SIGNATURE_SIZE:
            raise InvalidByteSizeException(
                f"VerificationKeyWitness signature: wrong length, expected "
                f"{ED25519_SIGNATURE_SIZE} bytes but got {len(self.signature)}"
            )

    @classmethod
    @limit_primitive_type(list, tuple, IndefiniteList)
    def from_primitive(
        cls: Type[VerificationKeyWitness], values: Union[list, tuple, IndefiniteList]
    ) -> VerificationKeyWitness:
        # ``decodeRecordNamed "WitVKey" (const 2)`` (cardano-ledger-core
        # ``Keys/WitVKey.hs:106-110``): exactly [vkey, signature], a definite or an
        # indefinite array, its size checked after the fields.
        if not decoding_cbor():
            check_arity("WitVKey", values, 2)
        elif len(values) < 2:
            size_mismatch(RECORD, "WitVKey", values, 2)
        witness = cls(
            vkey=VerificationKey.from_primitive(
                check_bytes("WitVKey vkey", values[0], ED25519_VKEY_SIZE)
            ),
            signature=check_bytes(
                "WitVKey signature", values[1], ED25519_SIGNATURE_SIZE
            ),
        )
        if decoding_cbor():
            size_mismatch(RECORD, "WitVKey", values, 2)
        return witness

    def to_shallow_primitive(self) -> Union[list, tuple]:
        """Convert to a shallow primitive representation."""
        return [self.vkey.to_primitive(), self.signature]

    def __eq__(self, other):
        if not isinstance(other, VerificationKeyWitness):
            return False
        else:
            return (
                self.vkey.payload == other.vkey.payload
                and self.signature == other.signature
            )

    def __repr__(self):
        fields = {
            "vkey": self.vkey.payload.hex(),
            "signature": self.signature.hex(),
        }
        return pformat(fields, indent=2)


@dataclass(repr=False)
class BootstrapWitness(ArrayCBORSerializable):
    """A Byron (bootstrap) key witness: ``[vkey, signature, chain_code, attributes]``.

    Haskell's ``BootstrapWitness`` (cardano-ledger-core ``Keys/Bootstrap.hs:79-113``):
    ``decodeRecordNamed "BootstrapWitness" (const 4)``; the key is a 32-byte Ed25519
    key and the signature 64 bytes (``decodeFixedSized``); the chain code and the
    attributes are byte strings. The chain code is required to be 32 bytes only from
    protocol version 12, so below that any length decodes.
    """

    vkey: VerificationKey
    signature: bytes
    chain_code: bytes
    attributes: bytes

    def __post_init__(self):
        if len(self.vkey.payload) != ED25519_VKEY_SIZE:
            raise InvalidByteSizeException(
                f"BootstrapWitness vkey: wrong length, expected {ED25519_VKEY_SIZE} "
                f"bytes but got {len(self.vkey.payload)}"
            )
        for name, value in (
            ("signature", self.signature),
            ("chain_code", self.chain_code),
            ("attributes", self.attributes),
        ):
            if not isinstance(value, bytes):
                raise InvalidByteSizeException(
                    f"BootstrapWitness {name}: expected bytes, got "
                    f"{type(value).__name__}"
                )
        if len(self.signature) != ED25519_SIGNATURE_SIZE:
            raise InvalidByteSizeException(
                f"BootstrapWitness signature: wrong length, expected "
                f"{ED25519_SIGNATURE_SIZE} bytes but got {len(self.signature)}"
            )

    @classmethod
    @limit_primitive_type(list, tuple, IndefiniteList)
    def from_primitive(
        cls: Type[BootstrapWitness], values: Union[list, tuple, IndefiniteList]
    ) -> BootstrapWitness:
        # ``decodeRecordNamed "BootstrapWitness" (const 4)``: a definite or an
        # indefinite array, its size checked after the fields.
        if not decoding_cbor():
            check_arity("BootstrapWitness", values, 4)
        elif len(values) < 4:
            size_mismatch(RECORD, "BootstrapWitness", values, 4)
        # Fields in Haskell's order, so the first bad one names the failure.
        vkey = VerificationKey.from_primitive(
            check_bytes("BootstrapWitness vkey", values[0], ED25519_VKEY_SIZE)
        )
        signature = check_bytes(
            "BootstrapWitness signature", values[1], ED25519_SIGNATURE_SIZE
        )
        # ``ChainCode`` and the attributes are ``ByteArray``s (cardano-ledger-core
        # ``Keys/Bootstrap.hs:74-91``): cborg's ``decodeByteArray``.
        chain_code = check_bytes(
            "BootstrapWitness chain code", values[2], text=EXPECTED_STRING
        )
        if decoding_cbor() and decoding_protocol_version() >= 12:
            check_bytes("BootstrapWitness chain code", chain_code, 32)
        witness = cls(
            vkey=vkey,
            signature=signature,
            chain_code=chain_code,
            attributes=check_bytes(
                "BootstrapWitness attributes", values[3], text=EXPECTED_STRING
            ),
        )
        if decoding_cbor():
            size_mismatch(RECORD, "BootstrapWitness", values, 4)
        return witness

    def to_shallow_primitive(self) -> list:
        return [
            self.vkey.to_primitive(),
            self.signature,
            self.chain_code,
            self.attributes,
        ]

    def __eq__(self, other):
        if not isinstance(other, BootstrapWitness):
            return False
        return (
            self.vkey.payload == other.vkey.payload
            and self.signature == other.signature
            and self.chain_code == other.chain_code
            and self.attributes == other.attributes
        )

    def __hash__(self):
        return hash(
            (self.vkey.payload, self.signature, self.chain_code, self.attributes)
        )

    def __repr__(self):
        fields = {
            "vkey": self.vkey.payload.hex(),
            "signature": self.signature.hex(),
            "chain_code": self.chain_code.hex(),
            "attributes": self.attributes.hex(),
        }
        return pformat(fields, indent=2)


_VKeyWitnesses = Optional[
    Union[List[VerificationKeyWitness], NonEmptyOrderedSet[VerificationKeyWitness]]
]
_NativeScripts = Optional[Union[List[NativeScript], NonEmptyOrderedSet[NativeScript]]]
_BootstrapWitnesses = Optional[
    Union[List[BootstrapWitness], NonEmptyOrderedSet[BootstrapWitness]]
]
_PlutusV1Scripts = Optional[
    Union[List[PlutusV1Script], NonEmptyOrderedSet[PlutusV1Script]]
]
_PlutusV2Scripts = Optional[
    Union[List[PlutusV2Script], NonEmptyOrderedSet[PlutusV2Script]]
]
_PlutusV3Scripts = Optional[
    Union[List[PlutusV3Script], NonEmptyOrderedSet[PlutusV3Script]]
]
_Datums = Optional[Union[List[Any], IndefiniteList, NonEmptyOrderedSet[Any]]]


def _datum_element(value: Any) -> RawPlutusData:
    if isinstance(value, RawPlutusData):
        return value
    if isinstance(value, tuple):
        value = list(value)
    return RawPlutusData.from_primitive(value)


def _decode_datums(value: Any) -> Any:
    """Witness datums. On the CBOR decode path every datum is a
    :class:`RawPlutusData`, which keeps its original bytes: Haskell hashes a datum
    over them (``hashData``, cardano-ledger-core ``Plutus/Data.hs:259-260``)."""
    datums = _DATUMS_HOOK(value)
    if not decoding_cbor() or datums is None:
        return datums
    if isinstance(datums, OrderedSet):
        converted = type(datums)(
            [_datum_element(d) for d in datums], use_tag=datums._use_tag
        )
        converted._is_indefinite_list = datums._is_indefinite_list
        return converted
    datums[:] = [_datum_element(d) for d in datums]
    return datums


def _decode_redeemers(value: Any) -> Any:
    """Redeemers (cardano-ledger-alonzo ``TxWits.hs:566-615``): from protocol version
    9 a non-empty map, or a non-empty list; before 9 a list."""
    if decoding_cbor():
        is_map = isinstance(value, (dict, FrozenDict, DuplicateKeyMap))
        if is_map and decoding_protocol_version() < 9:
            raise DeserializeException(
                "Redeemers: the map form is not allowed before protocol version 9"
            )
        if decoding_protocol_version() >= 9 and not len(value):
            raise DeserializeException(
                "Redeemers: expected a non-empty map or list of redeemers"
            )
    return _REDEEMERS_PLAN(value)


def _with_memo(container: Any, data: bytes, start: int, end: int, decode) -> Any:
    """``container`` with the original bytes ``data[start:end]``; a plain ``list``
    becomes a :class:`MemoList` to carry them."""
    if type(container) is list:
        container = MemoList(container)
    set_memo(container, data, start, end, decode)
    return container


def _redecode_datum(version: int, raw: bytes) -> RawPlutusData:
    with decode_context(version):
        return _datum_element(loads(raw))


def _memoized_datums(
    datums: Any,
    data: bytes,
    start: int,
    end: int,
    version: int,
    spans: Optional[CBORSpans] = None,
):
    attach_element_memos(
        datums,
        data,
        (spans or CBORSpans(data)).items(start),
        partial(_redecode_datum, version),
        own_decode=True,
        by_original_bytes=True,
    )
    return _with_memo(
        datums, data, start, end, partial(_redecode_witness_field, 4, version)
    )


def _memoized_redeemers(redeemers: Any, data: bytes, start: int, end: int, version):
    return _with_memo(
        redeemers, data, start, end, partial(_redecode_witness_field, 5, version)
    )


def _redecode_witness_field(key: int, version: int, raw: bytes) -> Any:
    """Decode a witness-set field from its original bytes, as ``from_cbor`` of the
    witness set decodes it (the reference for its memo)."""
    with decode_context(version):
        value = _WITNESS_FIELD_DECODERS[key](loads(raw))
        if key == 4:
            return _memoized_datums(value, raw, 0, len(raw), version)
        return _memoized_redeemers(value, raw, 0, len(raw), version)


@dataclass(repr=False)
class TransactionWitnessSet(MapCBORSerializable):
    """A transaction witness set (``AlonzoTxWitsRaw``, cardano-ledger-alonzo
    ``TxWits.hs:618-753``).

    A decoded witness set keeps its original bytes (``MemoBytes``, ``TxWits.hs:271``),
    and so do its redeemers (``TxWits.hs:183``), its datums, as a collection and each
    one (``TxDats``, ``TxWits.hs:369``; ``Data``, ``Plutus/Data.hs:111``), and its
    native scripts (``Timelock``, cardano-ledger-allegra ``Scripts.hs:267``). The
    script integrity hash takes the redeemers and the datums as their original bytes
    (``Alonzo/Tx.hs:445-448``).

    On the CBOR decode path the collections follow the decoders of the protocol
    version: from version 9 each may carry the set tag and must not be empty, and
    Plutus scripts must not repeat; before 9 they are plain lists.
    """

    _MEMOIZE = True

    vkey_witnesses: _VKeyWitnesses = field(
        default=None,
        metadata={
            "key": 0,
            "optional": True,
            "object_hook": set_field_hook(
                "TxWits: vkey witnesses", _VKeyWitnesses, WITNESSES
            ),
        },
    )

    native_scripts: _NativeScripts = field(
        default=None,
        metadata={
            "key": 1,
            "optional": True,
            "object_hook": set_field_hook(
                "TxWits: native scripts", _NativeScripts, WITNESSES
            ),
        },
    )

    bootstrap_witness: _BootstrapWitnesses = field(
        default=None,
        metadata={
            "optional": True,
            "key": 2,
            "object_hook": set_field_hook(
                "TxWits: bootstrap witnesses", _BootstrapWitnesses, WITNESSES
            ),
        },
    )

    plutus_v1_script: _PlutusV1Scripts = field(
        default=None,
        metadata={
            "key": 3,
            "optional": True,
            "object_hook": set_field_hook(
                "TxWits: Plutus V1 scripts", _PlutusV1Scripts, SCRIPTS
            ),
        },
    )

    plutus_data: _Datums = field(
        default=None,
        metadata={"optional": True, "key": 4, "object_hook": _decode_datums},
    )

    redeemer: Optional[Redeemers] = field(
        default=None,
        metadata={"optional": True, "key": 5, "object_hook": _decode_redeemers},
    )

    plutus_v2_script: _PlutusV2Scripts = field(
        default=None,
        metadata={
            "key": 6,
            "optional": True,
            "object_hook": set_field_hook(
                "TxWits: Plutus V2 scripts", _PlutusV2Scripts, SCRIPTS
            ),
        },
    )

    plutus_v3_script: _PlutusV3Scripts = field(
        default=None,
        metadata={
            "key": 7,
            "optional": True,
            "object_hook": set_field_hook(
                "TxWits: Plutus V3 scripts", _PlutusV3Scripts, SCRIPTS
            ),
        },
    )

    def _attach_cbor_memo(
        self, data: bytes, start: int, end: int, spans: Optional[CBORSpans] = None
    ) -> None:
        set_memo(self, data, start, end)
        version = decoding_protocol_version()
        spans = spans or CBORSpans(data)
        for key, value_start, value_end in spans.entries(start):
            if key == 1 and self.native_scripts is not None:
                attach_element_memos(
                    self.native_scripts,
                    data,
                    spans.items(value_start),
                    lambda raw: NativeScript.from_cbor(raw, protocol_version=version),
                    spans=spans,
                    by_original_bytes=True,
                )
            elif key == 4 and self.plutus_data is not None:
                # Every datum is ``Data`` (plutus-core ``decodeData``).
                for datum_start, datum_end in spans.items(value_start):
                    check_plutus_data(data, datum_start, datum_end)
                self.plutus_data = _memoized_datums(
                    self.plutus_data, data, value_start, value_end, version, spans
                )
            elif key == 5 and self.redeemer is not None:
                check_redeemers_data(data, value_start)
                self.redeemer = _memoized_redeemers(
                    self.redeemer, data, value_start, value_end, version
                )

    def convert_to_latest_spec(self):
        # Convert lists to NonEmptyOrderedSet for fields that should use NonEmptyOrderedSet
        if isinstance(self.vkey_witnesses, list):
            self.vkey_witnesses = NonEmptyOrderedSet(self.vkey_witnesses)
        if isinstance(self.native_scripts, list):
            self.native_scripts = NonEmptyOrderedSet(self.native_scripts)
        if isinstance(self.plutus_data, list) and not isinstance(
            self.plutus_data, NonEmptyOrderedSet
        ):
            self.plutus_data = NonEmptyOrderedSet(list(self.plutus_data))
        if isinstance(self.plutus_v1_script, list):
            self.plutus_v1_script = NonEmptyOrderedSet(self.plutus_v1_script)
        if isinstance(self.plutus_v2_script, list):
            self.plutus_v2_script = NonEmptyOrderedSet(self.plutus_v2_script)
        if isinstance(self.plutus_v3_script, list):
            self.plutus_v3_script = NonEmptyOrderedSet(self.plutus_v3_script)

    def is_empty(self) -> bool:
        """Check if the witness set is empty."""
        return (
            not self.vkey_witnesses
            and not self.native_scripts
            and not self.bootstrap_witness
            and not self.plutus_v1_script
            and not self.plutus_data
            and not self.redeemer
            and not self.plutus_v2_script
            and not self.plutus_v3_script
        )


_DATUMS_HOOK = set_field_hook("TxWits: datums", _Datums, WITNESSES)
_REDEEMERS_PLAN = _lazy_field_handler(Optional[Redeemers])  # type: ignore[arg-type]
_WITNESS_FIELD_DECODERS = {4: _decode_datums, 5: _decode_redeemers}
