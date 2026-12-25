"""Definitions of transaction-related data types."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Type, Union

from cbor2 import CBORTag
from nacl.encoding import RawEncoder
from nacl.hash import blake2b
from pprintpp import pformat

from pycardano._immutable import ImmutableValue, _set
from pycardano._strict import (
    EXPECTED_STRING,
    RECD,
    RECORD,
    SUM,
    check_arity,
    check_bytes,
    check_tag,
    decoding_cbor,
    decoding_protocol_version,
    era_name,
    int64,
    invalid_key,
    is_indefinite_array,
    reward_account,
    size_mismatch,
    word16,
    word64,
    word_hook,
)
from pycardano.address import Address
from pycardano.cbor import FrozenDict
from pycardano.certificate import Certificate, check_mir_deltas
from pycardano.exception import DeserializeException, InvalidDataException
from pycardano.governance import ProposalProcedure, VotingProcedures
from pycardano.hash import (
    TRANSACTION_HASH_SIZE,
    AuxiliaryDataHash,
    ConstrainedBytes,
    DatumHash,
    ScriptDataHash,
    ScriptHash,
    TransactionId,
    VerificationKeyHash,
    _hash_bytes,
    _hash_bytes_from_primitive,
    _typed_hash,
)
from pycardano.metadata import AuxiliaryData
from pycardano.nativescript import NativeScript
from pycardano.network import Network
from pycardano.plutus import Datum, PlutusScript, RawPlutusData, check_plutus_data
from pycardano.serialization import (
    OSET,
    SET,
    ArrayCBORSerializable,
    CBORSerializable,
    CBORSpans,
    DictBase,
    DictCBORSerializable,
    DuplicateKeyMap,
    IndefiniteList,
    MapCBORSerializable,
    NonEmptyOrderedSet,
    OrderedSet,
    Primitive,
    default_encoder,
    dumps,
    limit_primitive_type,
    list_hook,
    loads,
    non_empty_hook,
    set_field_hook,
    set_memo,
)
from pycardano.types import typechecked
from pycardano.update import Update, check_update_integers
from pycardano.witness import TransactionWitnessSet

__all__ = [
    "TransactionInput",
    "AssetName",
    "Asset",
    "MultiAsset",
    "Value",
    "TransactionOutput",
    "UTxO",
    "TransactionBody",
    "Transaction",
    "Withdrawals",
]

_MAX_INT64 = (1 << 63) - 1
_MIN_INT64 = -(1 << 63)


class TransactionInput(ImmutableValue, ArrayCBORSerializable):
    """A transaction input: ``TxIn !TxId !TxIx`` (cardano-ledger-core ``TxIn.hs``).

    Immutable and slotted. Equality, hashing and ordering follow Haskell's derived
    ``Eq``/``Ord``: by transaction id bytes, then by index. The transaction id is kept
    as exact ``bytes``; ``transaction_id`` returns a typed hash, a new but equal object
    on every read.
    """

    __slots__ = ("_txid", "index")

    _txid: bytes
    """The transaction id, as exact bytes."""

    transaction_id: TransactionId

    # TxIx is a Word16 (cardano-ledger-core BaseTypes.hs; "expected word16").
    index: int

    def __init__(self, transaction_id: TransactionId, index: int):
        _set(self, "_txid", _hash_bytes(TransactionId, transaction_id))
        _set(self, "index", index)

    @property  # type: ignore[no-redef]
    def transaction_id(self) -> TransactionId:
        return _typed_hash(TransactionId, self._txid)

    def __reduce__(self):
        return (self.__class__, (self.transaction_id, self.index))

    @classmethod
    @limit_primitive_type(list, tuple, IndefiniteList)
    def from_primitive(
        cls: Type[TransactionInput], values: Union[list, tuple, IndefiniteList]
    ) -> TransactionInput:
        # ``decodeRecordNamed "TxIn" (const 2)`` (cardano-ledger-core
        # ``TxIn.hs:130-135``): exactly a transaction id and an index, a definite or
        # an indefinite array, its size checked after the fields.
        if not decoding_cbor():
            check_arity("TransactionInput", values, 2)
        elif len(values) < 2:
            size_mismatch(RECORD, "TxIn", values, 2)
        obj = object.__new__(cls)
        _set(obj, "_txid", _hash_bytes_from_primitive(TransactionId, values[0]))
        _set(obj, "index", word16(values[1], "TxIx"))
        if decoding_cbor():
            size_mismatch(RECORD, "TxIn", values, 2)
        return obj

    def to_shallow_primitive(self):
        return [self._txid, self.index]

    def _key(self):
        return (self._txid, self.index)

    def __hash__(self):
        return hash((self._txid, self.index))

    def __eq__(self, other):
        if not isinstance(other, TransactionInput):
            return NotImplemented
        return self._txid == other._txid and self.index == other.index

    def __lt__(self, other):
        if not isinstance(other, TransactionInput):
            return NotImplemented
        return self._key() < other._key()

    def __le__(self, other):
        if not isinstance(other, TransactionInput):
            return NotImplemented
        return self._key() <= other._key()

    def __gt__(self, other):
        if not isinstance(other, TransactionInput):
            return NotImplemented
        return self._key() > other._key()

    def __ge__(self, other):
        if not isinstance(other, TransactionInput):
            return NotImplemented
        return self._key() >= other._key()

    def __repr__(self):
        return f"TransactionInput({self._txid.hex()}#{self.index})"


class AssetName(ConstrainedBytes):
    __slots__ = ()

    MAX_SIZE = 32
    # ``AssetName`` is a ``ShortByteString`` (cardano-ledger-mary ``Value.hs:108``):
    # cborg's ``decodeByteArray``.
    INDEFINITE_TEXT = EXPECTED_STRING

    def __repr__(self):
        return f"AssetName({bytes(self)})"


@typechecked
class Asset(DictCBORSerializable):
    KEY_TYPE = AssetName

    VALUE_TYPE = int

    def normalize(self) -> Asset:
        """Normalize the Asset by removing zero values."""
        for k, v in list(self.items()):
            if v == 0:
                self.pop(k)

        return self

    def union(self, other: Asset) -> Asset:
        return self + other

    def __add__(self, other: Asset) -> Asset:
        new_asset = deepcopy(self)
        for n in other:
            new_asset[n] = new_asset.get(n, 0) + other[n]
        return new_asset.normalize()

    def __iadd__(self, other: Asset) -> Asset:
        new_item = self + other
        self.data = new_item.data  # type: ignore[has-type]
        return self.normalize()

    def __sub__(self, other: Asset) -> Asset:
        new_asset = deepcopy(self)
        for n in other:
            new_asset[n] = new_asset.get(n, 0) - other[n]
        return new_asset.normalize()

    def __eq__(self, other):
        if not isinstance(other, Asset):
            return False
        else:
            if len(self) != len(other):
                return False
            for n in self:
                if n not in other or self[n] != other[n]:
                    return False
            return True

    def __le__(self, other: Asset) -> bool:
        for n in self:
            if n not in other or self[n] > other[n]:
                return False
        return True

    def __lt__(self, other: Asset):
        return self <= other and self != other

    def __ge__(self, other: Asset) -> bool:
        for n in other:
            if n not in self or self[n] < other[n]:
                return False
        return True

    def __gt__(self, other: Asset) -> bool:
        return self >= other and self != other

    @classmethod
    @limit_primitive_type(dict, DuplicateKeyMap)
    def from_primitive(cls: Type[DictBase], value: dict) -> DictBase:
        res = super().from_primitive(value)
        # ``decodeMultiAsset`` (cardano-ledger-mary ``Value.hs:331-352``): from
        # version 9 a zero quantity is refused ("MultiAsset cannot contain zeros");
        # before, zero quantities are pruned (``pruneZeroMultiAsset``).
        refuse = decoding_cbor() and decoding_protocol_version() >= 9
        for n, v in list(res.items()):
            if v == 0:
                if refuse:
                    raise DeserializeException("MultiAsset cannot contain zeros")
                res.pop(n)
        return res

    def to_shallow_primitive(self) -> dict:
        # normalize() only removes zero-valued entries and mutates in place, so the
        # deepcopy exists solely to avoid mutating self. Skip it when there is nothing
        # to strip (the common case) — output is identical.
        if any(v == 0 for v in self.data.values()):
            x = deepcopy(self).normalize()
            return super(self.__class__, x).to_shallow_primitive()
        return super(self.__class__, self).to_shallow_primitive()


@typechecked
class MultiAsset(DictCBORSerializable):
    KEY_TYPE = ScriptHash

    VALUE_TYPE = Asset

    def union(self, other: MultiAsset) -> MultiAsset:
        return self + other

    def normalize(self) -> MultiAsset:
        """Normalize the MultiAsset by removing zero values."""
        for k, v in list(self.items()):
            v.normalize()
            if len(v) == 0:
                self.pop(k)
        return self

    def __add__(self, other):
        new_multi_asset = deepcopy(self)
        for p in other:
            new_multi_asset[p] = new_multi_asset.get(p, Asset()) + other[p]
        return new_multi_asset.normalize()

    def __iadd__(self, other):
        new_item = self + other
        self.data = new_item.data
        return self.normalize()

    def __sub__(self, other: MultiAsset) -> MultiAsset:
        new_multi_asset = deepcopy(self)
        for p in other:
            new_multi_asset[p] = new_multi_asset.get(p, Asset()) - other[p]
        return new_multi_asset.normalize()

    def __eq__(self, other):
        if not isinstance(other, MultiAsset):
            return False
        else:
            if len(self) != len(other):
                return False
            for p in self:
                if p not in other or self[p] != other[p]:
                    return False
            return True

    def __ge__(self, other: MultiAsset) -> bool:
        for n in other:
            if n not in self:
                return False
            if not self[n] >= other[n]:
                return False
        return True

    def __gt__(self, other: MultiAsset) -> bool:
        return self >= other and self != other

    def __le__(self, other: MultiAsset):
        for p in self:
            if p not in other:
                return False
            if not self[p] <= other[p]:
                return False
        return True

    def __lt__(self, other: MultiAsset):
        return self <= other and self != other

    def filter(
        self, criteria=Callable[[ScriptHash, AssetName, int], bool]
    ) -> MultiAsset:
        """Filter items by criteria.

        Args:
            criteria: A function that takes in three input arguments (policy_id, asset_name, amount) and returns a
                bool. If returned value is True, then the asset will be kept, otherwise discarded.

        Returns:
            A new filtered MultiAsset object.
        """
        new_multi_asset = MultiAsset()

        for p in self:
            for n in self[p]:
                if criteria(p, n, self[p][n]):
                    if p not in new_multi_asset:
                        new_multi_asset[p] = Asset()
                    new_multi_asset[p][n] = self[p][n]

        return new_multi_asset

    def count(self, criteria=Callable[[ScriptHash, AssetName, int], bool]) -> int:
        """Count number of distinct assets that satisfy a certain criteria.

        Args:
            criteria: A function that takes in three input arguments (policy_id, asset_name, amount) and returns a
                bool.

        Returns:
            int: Total number of distinct assets that satisfy the criteria.
        """
        count = 0
        for p in self:
            for n in self[p]:
                if criteria(p, n, self[p][n]):
                    count += 1

        return count

    @classmethod
    @limit_primitive_type(dict, DuplicateKeyMap)
    def from_primitive(cls: Type[DictBase], value: dict) -> DictBase:
        res = super().from_primitive(value)
        # ``decodeMultiAsset`` (``Value.hs:331-352``): from version 9 an empty asset
        # map under a policy is refused ("Empty Assets are not allowed"); before, it
        # is pruned. The outer map may be empty until version 12.
        refuse = decoding_cbor() and decoding_protocol_version() >= 9
        for n, v in list(res.items()):
            if not v:
                if refuse:
                    raise DeserializeException("Empty Assets are not allowed")
                res.pop(n)
        return res

    def to_shallow_primitive(self) -> dict:
        # As with Asset: normalize() only strips empty sub-assets / zero values and
        # mutates in place, so skip the deepcopy unless something would actually be
        # removed. Output is identical.
        if any(
            (not v.data) or any(av == 0 for av in v.data.values())
            for v in self.data.values()
        ):
            x = deepcopy(self).normalize()
            return super(self.__class__, x).to_shallow_primitive()
        return super(self.__class__, self).to_shallow_primitive()


def _map_pairs(value: Any) -> Any:
    """The pairs of a decoded CBOR map, a repeated key's included."""
    if type(value) is DuplicateKeyMap:
        return value.pairs
    if isinstance(value, (dict, FrozenDict)):
        return value.items()
    return ()


def _check_quantities(
    value: Any, check: Callable[[Any, str], int], what: str
) -> MultiAsset:
    multi_asset = MultiAsset.from_primitive(value)
    if decoding_cbor():
        # Every quantity of the map as encoded: Haskell decodes each entry before
        # ``Map.fromList`` keeps the last of a repeated key (below version 9).
        for _, asset in _map_pairs(value):
            for _, quantity in _map_pairs(asset):
                check(quantity, what)
        # ``decodeMultiAsset`` checks the size of the (pruned) result last, after
        # every entry has decoded (cardano-ledger-mary ``Value.hs:331-341``).
        if not _is_multi_asset_small_enough(multi_asset):
            raise DeserializeException("MultiAsset is too big to compact")
    else:
        for asset in multi_asset.values():
            for quantity in asset.values():
                check(quantity, what)
    return multi_asset


def _is_multi_asset_small_enough(multi_asset: MultiAsset) -> bool:
    """Whether ``multi_asset`` fits the compact representation's ``Word16`` offsets.

    ``isMultiAssetSmallEnough`` (cardano-ledger-mary ``Value.hs:743-745``): with ``n``
    assets and ``p`` policy ids, ``44 * n + 28 * p <= 65535`` (each asset takes a
    ``Word64`` quantity, two ``Word16`` offsets and at most 32 name bytes; each
    policy id 28 bytes). ``decodeMultiAsset`` fails with "MultiAsset is too big to
    compact" otherwise, for output values and the mint field alike, at every
    protocol version.
    """
    n = sum(len(asset) for asset in multi_asset.values())
    return 44 * n + 28 * len(multi_asset) <= 65535


def _decode_output_multi_asset(value: Any) -> MultiAsset:
    # Output quantities are Word64 (Mary Value.hs, "expected word").
    return _check_quantities(value, word64, "Output asset quantity")


def _decode_mint(value: Any) -> MultiAsset:
    # Mint quantities are Int64 ("overflow when decoding mint field"), never bignums.
    return _check_quantities(value, int64, "Mint quantity")


@typechecked
@dataclass(repr=False)
class Value(ArrayCBORSerializable):
    # ``value = coin / [coin, multiasset]``: below protocol version 12 the array is
    # ``decode (RecD MaryValue ..)`` (cardano-ledger-mary ``Value.hs:299-324``,
    # ``decodeValuePair``), a definite array of exactly two.
    _HASKELL_DECODER = (RECD, "")

    coin: int = field(default=0, metadata={"object_hook": word_hook(word64, "Coin")})
    """Amount of ADA"""

    multi_asset: MultiAsset = field(
        default_factory=MultiAsset,
        metadata={"object_hook": lambda v: _decode_output_multi_asset(v)},
    )
    """Multi-assets associated with the UTxO"""

    def union(self, other: Union[Value, int]) -> Value:
        return self + other

    def __add__(self, other: Union[Value, int]):
        if isinstance(other, int):
            other = Value(other)
        return Value(self.coin + other.coin, self.multi_asset + other.multi_asset)

    def __iadd__(self, other: Union[Value, int]):
        new_item = self + other
        self.coin = new_item.coin
        self.multi_asset = new_item.multi_asset
        return self

    def __sub__(self, other: Union[Value, int]) -> Value:
        if isinstance(other, int):
            other = Value(other)
        return Value(self.coin - other.coin, self.multi_asset - other.multi_asset)

    def __eq__(self, other):
        if not isinstance(other, (Value, int)):
            return False
        else:
            if isinstance(other, int):
                other = Value(other)
            return self.coin == other.coin and self.multi_asset == other.multi_asset

    def __le__(self, other: Union[Value, int]):
        if isinstance(other, int):
            other = Value(other)
        return self.coin <= other.coin and self.multi_asset <= other.multi_asset

    def __lt__(self, other: Union[Value, int]):
        return self <= other and self != other

    def __ge__(self, other: Union[Value, int]):
        if isinstance(other, int):
            other = Value(other)
        return self.coin >= other.coin and self.multi_asset >= other.multi_asset

    def __gt__(self, other: Union[Value, int]):
        return self >= other and self != other

    def to_shallow_primitive(self):
        if self.multi_asset:
            return super().to_shallow_primitive()
        else:
            return self.coin


@dataclass(repr=False)
class _Script(ArrayCBORSerializable):
    _TYPE: int = field(init=False, default=0)

    script: Union[NativeScript, PlutusScript]

    def __post_init__(self):
        if isinstance(self.script, NativeScript):
            self._TYPE = 0
        elif isinstance(self.script, PlutusScript):
            self._TYPE = self.script.version

    @classmethod
    def from_primitive(
        cls: Type[_Script], values: List[Primitive], type_args: Optional[tuple] = None
    ) -> _Script:
        # script = [0, native_script] / [1..3, plutus_script bytes]
        check_arity("Script", values, 2)
        version = check_tag("Script", values[0])
        if version == 0:
            return cls(NativeScript.from_primitive(values[1]))
        if version not in (1, 2, 3):
            raise DeserializeException(f"Invalid script type {version}")
        # ``PlutusBinary`` is a ``ShortByteString`` (``Plutus/Language.hs:251``).
        script = check_bytes("Script", values[1], text=EXPECTED_STRING)
        if version == 3 and decoding_cbor() and decoding_protocol_version() < 9:
            # A reference script is decoded with the era's ``mkPlutusScript`` after its
            # bytes (``decodePlutusScript``, cardano-ledger-alonzo ``Scripts.hs:728-756``);
            # Babbage's refuses PlutusV3 (cardano-ledger-babbage ``Scripts.hs:65-69``).
            # Babbage decodes at 7, Conway at 9, so the version stands for the era.
            raise DeserializeException("PlutusV3 isn't supported in the Babbage era")
        return cls(PlutusScript.from_version(version, script))


@dataclass(repr=False)
class _DatumOption(ArrayCBORSerializable):
    _TYPE: int = field(init=False, default=0)

    datum: Union[DatumHash, Any]

    def __post_init__(self):
        if isinstance(self.datum, DatumHash):
            self._TYPE = 0
        else:
            self._TYPE = 1

    def to_shallow_primitive(self) -> Primitive:
        data: Union[CBORTag, DatumHash]
        if self._TYPE == 1:
            data = CBORTag(24, dumps(self.datum, default=default_encoder))
        else:
            data = self.datum
        return [self._TYPE, data]

    @classmethod
    def from_primitive(
        cls: Type[_DatumOption],
        values: List[Primitive],
        type_args: Optional[tuple] = None,
    ) -> _DatumOption:
        # datum_option = [0, hash32] / [1, #6.24(bytes .cbor plutus_data)]
        if not decoding_cbor():
            check_arity("DatumOption", values, 2)
            kind = check_tag("DatumOption", values[0])
        else:
            # ``Summands "Datum"`` (cardano-ledger-core ``Plutus/Data.hs:303-310``):
            # a definite or an indefinite array; the tag, the field, then the size.
            if not values:
                size_mismatch(SUM, "Datum", values, 1)
            kind = check_tag("DatumOption", values[0])
            if kind not in (0, 1):
                raise invalid_key(f"(Datum {era_name()})", kind)
            if len(values) < 2:
                size_mismatch(SUM, "Datum", values, 2)
            option = cls._from_cbor_fields(kind, values[1])
            size_mismatch(SUM, "Datum", values, 2)
            return option
        return cls._from_cbor_fields(kind, values[1])

    @classmethod
    def _from_cbor_fields(cls, kind: int, value: Primitive) -> _DatumOption:
        values = [kind, value]
        if kind == 0:
            return _DatumOption(DatumHash.from_primitive(values[1]))
        elif kind == 1:
            if not (isinstance(values[1], CBORTag) and values[1].tag == 24):
                raise DeserializeException("Inline datum must be tag 24 bytes")
            inline = check_bytes("Inline datum", values[1].value)
            v = loads(inline)
            if decoding_cbor():
                # ``makeBinaryData``: the bytes must decode as ``Data``
                # (cardano-ledger-core ``Plutus/Data.hs:227-233``).
                check_plutus_data(inline)
            if not isinstance(v, CBORTag):
                return _DatumOption(v)
            datum = RawPlutusData.from_primitive(v)
            if decoding_cbor():
                # Haskell keeps an inline datum as the bytes inside the tag 24
                # (``BinaryData``, cardano-ledger-core ``Plutus/Data.hs``). A datum
                # that is a constructor keeps them too; the output that holds an inline
                # datum of any shape keeps its own original bytes.
                set_memo(datum, inline, 0, len(inline))
            return _DatumOption(datum)
        raise DeserializeException(f"Invalid datum option type {kind}")


@dataclass(repr=False)
class _ScriptRef(CBORSerializable):
    script: _Script

    def to_primitive(self) -> Primitive:
        return CBORTag(24, dumps(self.script, default=default_encoder))

    @classmethod
    def from_primitive(
        cls: Type[_ScriptRef], value: List[Primitive], type_args: Optional[tuple] = None
    ) -> _ScriptRef:
        if not (isinstance(value, CBORTag) and value.tag == 24):
            raise DeserializeException("Script reference must be tag 24 bytes")
        inner = check_bytes("Script reference", value.value)
        script = _Script.from_primitive(loads(inner))
        if decoding_cbor() and isinstance(script.script, NativeScript):
            # A native script is hashed over its original bytes (``Timelock`` is
            # ``MemoBytes``, cardano-ledger-allegra ``Scripts.hs:267``).
            start, end = CBORSpans(inner).items(0)[1]
            script.script._attach_cbor_memo(inner, start, end)
        return cls(script)


def _decode_amount(value: Any) -> Union[int, Value]:
    """value = coin / [coin, multiasset<positive_coin>]; coin is a Word64."""
    if isinstance(value, (list, tuple, IndefiniteList)):
        return Value.from_primitive(value)
    return word64(value, "Coin")


@dataclass(repr=False)
class _TransactionOutputPostAlonzo(MapCBORSerializable):
    address: Address = field(metadata={"key": 0})

    amount: Union[int, Value] = field(
        metadata={"key": 1, "object_hook": lambda v: _decode_amount(v)}
    )

    datum: Optional[_DatumOption] = field(
        default=None, metadata={"key": 2, "optional": True}
    )

    script_ref: Optional[_ScriptRef] = field(
        default=None, metadata={"key": 3, "optional": True}
    )

    @property
    def script(
        self,
    ) -> Optional[Union[NativeScript, PlutusScript]]:
        if self.script_ref:
            return self.script_ref.script.script
        else:
            return None


@dataclass(repr=False)
class _TransactionOutputLegacy(ArrayCBORSerializable):
    address: Address

    amount: Union[int, Value] = field(
        metadata={"object_hook": lambda v: _decode_amount(v)}
    )

    datum_hash: Optional[DatumHash] = field(default=None, metadata={"optional": True})


def _txout_error(name: str, message: str) -> DeserializeException:
    """``DecoderErrorCustom name message``."""
    return DeserializeException(
        f"An error occured while decoding {name}.\nError: {message}"
    )


def _decode_legacy_output(
    values: Union[list, tuple, IndefiniteList],
) -> _TransactionOutputLegacy:
    """An output in the array form, on the CBOR decode path, as Haskell decodes it at
    the protocol version of the decode:

    * below version 5, ``ShelleyTxOut``: ``decodeRecordNamed "ShelleyTxOut" (const
      2)`` (cardano-ledger-shelley ``TxOut.hs:159-163``), an address and a value in a
      definite or an indefinite array, its size checked after them; there is no datum
      hash;
    * from version 5, ``AlonzoTxOut`` and, from version 7, ``oldTxOut`` of
      ``BabbageTxOut`` (cardano-ledger-alonzo ``TxOut.hs:390-413``, cardano-ledger-
      babbage ``TxOut.hs:562-588``): a definite array of two or three is checked
      before its items, an indefinite one ends after the address and the value or
      after a datum hash. The datum hash is a ``DataHash``: bytes, never null.
    """
    n = len(values)
    if decoding_protocol_version() < 5:
        if n < 2:
            size_mismatch(RECORD, "ShelleyTxOut", values, 2)
        output = _TransactionOutputLegacy.from_primitive(list(values[:2]))
        size_mismatch(RECORD, "ShelleyTxOut", values, 2)
        return output
    name, what = (
        ("txout", "txout") if decoding_protocol_version() < 7 else ("TxOut",) * 2
    )
    if not is_indefinite_array(values):
        if n not in (2, 3):
            wrong = "wrong" if name == "txout" else "Wrong"
            raise _txout_error(name, f"{wrong} number of terms in {what}")
    elif n < 2:
        raise DeserializeException(f"{what}: expected an address and a value")
    if n >= 3 and values[2] is None:
        # ``decCBOR`` of a ``DataHash`` (``SafeHash``): cborg's ``decodeBytes``.
        _TransactionOutputLegacy.from_primitive(list(values[:2]))
        raise DeserializeException("expected bytes")
    output = _TransactionOutputLegacy.from_primitive(list(values[:3]))
    if n > 3:
        raise _txout_error(name, f"Excess terms in {what}")
    return output


@dataclass(repr=False)
class TransactionOutput(CBORSerializable):
    """A transaction output, in the array (legacy) or map (post-Alonzo) form.

    A decoded output keeps the form it arrived in (``post_alonzo``) and its original
    bytes, so that it re-encodes byte for byte. Haskell itself re-encodes an output
    without a datum or script as an array (``encCBOR`` of ``BabbageTxOut``,
    cardano-ledger-babbage ``TxOut.hs:514-519``), but it never re-encodes one that is
    part of a transaction: the body keeps its original bytes, and an output's size in
    the ledger rules is taken from its original bytes (``Sized``, ``ctbrOutputs``,
    cardano-ledger-conway ``TxBody.hs:129``).
    """

    _MEMOIZE = True

    address: Address

    amount: Union[Value]

    datum_hash: Optional[DatumHash] = None

    datum: Optional[Datum] = None

    script: Optional[Union[NativeScript, PlutusScript]] = None

    post_alonzo: Optional[bool] = False

    def __post_init__(self):
        if isinstance(self.address, str):
            self.address = Address.from_primitive(self.address)
        if isinstance(self.amount, int):
            self.amount = Value(self.amount)

    def validate(self):
        super().validate()
        if isinstance(self.amount, Value) and (
            self.amount.coin < 0
            or self.amount.multi_asset.count(lambda p, n, v: v < 0) > 0
        ):
            raise InvalidDataException(
                f"Transaction output cannot have negative amount of ADA or "
                f"native asset: \n {self.amount}"
            )

    @property
    def lovelace(self) -> int:
        return self.amount.coin

    def to_primitive(self) -> Primitive:
        if self.datum or self.script or self.post_alonzo:
            datum = (
                _DatumOption(self.datum_hash or self.datum)
                if self.datum is not None or self.datum_hash is not None
                else None
            )
            script_ref = (
                _ScriptRef(_Script(self.script)) if self.script is not None else None
            )
            return _TransactionOutputPostAlonzo(
                self.address, self.amount, datum, script_ref
            ).to_primitive()
        else:
            return _TransactionOutputLegacy(
                self.address, self.amount, self.datum_hash
            ).to_primitive()

    @classmethod
    def from_primitive(
        cls: Type[TransactionOutput],
        value: List[Primitive],
        type_args: Optional[tuple] = None,
    ) -> TransactionOutput:
        # The legacy form is an array, definite or indefinite (``oldTxOut``,
        # cardano-ledger-babbage ``TxOut.hs:563-588``).
        if isinstance(value, (list, tuple, IndefiniteList)):
            # ``Any``: the legacy amount is typed ``Union[int, Value]``, and
            # ``__post_init__`` turns an int into a ``Value``.
            legacy: Any = (
                _decode_legacy_output(value)
                if decoding_cbor()
                else _TransactionOutputLegacy.from_primitive(value)
            )
            return cls(legacy.address, legacy.amount, datum_hash=legacy.datum_hash)
        else:
            if decoding_cbor() and decoding_protocol_version() < 7:
                # Before Babbage an output is an array only (``ShelleyTxOut``,
                # ``AlonzoTxOut``: ``decodeRecordNamed`` / ``decodeListLenOrIndef``).
                raise DeserializeException("expected list len or indef")
            output = _TransactionOutputPostAlonzo.from_primitive(value)
            datum = output.datum.datum if output.datum else None
            # The map form is kept: an output with only an address and a value, or
            # with only a datum hash, sets ``post_alonzo`` so that it re-encodes as a
            # map, as it arrived. One with an inline datum or a script is a map anyway.
            if isinstance(datum, DatumHash):
                return cls(
                    output.address,
                    output.amount,
                    datum_hash=datum,
                    script=output.script,
                    post_alonzo=output.script is None,
                )
            else:
                return cls(
                    output.address,
                    output.amount,
                    datum=datum,
                    script=output.script,
                    post_alonzo=datum is None and output.script is None,
                )


@dataclass(repr=False)
class UTxO(ArrayCBORSerializable):
    input: TransactionInput

    output: TransactionOutput

    def __repr__(self):
        return pformat(vars(self))

    def __hash__(self):
        return hash(blake2b(self.input.to_cbor() + self.output.to_cbor(), 32))


class Withdrawals(DictCBORSerializable):
    """A disctionary of reward addresses to reward withdrawal amount.

    Key is address bytes, value is an integer.

    Examples:

        >>> address = Address.from_primitive("stake_test1upyz3gk6mw5he20apnwfn96cn9rscgvmmsxc9r86dh0k66gswf59n")
        >>> Withdrawals({bytes(address): 1000000}) # doctest: +NORMALIZE_WHITESPACE
        {b'\\xe0H(\\xa2\\xda\\xdb\\xa9|\\xa9\\xfd\\x0c\\xdc\\x99\\x97X\\x99G\\x0c!\\x9b\\xdc\\r\\x82\\x8c\\xfam\\xdfmi':
        1000000}
    """

    KEY_TYPE = bytes

    VALUE_TYPE = int


def _decode_withdrawals(value: Any) -> Withdrawals:
    # ``Withdrawals (Map AccountAddress Coin)``: each key is a strict account address
    # (``fromCborAccountAddress``, cardano-ledger-core ``Address.hs:913-916``) and
    # each amount a ``Word64``, decoded in the map's order before the map is built.
    for account, amount in value.items() if hasattr(value, "items") else ():
        reward_account(account)
        word64(amount, "Withdrawal amount")
    return Withdrawals.from_primitive(value)


def _decode_update(value: Any) -> Any:
    # The protocol parameter update (key 6) exists from Shelley to Babbage. Conway's
    # body has no key 6 (``bodyFields n = invalidField n``, cardano-ledger-conway
    # ``TxBody.hs:186-261``): from version 9 it is an unknown key.
    if decoding_cbor() and decoding_protocol_version() >= 9:
        raise DeserializeException("TxBodyRaw: not a valid key: 6 (update)")
    if decoding_cbor() or isinstance(value, (list, tuple)):
        # ``decode (RecD Update <! From <! From)`` (cardano-ledger-shelley
        # ``PParams.hs:269-271``): a definite array of exactly the proposed updates,
        # each the era's ``PParamsUpdate``, and an ``EpochNo``.
        return Update.from_primitive(value)
    return value


_TxInSet = Union[List[TransactionInput], OrderedSet[TransactionInput]]
_NonEmptyTxInSet = Optional[
    Union[List[TransactionInput], NonEmptyOrderedSet[TransactionInput]]
]


def _decode_voting_procedures(value: Any) -> VotingProcedures:
    procedures = VotingProcedures.from_primitive(value)
    if decoding_cbor():
        # The voter map must not be empty (``ConwayTxBodyRaw`` guard on key 19,
        # cardano-ledger-conway ``TxBody.hs:251-256``), and neither may the votes of
        # a voter (``DecCBOR (VotingProcedures era)``, ``Governance/Procedures.hs:447-455``).
        if not len(procedures):
            raise DeserializeException(
                "TxBody: 'VotingProcedures' must be non-empty when supplied"
            )
        for voter, votes in procedures.items():
            if not len(votes):
                raise DeserializeException(
                    f"VotingProcedures require votes, but Voter: {voter} didn't have any"
                )
    return procedures


def _decode_donation(value: Any) -> int:
    donation = word64(value, "Donation")
    if decoding_cbor() and donation == 0:
        # ``decodePositiveCoin`` (``TxBody.hs:260-263``).
        raise DeserializeException("TxBody: 'Treasury Donation' must be non-zero")
    return donation


@dataclass(repr=False)
class TransactionBody(MapCBORSerializable):
    """A transaction body (Conway ``ConwayTxBodyRaw``, cardano-ledger-conway
    ``TxBody.hs:186-269``).

    A decoded body keeps its original bytes (``MemoBytes``, ``TxBody.hs:322``): its
    hash, and so the transaction id, is taken over them (``txIdTxBody``,
    cardano-ledger-core ``Core.hs:674-675``).

    On the CBOR decode path the keys 0 (inputs), 1 (outputs) and 2 (fee) are
    required, set fields follow ``decodeSet``/``OSet``, and from protocol version 9
    the Conway guards apply: certificates, withdrawals, mint, collateral inputs,
    required signers, reference inputs, voting procedures and proposal procedures
    must not be empty when present, and a donation must not be zero.
    """

    _MEMOIZE = True

    inputs: _TxInSet = field(
        default_factory=OrderedSet,
        metadata={"key": 0, "object_hook": set_field_hook("inputs", _TxInSet, SET)},
    )

    outputs: List[TransactionOutput] = field(
        default_factory=list,
        metadata={"key": 1, "object_hook": list_hook(TransactionOutput)},
    )

    fee: int = field(
        default=0, metadata={"key": 2, "object_hook": word_hook(word64, "Fee")}
    )

    ttl: Optional[int] = field(
        default=None,
        metadata={"key": 3, "optional": True, "object_hook": word_hook(word64, "TTL")},
    )

    certificates: Optional[
        Union[List[Certificate], NonEmptyOrderedSet[Certificate]]
    ] = field(
        default=None,
        metadata={
            "key": 4,
            "optional": True,
            "object_hook": set_field_hook(
                "TxBody: 'Certificates'",
                Optional[Union[List[Certificate], NonEmptyOrderedSet[Certificate]]],
                OSET,
                non_empty=True,
            ),
        },
    )

    withdraws: Optional[Withdrawals] = field(
        default=None,
        metadata={
            "key": 5,
            "optional": True,
            "object_hook": non_empty_hook(
                "TxBody: 'Withdrawals'", lambda v: _decode_withdrawals(v)
            ),
        },
    )

    update: Optional[Update] = field(
        default=None,
        metadata={"key": 6, "optional": True, "object_hook": _decode_update},
    )
    """The protocol parameter update proposal, Shelley to Babbage (an
    :class:`~pycardano.update.Update`)."""

    auxiliary_data_hash: Optional[AuxiliaryDataHash] = field(
        default=None, metadata={"key": 7, "optional": True}
    )

    validity_start: Optional[int] = field(
        default=None,
        metadata={
            "key": 8,
            "optional": True,
            "object_hook": word_hook(word64, "Validity interval start"),
        },
    )

    mint: Optional[MultiAsset] = field(
        default=None,
        metadata={
            "key": 9,
            "optional": True,
            "object_hook": non_empty_hook("TxBody: 'Mint'", _decode_mint),
        },
    )

    script_data_hash: Optional[ScriptDataHash] = field(
        default=None, metadata={"key": 11, "optional": True}
    )

    collateral: Optional[
        Union[List[TransactionInput], NonEmptyOrderedSet[TransactionInput]]
    ] = field(
        default=None,
        metadata={
            "key": 13,
            "optional": True,
            "object_hook": set_field_hook(
                "TxBody: 'Collateral Inputs'", _NonEmptyTxInSet, SET, non_empty=True
            ),
        },
    )

    required_signers: Optional[
        Union[List[VerificationKeyHash], NonEmptyOrderedSet[VerificationKeyHash]]
    ] = field(
        default=None,
        metadata={
            "key": 14,
            "optional": True,
            "object_hook": set_field_hook(
                "TxBody: 'Required Signer Hashes'",
                Optional[
                    Union[
                        List[VerificationKeyHash],
                        NonEmptyOrderedSet[VerificationKeyHash],
                    ]
                ],
                SET,
                non_empty=True,
            ),
        },
    )

    network_id: Optional[Network] = field(
        default=None, metadata={"key": 15, "optional": True}
    )

    collateral_return: Optional[TransactionOutput] = field(
        default=None, metadata={"key": 16, "optional": True}
    )

    total_collateral: Optional[int] = field(
        default=None,
        metadata={
            "key": 17,
            "optional": True,
            "object_hook": word_hook(word64, "Total collateral"),
        },
    )

    reference_inputs: Optional[
        Union[List[TransactionInput], NonEmptyOrderedSet[TransactionInput]]
    ] = field(
        default=None,
        metadata={
            "key": 18,
            "optional": True,
            "object_hook": set_field_hook(
                "TxBody: 'Reference Inputs'", _NonEmptyTxInSet, SET, non_empty=True
            ),
        },
    )

    voting_procedures: Optional[VotingProcedures] = field(
        default=None,
        metadata={
            "key": 19,
            "optional": True,
            "object_hook": _decode_voting_procedures,
        },
    )

    proposal_procedures: Optional[NonEmptyOrderedSet[ProposalProcedure]] = field(
        default=None,
        metadata={
            "key": 20,
            "optional": True,
            "object_hook": set_field_hook(
                "TxBody: 'ProposalProcedures'",
                Optional[NonEmptyOrderedSet[ProposalProcedure]],
                OSET,
                non_empty=True,
            ),
        },
    )

    current_treasury_value: Optional[int] = field(
        default=None,
        metadata={
            "key": 21,
            "optional": True,
            "object_hook": word_hook(word64, "Current treasury value"),
        },
    )

    donation: Optional[int] = field(
        default=None,
        metadata={
            "key": 22,
            "optional": True,
            "object_hook": _decode_donation,
        },
    )

    @classmethod
    @limit_primitive_type(dict, FrozenDict, DuplicateKeyMap)
    def from_primitive(
        cls: Type[TransactionBody], values: Union[dict, FrozenDict]
    ) -> TransactionBody:
        if decoding_cbor():
            # ``SparseKeyed "TxBodyRaw"`` with required fields 0, 1 and 2
            # (``TxBody.hs:264-269``): a body without one of them does not decode.
            for key, name in _REQUIRED_BODY_KEYS:
                if key not in values:
                    raise DeserializeException(
                        f"TxBodyRaw: required field {key} ({name}) is missing"
                    )
        return super(TransactionBody, cls).from_primitive(values)

    def _attach_cbor_memo(
        self, data: bytes, start: int, end: int, spans: Optional[CBORSpans] = None
    ) -> None:
        set_memo(self, data, start, end)
        spans = spans or CBORSpans(data)
        for key, value_start, value_end in spans.entries(start):
            if key == 1:
                for output, (s, e) in zip(self.outputs, spans.items(value_start)):
                    set_memo(output, data, s, e)
            elif key == 16 and self.collateral_return is not None:
                set_memo(self.collateral_return, data, value_start, value_end)
            elif key == 4 and decoding_protocol_version() < 9:
                # A MIR ``DeltaCoin`` is ``decodeInteger``, which refuses bignum
                # encodings the decoded value no longer shows (tags 5 and 6 are
                # refused from version 9).
                check_mir_deltas(data, spans, value_start)
            elif key == 6 and self.update is not None:
                # The same for the integers of the proposals' rationals.
                check_update_integers(data, spans, value_start)

    def validate(self):
        if (
            self.mint
            and self.mint.count(lambda p, n, v: v < _MIN_INT64 or v > _MAX_INT64) > 0
        ):
            raise InvalidDataException(
                f"Mint amount must be between {_MIN_INT64} and {_MAX_INT64}. \n Mint amount: {self.mint}"
            )

    def hash(self) -> bytes:
        return blake2b(self.to_cbor(), TRANSACTION_HASH_SIZE, encoder=RawEncoder)  # type: ignore

    @property
    def id(self) -> TransactionId:
        return TransactionId(self.hash())


_REQUIRED_BODY_KEYS = ((0, "inputs"), (1, "outputs"), (2, "fee"))


@dataclass(repr=False)
class Transaction(ArrayCBORSerializable):
    """A transaction: ``[body, witness set, is valid, auxiliary data]``.

    A decoded transaction is not memoized itself (``AlonzoTx`` is not ``MemoBytes``),
    but its body, witness set and auxiliary data are, so its id and every hash in it
    are taken over the original bytes.

    From Alonzo (protocol version 5) the is-valid flag is there only when the third
    element is a bool; without it the transaction is valid and has three elements
    (cardano-ledger-alonzo ``Tx.hs:588-604``). It encodes with the flag, as
    Haskell's ``AlonzoTx`` does. Shelley to Mary (versions 2 to 4) have no flag:
    ``[body, witness set, auxiliary data]`` (cardano-ledger-shelley ``Tx.hs:185-194``);
    such a transaction decodes with ``valid`` ``None`` and encodes without it.
    """

    transaction_body: TransactionBody

    transaction_witness_set: TransactionWitnessSet

    valid: Optional[bool] = field(default=True, metadata={"optional": True})

    auxiliary_data: Optional[AuxiliaryData] = None

    @property
    def json_type(self) -> str:
        return (
            "Unwitnessed Tx ConwayEra"
            if self.transaction_witness_set.vkey_witnesses is None
            else "Signed Tx ConwayEra"
        )

    @property
    def json_description(self) -> str:
        return "Ledger Cddl Format"

    @property
    def id(self) -> TransactionId:
        return self.transaction_body.id

    @classmethod
    @limit_primitive_type(list, tuple, IndefiniteList)
    def from_primitive(
        cls: Type[Transaction], values: Union[list, tuple, IndefiniteList]
    ) -> Transaction:
        if not decoding_cbor():
            return super(Transaction, cls).from_primitive(values)
        n = len(values)
        if decoding_protocol_version() < 5:
            # ``RecD ShelleyTx <*! From <*! From <*! D (decodeNullStrictMaybe ...)``:
            # exactly three elements, no flag.
            check_arity("ShelleyTx", values, 3)
            valid: Optional[bool] = None
            aux = values[2]
        else:
            # ``decodeRecordNamed "AlonzoTx"``: after the body and the witness set,
            # ``peekTokenType`` decides; only a bool is the flag. The record then has
            # 4 elements with the flag and 3 without.
            flagged = n >= 3 and type(values[2]) is bool
            check_arity("AlonzoTx", values, 4 if flagged else 3)
            valid = values[2] if flagged else True
            aux = values[3] if flagged else values[2]
        return cls(
            TransactionBody.from_primitive(values[0]),
            TransactionWitnessSet.from_primitive(values[1]),
            valid,
            None if aux is None else AuxiliaryData.from_primitive(aux),
        )

    def _attach_cbor_memo(
        self, data: bytes, start: int, end: int, spans: Optional[CBORSpans] = None
    ) -> None:
        spans = spans or CBORSpans(data)
        items = spans.items(start)
        self.transaction_body._attach_cbor_memo(data, *items[0], spans)
        self.transaction_witness_set._attach_cbor_memo(data, *items[1], spans)
        if self.auxiliary_data is not None and len(items) in (3, 4):
            # The auxiliary data is the last element, after the flag if there is one.
            self.auxiliary_data._attach_cbor_memo(data, *items[-1], spans)
