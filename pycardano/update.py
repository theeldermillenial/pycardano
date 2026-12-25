"""The protocol parameter update proposal of a pre-Conway transaction body (key 6).

From Shelley to Babbage a transaction may carry an ``Update`` (cardano-ledger-shelley
``PParams.hs:250-271``): proposed parameter updates by genesis key, and the epoch
they are for. Conway has no key 6 (``bodyFields n = invalidField n``,
cardano-ledger-conway ``TxBody.hs``); its parameter changes are governance actions
(:class:`pycardano.governance.ProtocolParamUpdate`).

* ``Update`` is ``decode (RecD Update <! From <! From)``: a definite array of
  exactly the proposals and an ``EpochNo`` (``decodeWord64``).
* ``ProposedPPUpdates`` is ``Map (KeyHash GenesisRole) (PParamsUpdate era)``
  (``decodeMap``): below version 9 a repeated genesis key keeps the last entry, after
  every pair has decoded.
* ``PParamsUpdate era`` below version 12 is ``decode (SparseKeyed name
  emptyPParamsUpdate updateField [])`` (cardano-ledger-core ``Core/PParams.hs:
  264-300``): a definite or an indefinite map from a ``Word`` key to the field, a
  repeated key refused (``duplicateKey``, cardano-ledger-binary ``Coders.hs:563-640``)
  and a key that is not one of the era's ``eraPParams`` refused (``invalidField``,
  "(Int,Void) not a valid key"). The fields of each era are those of its
  ``eraPParams`` list: :class:`ShelleyProtocolParamUpdate` (Shelley, Allegra and Mary,
  ``Shelley/PParams.hs:533-551``), :class:`AlonzoProtocolParamUpdate`
  (``Alonzo/PParams.hs:343-368``) and :class:`BabbageProtocolParamUpdate`
  (``Babbage/PParams.hs:204-227``).

The era is the one of the protocol version the transaction decodes at: 2 to 4
Shelley to Mary, 5 and 6 Alonzo, 7 and 8 Babbage. A decoded value fails with the
text of the Haskell decoder that refuses it (see :mod:`pycardano._cborg`).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from fractions import Fraction
from typing import Any, Callable, ClassVar, Dict, List, Optional, Tuple, Type

from pycardano._cborg import (
    bounded_ratio,
    cborg_hash,
    cborg_int64,
    cborg_word,
    cborg_word16,
    cborg_word32,
    check_cborg_integer,
    expect_list,
    map_pairs,
)
from pycardano._strict import (
    INT64_MAX,
    RECORD,
    SUM,
    check_arity,
    decoding_cbor,
    decoding_protocol_version,
    era_name,
    invalid_key,
    recd,
    size_mismatch,
)
from pycardano.exception import DeserializeException
from pycardano.governance import ExUnitPrices, ProtocolVersion
from pycardano.hash import VERIFICATION_KEY_HASH_SIZE, VerificationKeyHash
from pycardano.plutus import ExecutionUnits
from pycardano.serialization import (
    ArrayCBORSerializable,
    CBORSerializable,
    CBORSpans,
    MapCBORSerializable,
)

__all__ = [
    "AlonzoProtocolParamUpdate",
    "BabbageProtocolParamUpdate",
    "Nonce",
    "ShelleyProtocolParamUpdate",
    "Update",
    "check_update_integers",
]

NONCE_SIZE = 32

# ``maxVersion`` of cardano-ledger-binary 1.10 (``Version.hs``): the decoder of a
# ``Version`` refuses any major above it.
MAX_VERSION = 13

# ``ProtVerHigh era`` (cardano-ledger-core ``Internal/Definition/Era.hs``) by
# decoding protocol version: ``decodeProtVer @era`` allows one major version more.
_PROT_VER_HIGH = {2: 2, 3: 3, 4: 4, 5: 6, 6: 6, 7: 8, 8: 8}


# --- field decoders ---------------------------------------------------------------


def _coin(value: Any) -> int:
    # ``Coin``, ``CompactForm Coin``, ``CoinPerByte`` and ``CoinPerWord``:
    # ``decodeWord64`` (cardano-ledger-core ``Coin.hs``).
    return cborg_word(value)


def _unit_interval(value: Any) -> Fraction:
    return bounded_ratio(value, unit=True)


def _non_negative_interval(value: Any) -> Fraction:
    return bounded_ratio(value, unit=False)


@dataclass(repr=False, frozen=True)
class Nonce(CBORSerializable):
    """``data Nonce = Nonce !(Hash Blake2b_256 Nonce) | NeutralNonce`` (cardano-ledger-core
    ``BaseTypes.hs:565-597``): ``[0]`` for the neutral nonce, ``[1, hash]`` for a
    nonce. ``hash`` is None for the neutral nonce.

    Below version 12 it is ``Summands "Nonce"``: a definite or an indefinite array,
    the tag, its fields, then the size."""

    hash: Optional[bytes] = None

    def to_primitive(self) -> list:
        if self.hash is None:
            return [0]
        return [1, self.hash]

    @classmethod
    def from_primitive(
        cls: Type[Nonce], value: Any, type_args: Optional[tuple] = None
    ) -> Nonce:
        if isinstance(value, Nonce):
            return value
        if not decoding_cbor():
            values = list(value)
            if values and values[0] == 1:
                check_arity("Nonce", values, 2)
                return cls(bytes(values[1]))
            check_arity("Nonce", values, 1)
            return cls(None)
        values = expect_list(value)
        if not values:
            size_mismatch(SUM, "Nonce", values, 1)
        code = cborg_word(values[0])
        if code == 0:
            size_mismatch(SUM, "Nonce", values, 1)
            return cls(None)
        if code != 1:
            raise invalid_key("Nonce", code)
        if len(values) < 2:
            # Haskell reads the hash from whatever follows the array.
            raise DeserializeException("expected bytes")
        obj = cls(cborg_hash(values[1], NONCE_SIZE))
        size_mismatch(SUM, "Nonce", values, 2)
        return obj

    def __repr__(self):
        if self.hash is None:
            return "Nonce(neutral)"
        return f"Nonce(hex='{self.hash.hex()}')"


def _nonce(value: Any) -> Nonce:
    return Nonce.from_primitive(value)


def _protocol_version(value: Any) -> ProtocolVersion:
    """``decodeProtVer @era`` (cardano-ledger-core ``BaseTypes.hs:247-262``): a
    ``ProtVer`` (``decodeRecordNamed "CBORGroup"``: the major ``Version``, then the
    ``Word32`` minor, then the size), then a major of at most one above
    ``ProtVerHigh era``."""
    if not decoding_cbor():
        if isinstance(value, ProtocolVersion):
            return value
        return ProtocolVersion.from_primitive(value)
    values = expect_list(value)
    if len(values) < 2:
        # Haskell reads the missing fields from whatever follows the array.
        size_mismatch(RECORD, "CBORGroup", values, 2)
    major = cborg_word32(values[0])
    if major > MAX_VERSION:
        raise DeserializeException(
            f"Unsupported version value: {major}. "
            f"Expected value in bounds: [0, {MAX_VERSION}]"
        )
    minor = cborg_word32(values[1])
    size_mismatch(RECORD, "CBORGroup", values, 2)
    highest = _PROT_VER_HIGH.get(decoding_protocol_version(), MAX_VERSION - 1) + 1
    if major > highest:
        raise DeserializeException(
            f"Protocol version Version {major} exceeds the maximum expected version "
            f"of Version {highest}"
        )
    return ProtocolVersion(major, minor)


def _ex_units_part(value: Any) -> int:
    # ``decNat``: ``decodeWord64``, then at most ``maxBound :: Int64``
    # (cardano-ledger-core ``Plutus/ExUnits.hs``).
    word = cborg_word(value)
    if decoding_cbor() and word > INT64_MAX:
        raise DeserializeException(
            "An error occured while decoding ExUnits field.\n"
            "Error: values must not exceed maxBound :: Int64"
        )
    return word


def _ex_units(value: Any) -> ExecutionUnits:
    """``ExUnits`` below version 12: ``decode (RecD ..)`` of the memory and the steps,
    a definite array of exactly two (cardano-ledger-core ``Plutus/ExUnits.hs``)."""
    if not decoding_cbor():
        if isinstance(value, ExecutionUnits):
            return value
        return ExecutionUnits.from_primitive(value)
    values = expect_list(value)
    recd(values, 2)
    return ExecutionUnits(_ex_units_part(values[0]), _ex_units_part(values[1]))


def _prices(value: Any) -> ExUnitPrices:
    """``Prices`` below version 12: ``decode (RecD Prices <! From <! From)``, two
    ``NonNegativeInterval``s (cardano-ledger-core ``Plutus/ExUnits.hs``)."""
    if not decoding_cbor():
        if isinstance(value, ExUnitPrices):
            return value
        return ExUnitPrices.from_primitive(value)
    values = expect_list(value)
    recd(values, 2)
    return ExUnitPrices(
        _non_negative_interval(values[0]), _non_negative_interval(values[1])
    )


# ``costModelInitParamCount`` (cardano-ledger-core ``Plutus/CostModels.hs:299-307``).
_LEGACY_PARAM_COUNT = {0: 166, 1: 175}
_LANGUAGE_NAMES = ("PlutusV1", "PlutusV2", "PlutusV3", "PlutusV4")


def _legacy_cost_models(value: Any) -> Dict[int, List[int]]:
    """``CostModels`` below version 9: ``decodeCostModelsFailing``, a ``decodeMapByKey``
    from a ``Language`` (``decodeEnumBounded``: 0 to 3) to ``decodeCostModelLegacy``
    (cardano-ledger-core ``Plutus/CostModels.hs:378-409``): only PlutusV1 and
    PlutusV2, each a list of ``Int64`` of exactly the language's initial parameter
    count. A repeated language keeps the last entry after every pair has decoded."""
    if not decoding_cbor():
        return dict(value)
    out: Dict[int, List[int]] = {}
    for language, params in map_pairs(value):
        lang = cborg_int64(language)
        if not 0 <= lang < len(_LANGUAGE_NAMES):
            raise DeserializeException(
                f"Failed to decode an Enum: {lang} for TypeRep: Language"
            )
        if lang not in _LEGACY_PARAM_COUNT:
            raise DeserializeException(
                "Legacy CostModel decoding is not supported for "
                f"{_LANGUAGE_NAMES[lang]} language version"
            )
        values = [cborg_int64(p) for p in expect_list(params)]
        expected = _LEGACY_PARAM_COUNT[lang]
        if len(values) != expected:
            raise DeserializeException(
                f"Expected array with {expected} entries, but encoded array has "
                f"{len(values)} entries."
            )
        out[lang] = values
    return out


# --- the parameter updates of each era --------------------------------------------


def _ppu(key: int, decode: Callable[[Any], Any]) -> Any:
    return field(
        default=None, metadata={"key": key, "optional": True, "decode": decode}
    )


class _PreConwayParamUpdate(MapCBORSerializable):
    """``PParamsUpdate era`` below version 12 (see the module docstring)."""

    _DECODERS: ClassVar[Dict[int, Tuple[str, Callable[[Any], Any]]]]

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._DECODERS = {}

    @classmethod
    def _decoders(cls) -> Dict[int, Tuple[str, Callable[[Any], Any]]]:
        if not cls._DECODERS:
            cls._DECODERS.update(
                (f.metadata["key"], (f.name, f.metadata["decode"])) for f in fields(cls)
            )
        return cls._DECODERS

    @classmethod
    def from_primitive(cls, value: Any, type_args: Optional[tuple] = None) -> Any:
        values = value
        decoders = cls._decoders()
        if not decoding_cbor():
            return cls(**{decoders[k][0]: decoders[k][1](v) for k, v in values.items()})
        kwargs = {}
        seen: set = set()
        for key, item in map_pairs(values):
            # ``applyField``: the key (``decodeWord``), refused when repeated, then
            # the field it names, decoded.
            cborg_word(key)
            if key in seen:
                raise DeserializeException(
                    "An error occured while decoding Duplicate key:.\nError: "
                    f"{key} while decoding type PParamsUpdate {era_name()}"
                )
            entry = decoders.get(key)
            if entry is None:
                raise invalid_key("Void", key)
            name, decode = entry
            kwargs[name] = decode(item)
            seen.add(key)
        return cls(**kwargs)


@dataclass(repr=False)
class ShelleyProtocolParamUpdate(_PreConwayParamUpdate):
    """``ShelleyPParams StrictMaybe`` (cardano-ledger-shelley ``PParams.hs:100-136``),
    the parameter update of Shelley, Allegra and Mary: keys 0 to 16."""

    min_fee_a: Optional[int] = _ppu(0, _coin)
    min_fee_b: Optional[int] = _ppu(1, _coin)
    max_block_body_size: Optional[int] = _ppu(2, cborg_word32)
    max_transaction_size: Optional[int] = _ppu(3, cborg_word32)
    max_block_header_size: Optional[int] = _ppu(4, cborg_word16)
    key_deposit: Optional[int] = _ppu(5, _coin)
    pool_deposit: Optional[int] = _ppu(6, _coin)
    maximum_epoch: Optional[int] = _ppu(7, cborg_word32)
    n_opt: Optional[int] = _ppu(8, cborg_word16)
    pool_pledge_influence: Optional[Fraction] = _ppu(9, _non_negative_interval)
    expansion_rate: Optional[Fraction] = _ppu(10, _unit_interval)
    treasury_growth_rate: Optional[Fraction] = _ppu(11, _unit_interval)
    decentralization: Optional[Fraction] = _ppu(12, _unit_interval)
    extra_entropy: Optional[Nonce] = _ppu(13, _nonce)
    protocol_version: Optional[ProtocolVersion] = _ppu(14, _protocol_version)
    min_utxo_value: Optional[int] = _ppu(15, _coin)
    min_pool_cost: Optional[int] = _ppu(16, _coin)


@dataclass(repr=False)
class AlonzoProtocolParamUpdate(_PreConwayParamUpdate):
    """``AlonzoPParams StrictMaybe`` (cardano-ledger-alonzo ``PParams.hs:255-282,
    343-368``): Shelley's keys without 15 (the minimum UTxO value), and 17 to 24."""

    min_fee_a: Optional[int] = _ppu(0, _coin)
    min_fee_b: Optional[int] = _ppu(1, _coin)
    max_block_body_size: Optional[int] = _ppu(2, cborg_word32)
    max_transaction_size: Optional[int] = _ppu(3, cborg_word32)
    max_block_header_size: Optional[int] = _ppu(4, cborg_word16)
    key_deposit: Optional[int] = _ppu(5, _coin)
    pool_deposit: Optional[int] = _ppu(6, _coin)
    maximum_epoch: Optional[int] = _ppu(7, cborg_word32)
    n_opt: Optional[int] = _ppu(8, cborg_word16)
    pool_pledge_influence: Optional[Fraction] = _ppu(9, _non_negative_interval)
    expansion_rate: Optional[Fraction] = _ppu(10, _unit_interval)
    treasury_growth_rate: Optional[Fraction] = _ppu(11, _unit_interval)
    decentralization: Optional[Fraction] = _ppu(12, _unit_interval)
    extra_entropy: Optional[Nonce] = _ppu(13, _nonce)
    protocol_version: Optional[ProtocolVersion] = _ppu(14, _protocol_version)
    min_pool_cost: Optional[int] = _ppu(16, _coin)
    coins_per_utxo_word: Optional[int] = _ppu(17, _coin)
    cost_models: Optional[Dict[int, List[int]]] = _ppu(18, _legacy_cost_models)
    execution_costs: Optional[ExUnitPrices] = _ppu(19, _prices)
    max_tx_ex_units: Optional[ExecutionUnits] = _ppu(20, _ex_units)
    max_block_ex_units: Optional[ExecutionUnits] = _ppu(21, _ex_units)
    max_value_size: Optional[int] = _ppu(22, cborg_word32)
    collateral_percentage: Optional[int] = _ppu(23, cborg_word16)
    max_collateral_inputs: Optional[int] = _ppu(24, cborg_word16)


@dataclass(repr=False)
class BabbageProtocolParamUpdate(_PreConwayParamUpdate):
    """``BabbagePParams StrictMaybe`` (cardano-ledger-babbage ``PParams.hs:100-140,
    204-227``): Alonzo's keys without 12 and 13 (decentralization and extra entropy);
    key 17 is the cost per UTxO byte."""

    min_fee_a: Optional[int] = _ppu(0, _coin)
    min_fee_b: Optional[int] = _ppu(1, _coin)
    max_block_body_size: Optional[int] = _ppu(2, cborg_word32)
    max_transaction_size: Optional[int] = _ppu(3, cborg_word32)
    max_block_header_size: Optional[int] = _ppu(4, cborg_word16)
    key_deposit: Optional[int] = _ppu(5, _coin)
    pool_deposit: Optional[int] = _ppu(6, _coin)
    maximum_epoch: Optional[int] = _ppu(7, cborg_word32)
    n_opt: Optional[int] = _ppu(8, cborg_word16)
    pool_pledge_influence: Optional[Fraction] = _ppu(9, _non_negative_interval)
    expansion_rate: Optional[Fraction] = _ppu(10, _unit_interval)
    treasury_growth_rate: Optional[Fraction] = _ppu(11, _unit_interval)
    protocol_version: Optional[ProtocolVersion] = _ppu(14, _protocol_version)
    min_pool_cost: Optional[int] = _ppu(16, _coin)
    ada_per_utxo_byte: Optional[int] = _ppu(17, _coin)
    cost_models: Optional[Dict[int, List[int]]] = _ppu(18, _legacy_cost_models)
    execution_costs: Optional[ExUnitPrices] = _ppu(19, _prices)
    max_tx_ex_units: Optional[ExecutionUnits] = _ppu(20, _ex_units)
    max_block_ex_units: Optional[ExecutionUnits] = _ppu(21, _ex_units)
    max_value_size: Optional[int] = _ppu(22, cborg_word32)
    collateral_percentage: Optional[int] = _ppu(23, cborg_word16)
    max_collateral_inputs: Optional[int] = _ppu(24, cborg_word16)


def param_update_class(protocol_version: int) -> Type[_PreConwayParamUpdate]:
    """The ``PParamsUpdate`` of the era a protocol version decodes in (2 to 8)."""
    if protocol_version <= 4:
        return ShelleyProtocolParamUpdate
    if protocol_version <= 6:
        return AlonzoProtocolParamUpdate
    return BabbageProtocolParamUpdate


@dataclass(repr=False)
class Update(ArrayCBORSerializable):
    """``Update !(ProposedPPUpdates era) !EpochNo`` (cardano-ledger-shelley
    ``PParams.hs:250-271``): the parameter updates proposed by each genesis key, and
    the epoch they are for.

    Encoded as Haskell's ``encCBOR``: a definite array of the proposals, a ``Map``
    in key order, and the epoch."""

    proposed_updates: Dict[VerificationKeyHash, _PreConwayParamUpdate]
    """The parameter update proposed by each genesis key (``KeyHash GenesisRole``)"""

    epoch: int
    """The epoch the proposals are for"""

    @classmethod
    def from_primitive(
        cls: Type[Update], value: Any, type_args: Optional[tuple] = None
    ) -> Update:
        values = value
        ppu = param_update_class(decoding_protocol_version())
        if not decoding_cbor():
            check_arity("Update", values, 2)
            return cls(
                {
                    VerificationKeyHash.from_primitive(k): (
                        v
                        if isinstance(v, _PreConwayParamUpdate)
                        else ppu.from_primitive(v)
                    )
                    for k, v in values[0].items()
                },
                values[1],
            )
        # ``decode (RecD Update <! From <! From)``: the size first, an indefinite
        # array refused.
        values = expect_list(values)
        recd(values, 2)
        proposed: Dict[VerificationKeyHash, _PreConwayParamUpdate] = {}
        for genesis, update in map_pairs(values[0]):
            key = VerificationKeyHash(cborg_hash(genesis, VERIFICATION_KEY_HASH_SIZE))
            proposed[key] = ppu.from_primitive(update)
        return cls(proposed, cborg_word(values[1]))

    def to_shallow_primitive(self) -> list:
        proposed = {
            k: self.proposed_updates[k]
            for k in sorted(self.proposed_updates, key=bytes)
        }
        return [proposed, self.epoch]


# The keys of the bounded rationals (``UnitInterval``, ``NonNegativeInterval``) and of
# ``Prices`` (two of them), in every pre-Conway era that has them.
_RATIONAL_KEYS = (9, 10, 11, 12)
_PRICES_KEY = 19


def _check_rational_integers(data: bytes, spans: CBORSpans, start: int) -> None:
    # ``decodeRationalWithTag``: the tag, then the numerator and the denominator, each
    # ``decodeInteger`` (cardano-ledger-binary ``Decoding/Decoder.hs``).
    for item_start, _ in spans.items(start):
        check_cborg_integer(data, item_start)


def check_update_integers(data: bytes, spans: CBORSpans, update_start: int) -> None:
    """Check the integers inside the rationals of every proposal of the ``Update``
    at ``data[update_start]`` as cborg's ``decodeInteger`` reads them
    (:func:`pycardano._cborg.check_cborg_integer`): a bignum must have the one-byte
    tag head and a definite byte string, which the decoded :class:`~fractions.Fraction`
    no longer shows. Called by the transaction body over its original bytes, after
    the body decoded."""
    proposals_start = spans.items(update_start)[0][0]
    for _, ppu_start, _ in spans.entries(proposals_start):
        for key, value_start, _ in spans.entries(ppu_start):
            if key in _RATIONAL_KEYS:
                _check_rational_integers(data, spans, value_start)
            elif key == _PRICES_KEY:
                for price_start, _ in spans.items(value_start):
                    _check_rational_integers(data, spans, price_start)
