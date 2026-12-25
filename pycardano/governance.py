from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, unique
from fractions import Fraction
from typing import Any, Callable, ClassVar, Dict, List, Optional, Type, Union

from pprintpp import pformat

from pycardano._immutable import ImmutableValue, _set
from pycardano._strict import (
    RECD,
    RECORD,
    SUM,
    check_arity,
    check_tag,
    decoding_cbor,
    int64,
    invalid_key,
    non_negative_interval,
    recd,
    reward_account,
    size_mismatch,
    unit_interval,
    word8,
    word16,
    word32,
    word64,
    word_hook,
)
from pycardano.cbor import FrozenDict
from pycardano.certificate import Anchor, GovernanceCredential, GovernanceKeyType
from pycardano.crypto.bech32 import bech32_decode, convertbits, encode
from pycardano.exception import (
    DecodingException,
    DeserializeException,
    InvalidDataException,
)
from pycardano.hash import (
    PolicyHash,
    ScriptHash,
    TransactionId,
    VerificationKeyHash,
    _hash_bytes,
    _hash_bytes_from_primitive,
    _typed_hash,
)
from pycardano.plutus import ExecutionUnits
from pycardano.serialization import (
    SET,
    ArrayCBORSerializable,
    CodedSerializable,
    DictCBORSerializable,
    DuplicateKeyMap,
    IndefiniteList,
    MapCBORSerializable,
    OrderedSet,
    Primitive,
    _lazy_field_handler,
    limit_primitive_type,
    resolve_duplicate_keys,
    set_field_hook,
)

__all__ = [
    "CommitteeColdCredential",
    "CommitteeHotCredential",
    "CommitteeColdCredentialEpochMap",
    "ParameterChangeAction",
    "ProtocolVersion",
    "HardForkInitiationAction",
    "TreasuryWithdrawalsAction",
    "NoConfidence",
    "UpdateCommittee",
    "NewConstitution",
    "Constitution",
    "InfoAction",
    "GovActionId",
    "VotingProcedure",
    "VotingProcedures",
    "VoterType",
    "Voter",
    "GovAction",
    "Vote",
    "Anchor",
    "GovActionIdToVotingProcedure",
    "ProposalProcedure",
    "ProtocolParamUpdate",
    "ExUnitPrices",
    "DRepVotingThresholds",
    "TreasuryWithdrawal",
    "PoolVotingThresholds",
]


class CommitteeColdCredential(GovernanceCredential):
    """Represents a cold credential for a committee member."""

    __slots__ = ()

    governance_key_type: ClassVar[GovernanceKeyType] = GovernanceKeyType.CC_COLD


class CommitteeHotCredential(GovernanceCredential):
    """Represents a hot credential for a committee member."""

    __slots__ = ()

    governance_key_type: ClassVar[GovernanceKeyType] = GovernanceKeyType.CC_HOT


@unique
class Vote(Enum):
    """Represents possible voting choices in the governance system."""

    NO = 0
    YES = 1
    ABSTAIN = 2


class GovActionId(ImmutableValue, ArrayCBORSerializable):
    """Represents a unique identifier for a governance action.

    This identifier consists of a transaction ID and an index within that transaction:
    ``data GovActionId = GovActionId !TxId !GovActionIx`` deriving ``Eq, Ord``
    (cardano-ledger-conway ``Governance/Procedures.hs``).

    Immutable and slotted. The transaction id is kept as exact ``bytes``;
    ``transaction_id`` returns a typed hash, a new but equal object on every read.
    """

    __slots__ = ("_txid", "gov_action_index")

    _txid: bytes
    """The transaction id, as exact bytes."""

    transaction_id: TransactionId
    """The transaction ID where this governance action was submitted"""

    gov_action_index: int
    """The index of this governance action within the transaction (0-65535)"""

    def __init__(self, transaction_id: TransactionId, gov_action_index: int):
        if not 0 <= gov_action_index <= 65535:  # uint .size 2
            raise ValueError("gov_action_index must be between 0 and 65535")
        _set(self, "_txid", _hash_bytes(TransactionId, transaction_id))
        _set(self, "gov_action_index", gov_action_index)

    @property  # type: ignore[no-redef]
    def transaction_id(self) -> TransactionId:
        return _typed_hash(TransactionId, self._txid)

    def __reduce__(self):
        return (self.__class__, (self.transaction_id, self.gov_action_index))

    @classmethod
    @limit_primitive_type(list, tuple, IndefiniteList)
    def from_primitive(
        cls: Type[GovActionId], values: Union[list, tuple, IndefiniteList]
    ) -> GovActionId:
        if decoding_cbor():
            # Below protocol version 12: ``decode (RecD GovActionId <! From <! From)``
            # (``Governance/Procedures.hs:181-189``), a definite array of exactly two.
            recd(values, 2)
        else:
            check_arity("GovActionId", values, 2)
        obj = object.__new__(cls)
        _set(obj, "_txid", _hash_bytes_from_primitive(TransactionId, values[0]))
        # GovActionIx is a Word16 ("expected word16").
        _set(obj, "gov_action_index", word16(values[1], "GovActionIx"))
        return obj

    def to_shallow_primitive(self):
        return [self._txid, self.gov_action_index]

    def __eq__(self, other):
        if not isinstance(other, GovActionId):
            return NotImplemented
        return (
            self._txid == other._txid
            and self.gov_action_index == other.gov_action_index
        )

    def __hash__(self):
        return hash((self._txid, self.gov_action_index))

    # ``GovActionId`` derives Ord on (transaction id, index).
    def _haskell_ord_key(self):
        return (self._txid, self.gov_action_index)

    def __lt__(self, other):
        if not isinstance(other, GovActionId):
            return NotImplemented
        return self._haskell_ord_key() < other._haskell_ord_key()

    def __le__(self, other):
        if not isinstance(other, GovActionId):
            return NotImplemented
        return self._haskell_ord_key() <= other._haskell_ord_key()

    def __gt__(self, other):
        if not isinstance(other, GovActionId):
            return NotImplemented
        return self._haskell_ord_key() > other._haskell_ord_key()

    def __ge__(self, other):
        if not isinstance(other, GovActionId):
            return NotImplemented
        return self._haskell_ord_key() >= other._haskell_ord_key()

    def __repr__(self):
        return f"{self.encode()}"

    def __bytes__(self):
        # Convert index to hex (no prefix, lowercase)
        idx_hex = f"{self.gov_action_index:x}"

        # Pad to even-length hex
        if len(idx_hex) % 2 != 0:
            idx_hex = f"0{idx_hex}"

        try:
            idx_bytes = bytes.fromhex(idx_hex)
            return self._txid + idx_bytes
        except ValueError as e:
            raise InvalidDataException(f"Error encoding data: {idx_hex}") from e

    def encode(self) -> str:
        """Encode the governance action ID in Bech32 format.

        More info about Bech32 `here <https://github.com/bitcoin/bips/blob/master/bip-0173.mediawiki#Bech32>`_.

        Returns:
            str: Encoded pool key hash in Bech32.

        Examples:
            >>> transaction_id = TransactionId(bytes.fromhex("00" * 32))
            >>> gov_action_id = GovActionId(transaction_id=transaction_id, gov_action_index=17)
            >>> print(gov_action_id.encode())
            gov_action1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqpzklpgpf
        """
        return encode(
            "gov_action",
            bytes(self),
        )

    @classmethod
    def decode(cls, data: str) -> GovActionId:
        """Decode a bech32 string into a governance action ID object.

        Args:
            data (str): Bech32-encoded string.

        Returns:
            GovActionId: Decoded governance action ID.

        Raises:
            DecodingException: When the input string is not a valid governance action ID.

        Examples:
            >>> bech32_id = "gov_action1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqpzklpgpf"
            >>> gov_action_id = GovActionId.decode(bech32_id)
            >>> transaction_id = TransactionId(bytes.fromhex("00" * 32))
            >>> assert gov_action_id == GovActionId(transaction_id, 17)
        """
        hrp, checksum, _ = bech32_decode(data)
        value = bytes(convertbits(checksum, 5, 8, False))

        if hrp != "gov_action":
            raise DecodingException("Invalid GovActionId bech32 string")

        # Transaction ID is always 32 bytes, the rest is the index
        if len(value) < 33:
            raise DecodingException(
                f"Invalid GovActionId length: {len(value)}, expected at least 33 bytes"
            )

        tx_id = TransactionId(value[:32])
        index_bytes = value[32:]
        index = int.from_bytes(index_bytes, "big")
        return cls(transaction_id=tx_id, gov_action_index=index)


def _optional_hook(check: Callable[[Any, str], Any], what: str, key: int):
    def hook(value: Any) -> Any:
        return check(value, what)

    return field(
        default=None, metadata={"key": key, "optional": True, "object_hook": hook}
    )


def _ratio(check: Callable[[Any, str], Any], what: str) -> Callable[[Any], Any]:
    """A field hook for a ``BoundedRatio``: the tag-30 rational, in bounds."""

    def hook(value: Any) -> Any:
        check(value, what)
        if not isinstance(value, Fraction):
            raise DeserializeException(
                f"{what}: expected a rational (tag 30), got {type(value).__name__}"
            )
        return value

    return hook


@dataclass(repr=False)
class ExUnitPrices(ArrayCBORSerializable):
    """Represents execution unit prices for memory and CPU steps."""

    # Below protocol version 12: ``decode (RecD Prices <! From <! From)``
    # (cardano-ledger-core ``Plutus/ExUnits.hs:235-243``).
    _HASKELL_DECODER = (RECD, "")

    # ``Prices`` (cardano-ledger-core ``Plutus/ExUnits.hs:235-243``): two
    # ``NonNegativeInterval``s.
    mem_price: Fraction = field(
        metadata={"object_hook": _ratio(non_negative_interval, "Prices mem")}
    )
    """Memory price as a nonnegative interval (numerator, denominator)"""

    step_price: Fraction = field(
        metadata={"object_hook": _ratio(non_negative_interval, "Prices steps")}
    )
    """Step price as a nonnegative interval (numerator, denominator)"""


@dataclass(repr=False)
class DRepVotingThresholds(ArrayCBORSerializable):
    """Represents DRep voting thresholds as an array of unit intervals."""

    # ``decodeRecordNamed "DRepVotingThresholds" (const 10)`` (cardano-ledger-conway
    # ``PParams.hs:520-533``).
    _HASKELL_DECODER = (RECORD, "DRepVotingThresholds")

    motion_no_confidence: Fraction = field(
        metadata={"object_hook": _ratio(unit_interval, "motion_no_confidence")}
    )
    """Threshold for no confidence motions"""

    committee_normal: Fraction = field(
        metadata={"object_hook": _ratio(unit_interval, "committee_normal")}
    )
    """Threshold for normal committee updates"""

    committee_no_confidence: Fraction = field(
        metadata={"object_hook": _ratio(unit_interval, "committee_no_confidence")}
    )
    """Threshold for committee updates during no confidence"""

    update_constitution: Fraction = field(
        metadata={"object_hook": _ratio(unit_interval, "update_constitution")}
    )
    """Threshold for constitution updates"""

    hard_fork_initiation: Fraction = field(
        metadata={"object_hook": _ratio(unit_interval, "hard_fork_initiation")}
    )
    """Threshold for hard fork initiation"""

    pp_network_group: Fraction = field(
        metadata={"object_hook": _ratio(unit_interval, "pp_network_group")}
    )
    """Threshold for network group protocol parameter updates"""

    pp_economic_group: Fraction = field(
        metadata={"object_hook": _ratio(unit_interval, "pp_economic_group")}
    )
    """Threshold for economic group protocol parameter updates"""

    pp_technical_group: Fraction = field(
        metadata={"object_hook": _ratio(unit_interval, "pp_technical_group")}
    )
    """Threshold for technical group protocol parameter updates"""

    pp_governance_group: Fraction = field(
        metadata={"object_hook": _ratio(unit_interval, "pp_governance_group")}
    )
    """Threshold for governance group protocol parameter updates"""

    treasury_withdrawal: Fraction = field(
        metadata={"object_hook": _ratio(unit_interval, "treasury_withdrawal")}
    )
    """Threshold for treasury withdrawals"""


@dataclass(repr=False)
class PoolVotingThresholds(ArrayCBORSerializable):
    """Represents pool voting thresholds as an array of unit intervals."""

    # ``decodeRecordNamed "PoolVotingThresholds" (const 5)`` (cardano-ledger-conway
    # ``PParams.hs:367-375``).
    _HASKELL_DECODER = (RECORD, "PoolVotingThresholds")

    motion_no_confidence: Fraction = field(
        metadata={"object_hook": _ratio(unit_interval, "motion_no_confidence")}
    )
    """Threshold for no confidence motions"""

    committee_normal: Fraction = field(
        metadata={"object_hook": _ratio(unit_interval, "committee_normal")}
    )
    """Threshold for normal committee updates"""

    committee_no_confidence: Fraction = field(
        metadata={"object_hook": _ratio(unit_interval, "committee_no_confidence")}
    )
    """Threshold for committee updates during no confidence"""

    hard_fork_initiation: Fraction = field(
        metadata={"object_hook": _ratio(unit_interval, "hard_fork_initiation")}
    )
    """Threshold for hard fork initiation"""

    ppec_voting_threshold: Fraction = field(
        metadata={"object_hook": _ratio(unit_interval, "ppec_voting_threshold")}
    )
    """Threshold for protocol parameter and economic group voting"""


_COST_MODEL_VALUES = _lazy_field_handler(List[int])


def _decode_cost_models(value: Any) -> Any:
    """``CostModels`` in a parameter update (cardano-ledger-core
    ``Plutus/CostModels.hs:374-389``): from version 9 ``decodeCostModelsLenientLazy``,
    a map from a ``Word8`` language to a list of ``Int64``; unknown languages and any
    number of parameters are kept (the rules check them later). It is a ``Map``
    (``decodeMap``), so a repeated language is refused from version 9."""
    items: Any
    if type(value) is DuplicateKeyMap:
        # Every pair decodes; ``Map.fromList`` keeps the last entry of a language.
        items = value.pairs
        value = resolve_duplicate_keys(value, "CostModels")
    elif isinstance(value, (dict, FrozenDict)):
        items = value.items()
    else:
        raise DeserializeException(
            f"CostModels: expected a map, got {type(value).__name__}"
        )
    out: Dict[int, List[int]] = {}
    for language, params in items:
        word8(language, "CostModels language")
        if not isinstance(params, (list, tuple, IndefiniteList)):
            raise DeserializeException(
                f"CostModels: expected a list of parameters, got {type(params).__name__}"
            )
        for param in params:
            int64(param, "CostModel parameter")
        out[language] = _COST_MODEL_VALUES(params)
    return out


@dataclass(repr=False)
class ProtocolParamUpdate(MapCBORSerializable):
    """Represents a protocol parameter update (``PParamsUpdate``).

    On the CBOR decode path each field has the domain of its Haskell type
    (``ConwayPParams StrictMaybe``, cardano-ledger-conway ``PParams.hs:644-707``):
    ``Word16``, ``Word32`` (``EpochInterval`` included), ``Word64`` (``Coin`` and
    ``CoinPerByte``), ``UnitInterval`` and ``NonNegativeInterval``. Unknown keys are
    refused, as ``invalidField`` refuses them (cardano-ledger-core
    ``Core/PParams.hs:264-289``)."""

    min_fee_a: Optional[int] = _optional_hook(word64, "min_fee_a", 0)
    """The 'a' parameter to calculate the minimum fee"""

    min_fee_b: Optional[int] = _optional_hook(word64, "min_fee_b", 1)
    """The 'b' parameter to calculate the minimum fee"""

    max_block_body_size: Optional[int] = _optional_hook(
        word32, "max_block_body_size", 2
    )
    """Maximum block body size"""

    max_transaction_size: Optional[int] = _optional_hook(
        word32, "max_transaction_size", 3
    )
    """Maximum transaction size"""

    max_block_header_size: Optional[int] = _optional_hook(
        word16, "max_block_header_size", 4
    )
    """Maximum block header size"""

    key_deposit: Optional[int] = _optional_hook(word64, "key_deposit", 5)
    """The deposit required for registering a stake key"""

    pool_deposit: Optional[int] = _optional_hook(word64, "pool_deposit", 6)
    """The deposit required for registering a stake pool"""

    maximum_epoch: Optional[int] = _optional_hook(word32, "maximum_epoch", 7)
    """Maximum epoch interval (uint32)"""

    n_opt: Optional[int] = _optional_hook(word16, "n_opt", 8)
    """Desired number of stake pools"""

    pool_pledge_influence: Optional[Fraction] = field(
        default=None,
        metadata={
            "key": 9,
            "optional": True,
            "object_hook": _ratio(non_negative_interval, "pool_pledge_influence"),
        },
    )
    """Pool pledge influence as a nonnegative interval (numerator, denominator)"""

    expansion_rate: Optional[Fraction] = field(
        default=None,
        metadata={
            "key": 10,
            "optional": True,
            "object_hook": _ratio(unit_interval, "expansion_rate"),
        },
    )
    """Monetary expansion rate as a unit interval (numerator, denominator)"""

    treasury_growth_rate: Optional[Fraction] = field(
        default=None,
        metadata={
            "key": 11,
            "optional": True,
            "object_hook": _ratio(unit_interval, "treasury_growth_rate"),
        },
    )
    """Treasury growth rate as a unit interval (numerator, denominator)"""

    min_pool_cost: Optional[int] = _optional_hook(word64, "min_pool_cost", 16)
    """Minimum pool cost"""

    ada_per_utxo_byte: Optional[int] = _optional_hook(word64, "ada_per_utxo_byte", 17)
    """Ada per UTxO byte"""

    cost_models: Optional[Dict[int, List[int]]] = field(
        default=None,
        metadata={"key": 18, "optional": True, "object_hook": _decode_cost_models},
    )
    """Cost models for script languages: language (0 = PlutusV1, 1 = PlutusV2,
    2 = PlutusV3, ...) to its list of parameters."""

    execution_costs: Optional[ExUnitPrices] = field(
        default=None, metadata={"key": 19, "optional": True}
    )
    """Execution costs (prices) for ex units"""

    max_tx_ex_units: Optional[ExecutionUnits] = field(
        default=None, metadata={"key": 20, "optional": True}
    )
    """Maximum execution units per transaction"""

    max_block_ex_units: Optional[ExecutionUnits] = field(
        default=None, metadata={"key": 21, "optional": True}
    )
    """Maximum execution units per block"""

    max_value_size: Optional[int] = _optional_hook(word32, "max_value_size", 22)
    """Maximum value size"""

    collateral_percentage: Optional[int] = _optional_hook(
        word16, "collateral_percentage", 23
    )
    """Collateral percentage"""

    max_collateral_inputs: Optional[int] = _optional_hook(
        word16, "max_collateral_inputs", 24
    )
    """Maximum number of collateral inputs"""

    pool_voting_thresholds: Optional[PoolVotingThresholds] = field(
        default=None, metadata={"key": 25, "optional": True}
    )
    """Pool voting thresholds"""

    drep_voting_thresholds: Optional[DRepVotingThresholds] = field(
        default=None, metadata={"key": 26, "optional": True}
    )
    """DRep voting thresholds"""

    min_committee_size: Optional[int] = _optional_hook(word16, "min_committee_size", 27)
    """Minimum committee size"""

    committee_term_limit: Optional[int] = _optional_hook(
        word32, "committee_term_limit", 28
    )
    """Committee term limit in epochs (uint32)"""

    governance_action_validity_period: Optional[int] = _optional_hook(
        word32, "governance_action_validity_period", 29
    )
    """Governance action validity period in epochs (uint32)"""

    governance_action_deposit: Optional[int] = _optional_hook(
        word64, "governance_action_deposit", 30
    )
    """Deposit required for governance actions"""

    drep_deposit: Optional[int] = _optional_hook(word64, "drep_deposit", 31)
    """Deposit required for DRep registration"""

    drep_inactivity_period: Optional[int] = _optional_hook(
        word32, "drep_inactivity_period", 32
    )
    """DRep inactivity period in epochs (uint32)"""

    min_fee_ref_script_cost: Optional[Fraction] = field(
        default=None,
        metadata={
            "key": 33,
            "optional": True,
            "object_hook": _ratio(non_negative_interval, "min_fee_ref_script_cost"),
        },
    )
    """Minimum fee for reference scripts as a nonnegative interval (numerator, denominator)"""


@dataclass(repr=False)
class ParameterChangeAction(CodedSerializable):
    """Represents a governance action to change protocol parameters."""

    _HASKELL_SUM = "GovAction"

    _CODE: int = field(init=False, default=0)
    gov_action_id: Optional[GovActionId]
    """Optional reference to a previous governance action"""

    protocol_param_update: ProtocolParamUpdate
    """Dictionary containing the protocol parameters to be updated"""

    policy_hash: Optional[PolicyHash]
    """Optional policy hash associated with this parameter change"""


# The highest major version a hard fork proposal may name: ``decodeProtVer``
# (cardano-ledger-core ``BaseTypes.hs:250-262``) allows up to ``succVersion
# (ProtVerHigh era)``, and ``ProtVerHigh ConwayEra = 11`` (cardano-ledger-core
# ``Internal/Definition/Era.hs:133``). Whether the version can follow the current one
# (``pvCanFollow``) is a ledger rule, not a decoding check.
MAX_HARD_FORK_MAJOR_VERSION = 12


@dataclass(repr=False, eq=False)
class ProtocolVersion(ArrayCBORSerializable):
    """A protocol version ``[major, minor]`` (``ProtVer``, cardano-ledger-core
    ``BaseTypes.hs:212-245``): ``major`` is a ``Version`` (a ``Word32`` in
    ``[0, 13]``) and ``minor`` a ``Word32``.

    It compares equal to the tuple ``(major, minor)`` and unpacks like one.
    """

    # ``deriving DecCBOR via CBORGroup ProtVer``: ``decodeRecordNamed "CBORGroup"``
    # (cardano-ledger-binary ``Group.hs:27-35``).
    _HASKELL_DECODER = (RECORD, "CBORGroup")

    major: int = field(metadata={"object_hook": word_hook(word32, "ProtVer major")})
    minor: int = field(metadata={"object_hook": word_hook(word32, "ProtVer minor")})

    def __post_init__(self):
        for name, value in (("major", self.major), ("minor", self.minor)):
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or not 0 <= value <= 0xFFFFFFFF
            ):
                raise ValueError(
                    f"Protocol version {name} must be an integer in [0, 2^32 - 1]"
                )

    def __iter__(self):
        return iter((self.major, self.minor))

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return (self.major, self.minor)[index]

    def __eq__(self, other):
        if isinstance(other, ProtocolVersion):
            return (self.major, self.minor) == (other.major, other.minor)
        if isinstance(other, (tuple, list)):
            return (self.major, self.minor) == tuple(other)
        return NotImplemented

    def __hash__(self):
        return hash((self.major, self.minor))

    def __repr__(self):
        return f"ProtocolVersion({self.major}, {self.minor})"


def _decode_hard_fork_version(value: Any) -> ProtocolVersion:
    version = ProtocolVersion.from_primitive(value)
    if version.major > MAX_HARD_FORK_MAJOR_VERSION:
        raise DeserializeException(
            f"Protocol version {version.major} exceeds the maximum expected version "
            f"of {MAX_HARD_FORK_MAJOR_VERSION}"
        )
    return version


@dataclass(repr=False)
class HardForkInitiationAction(CodedSerializable):
    """Represents a governance action to initiate a hard fork."""

    _HASKELL_SUM = "GovAction"

    _CODE: int = field(init=False, default=1)
    gov_action_id: Optional[GovActionId]
    """Optional reference to a previous governance action"""

    protocol_version: ProtocolVersion = field(
        metadata={"object_hook": _decode_hard_fork_version}
    )
    """The target protocol version ``(major, minor)``. A tuple is accepted and
    converted."""

    def __post_init__(self):
        if not isinstance(self.protocol_version, ProtocolVersion):
            major, minor = self.protocol_version
            self.protocol_version = ProtocolVersion(major, minor)
        if self.protocol_version.major > MAX_HARD_FORK_MAJOR_VERSION:
            raise ValueError(
                f"Major protocol version must be at most {MAX_HARD_FORK_MAJOR_VERSION}"
            )


class TreasuryWithdrawal(DictCBORSerializable):
    """Represents a treasury withdrawal amount and destination."""

    KEY_TYPE = bytes

    VALUE_TYPE = int


def _decode_treasury_withdrawals(value: Any) -> TreasuryWithdrawal:
    # ``Map AccountAddress Coin``: strict account addresses and ``Word64`` amounts,
    # decoded in the map's order before the map is built.
    for account, amount in value.items() if hasattr(value, "items") else ():
        reward_account(account)
        word64(amount, "TreasuryWithdrawals amount")
    return TreasuryWithdrawal.from_primitive(value)


@dataclass(repr=False)
class TreasuryWithdrawalsAction(CodedSerializable):
    """Represents a governance action to withdraw funds from the treasury."""

    _HASKELL_SUM = "GovAction"

    _CODE: int = field(init=False, default=2)
    withdrawals: TreasuryWithdrawal = field(
        metadata={"object_hook": _decode_treasury_withdrawals}
    )
    """The withdrawal amounts and their destinations"""

    policy_hash: Optional[PolicyHash]
    """Optional policy hash associated with these withdrawals"""


@dataclass(repr=False)
class NoConfidence(CodedSerializable):
    """Represents a governance action expressing no confidence."""

    _HASKELL_SUM = "GovAction"

    _CODE: int = field(init=False, default=3)
    gov_action_id: Optional[GovActionId]
    """Optional reference to a previous governance action"""


class CommitteeColdCredentialEpochMap(DictCBORSerializable):
    """Represents a mapping of committee members to their expiration epochs."""

    KEY_TYPE = CommitteeColdCredential
    VALUE_TYPE = int


def _decode_committee_expiration(value: Any) -> CommitteeColdCredentialEpochMap:
    # ``Map (Credential ColdCommitteeRole) EpochNo``: ``EpochNo`` is a ``Word64``.
    expiration = CommitteeColdCredentialEpochMap.from_primitive(value)
    for epoch in expiration.values():
        word64(epoch, "Committee expiration EpochNo")
    return expiration


_ColdCredentials = OrderedSet[CommitteeColdCredential]


@dataclass(repr=False)
class UpdateCommittee(CodedSerializable):
    """Represents a governance action to update the constitutional committee.

    Decoded as Haskell's ``UpdateCommittee`` (cardano-ledger-conway
    ``Governance/Procedures.hs:935-955``): the members to remove are a ``Set``
    (``decodeSet``), the members to add a map to their expiry epoch and the quorum a
    ``UnitInterval``.
    """

    _HASKELL_SUM = "GovAction"

    _CODE: int = field(init=False, default=4)
    gov_action_id: Optional[GovActionId]
    """Optional reference to a previous governance action"""

    committee_cold_credentials: OrderedSet[CommitteeColdCredential] = field(
        metadata={
            "object_hook": set_field_hook(
                "UpdateCommittee: members to remove", _ColdCredentials, SET
            )
        }
    )
    """Set of cold credentials for committee members"""

    committee_expiration: CommitteeColdCredentialEpochMap = field(
        metadata={"object_hook": _decode_committee_expiration}
    )
    """Mapping of committee members to their expiration epochs"""

    quorum: Fraction = field(
        metadata={"object_hook": _ratio(unit_interval, "UpdateCommittee quorum")}
    )  # unit_interval
    """The quorum threshold as a unit interval (numerator, denominator)"""


@dataclass(repr=False, eq=False)
class Constitution(ArrayCBORSerializable):
    """A constitution: an anchor and an optional guardrails script hash
    (``Constitution``, cardano-ledger-conway ``Governance/Procedures.hs:883-929``,
    decoded as ``RecD Constitution <! From <! D (decodeNullStrictMaybe decCBOR)``).

    It compares equal to the tuple ``(anchor, script_hash)`` and unpacks like one.
    """

    # Below protocol version 12: ``decode (RecD Constitution ..)``
    # (``Governance/Procedures.hs:1044-1056``), a definite array of exactly two.
    _HASKELL_DECODER = (RECD, "")

    anchor: Anchor
    """The constitution's anchor"""

    script_hash: Optional[ScriptHash] = None
    """The guardrails script hash, if any"""

    def __iter__(self):
        return iter((self.anchor, self.script_hash))

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return (self.anchor, self.script_hash)[index]

    def __eq__(self, other):
        if isinstance(other, Constitution):
            return (self.anchor, self.script_hash) == (other.anchor, other.script_hash)
        if isinstance(other, (tuple, list)):
            return (self.anchor, self.script_hash) == tuple(other)
        return NotImplemented

    def __hash__(self):
        return hash((self.anchor.url, self.anchor.data_hash, self.script_hash))


@dataclass(repr=False)
class NewConstitution(CodedSerializable):
    """Represents a governance action to establish a new constitution."""

    _HASKELL_SUM = "GovAction"

    _CODE: int = field(init=False, default=5)
    gov_action_id: Optional[GovActionId]
    """Optional reference to a previous governance action"""

    constitution: Constitution
    """The new constitution. A tuple ``(anchor, script_hash)`` is accepted and
    converted."""

    def __post_init__(self):
        if not isinstance(self.constitution, Constitution):
            anchor, script_hash = self.constitution
            self.constitution = Constitution(anchor, script_hash)


@dataclass(repr=False)
class InfoAction(CodedSerializable):
    """Represents an informational governance action with no direct effect."""

    _HASKELL_SUM = "GovAction"

    _CODE: int = field(init=False, default=6)


@dataclass(repr=False)
class VotingProcedure(ArrayCBORSerializable):
    """Represents a voting procedure for governance actions.

    This defines how voting is conducted for a specific governance action.
    """

    vote: Vote
    """The vote cast (YES, NO, or ABSTAIN)"""

    anchor: Optional[Anchor]
    """Optional metadata associated with this vote"""

    @classmethod
    @limit_primitive_type(list, tuple, IndefiniteList)
    def from_primitive(
        cls: Type[VotingProcedure], values: Union[list, tuple, IndefiniteList]
    ) -> VotingProcedure:
        if decoding_cbor():
            # Below protocol version 12: ``decode (RecD VotingProcedure ..)``
            # (``Governance/Procedures.hs:495-506``), a definite array of exactly two.
            recd(values, 2)
        else:
            check_arity("VotingProcedure", values, 2)
        return cls(
            vote=Vote(check_tag("Vote", values[0])),
            anchor=Anchor.from_primitive(values[1]) if values[1] is not None else None,
        )

    def to_shallow_primitive(self) -> Primitive:
        return [self.vote.value, self.anchor]


@unique
class VoterType(Enum):
    """Represents the possible types of voters in the governance system."""

    COMMITTEE_HOT = "committee_hot"
    DREP = "drep"
    STAKING_POOL = "staking_pool"


# The Voter CBOR tag (Conway ``Procedures.hs``): 0/1 a committee hot key/script, 2/3 a
# DRep key/script, 4 a stake pool.
_VOTER_TYPES = (
    VoterType.COMMITTEE_HOT,
    VoterType.COMMITTEE_HOT,
    VoterType.DREP,
    VoterType.DREP,
    VoterType.STAKING_POOL,
)
_VOTER_HASH_TYPES = (
    VerificationKeyHash,
    ScriptHash,
    VerificationKeyHash,
    ScriptHash,
    VerificationKeyHash,
)
# ``data Voter = CommitteeVoter (Credential ..) | DRepVoter (Credential ..) |
# StakePoolVoter (KeyHash ..)`` deriving Ord. Inside each constructor, a script
# credential sorts before a key credential: (constructor, credential rank) per tag.
_VOTER_ORD = ((0, 1), (0, 0), (1, 1), (1, 0), (2, 1))


class Voter(ImmutableValue, ArrayCBORSerializable):
    """Represents a voter in the governance system.

    Voters can be committee members, DReps, or stake pool operators.

    Immutable and slotted. The hash is kept as exact ``bytes``; ``credential``
    returns a typed hash, a new but equal object on every read.
    """

    __slots__ = ("_CODE", "_raw")

    _CODE: int
    """The CBOR tag: 0-4, see ``_VOTER_TYPES``."""

    _raw: bytes
    """The hash, as exact bytes."""

    credential: Union[VerificationKeyHash, ScriptHash]
    """The credential identifying the voter"""

    voter_type: VoterType
    """The type of voter (COMMITTEE_HOT, DREP, or STAKING_POOL)"""

    def __init__(
        self,
        credential: Union[VerificationKeyHash, ScriptHash],
        voter_type: VoterType,
    ):
        # As for credentials, the hash's Python type is the constructor; raw bytes
        # name neither and are refused.
        is_key = isinstance(credential, VerificationKeyHash)
        if not is_key and not isinstance(credential, ScriptHash):
            raise TypeError(
                "A voter takes a VerificationKeyHash or a ScriptHash, got "
                f"{type(credential).__name__}"
            )
        if voter_type == VoterType.COMMITTEE_HOT:
            code = 0 if is_key else 1
        elif voter_type == VoterType.DREP:
            code = 2 if is_key else 3
        elif voter_type == VoterType.STAKING_POOL:
            if not is_key:
                raise ValueError("Staking pool voter must use key hash credential")
            code = 4
        else:
            raise ValueError("Invalid voter_type")
        _set(self, "_CODE", code)
        _set(self, "_raw", _hash_bytes(_VOTER_HASH_TYPES[code], credential))

    @property  # type: ignore[no-redef]
    def credential(self) -> Union[VerificationKeyHash, ScriptHash]:
        if self._CODE in (1, 3):
            return _typed_hash(ScriptHash, self._raw)
        return _typed_hash(VerificationKeyHash, self._raw)

    @property  # type: ignore[no-redef]
    def voter_type(self) -> VoterType:
        return _VOTER_TYPES[self._CODE]

    def __reduce__(self):
        return (self.__class__, (self.credential, self.voter_type))

    def __repr__(self):
        return pformat(
            {
                "_CODE": self._CODE,
                "credential": self.credential,
                "voter_type": self.voter_type,
            },
            indent=2,
        )

    def to_shallow_primitive(self) -> Primitive:
        return self._CODE, self._raw

    @classmethod
    @limit_primitive_type(list, tuple, IndefiniteList)
    def from_primitive(
        cls: Type[Voter], values: Union[list, tuple, IndefiniteList]
    ) -> Voter:
        # ``decodeRecordSum "Voter"`` (``Governance/Procedures.hs:384-392``): a
        # definite or an indefinite array; the tag, the hash, then the size.
        if not values:
            raise DeserializeException("Size mismatch when decoding Voter: empty array")
        code = check_tag("Voter", values[0])
        if code == 5 and decoding_cbor():
            raise DeserializeException(
                "Script objects are not allowed for StakePool votes"
            )
        if not 0 <= code <= 4:
            if decoding_cbor():
                raise invalid_key("Voter", code)
            raise DeserializeException(f"Invalid Voter type {code}")
        if len(values) < 2:
            size_mismatch(SUM, "Voter", values, 2)
        raw = _hash_bytes_from_primitive(_VOTER_HASH_TYPES[code], values[1])
        size_mismatch(SUM, "Voter", values, 2)
        obj = object.__new__(cls)
        _set(obj, "_CODE", code)
        _set(obj, "_raw", raw)
        return obj

    def __eq__(self, other):
        if not isinstance(other, Voter):
            return NotImplemented
        return self._CODE == other._CODE and self._raw == other._raw

    def __hash__(self):
        return hash((self._CODE, self._raw))

    def _haskell_ord_key(self):
        group, credential_rank = _VOTER_ORD[self._CODE]
        return (group, credential_rank, self._raw)

    def __lt__(self, other):
        if not isinstance(other, Voter):
            return NotImplemented
        return self._haskell_ord_key() < other._haskell_ord_key()

    def __le__(self, other):
        if not isinstance(other, Voter):
            return NotImplemented
        return self._haskell_ord_key() <= other._haskell_ord_key()

    def __gt__(self, other):
        if not isinstance(other, Voter):
            return NotImplemented
        return self._haskell_ord_key() > other._haskell_ord_key()

    def __ge__(self, other):
        if not isinstance(other, Voter):
            return NotImplemented
        return self._haskell_ord_key() >= other._haskell_ord_key()


class GovActionIdToVotingProcedure(DictCBORSerializable):
    """Represents a mapping of governance action IDs to their voting procedures."""

    KEY_TYPE = GovActionId
    VALUE_TYPE = VotingProcedure


class VotingProcedures(DictCBORSerializable):
    """Represents a mapping of voters to their voting procedures."""

    KEY_TYPE = Voter
    VALUE_TYPE = GovActionIdToVotingProcedure


GovAction = Union[
    ParameterChangeAction,
    HardForkInitiationAction,
    TreasuryWithdrawalsAction,
    NoConfidence,
    UpdateCommittee,
    NewConstitution,
    InfoAction,
]


_GOV_ACTIONS: Dict[int, Type[CodedSerializable]] = {
    0: ParameterChangeAction,
    1: HardForkInitiationAction,
    2: TreasuryWithdrawalsAction,
    3: NoConfidence,
    4: UpdateCommittee,
    5: NewConstitution,
    6: InfoAction,
}
_GOV_ACTION_PLAN = _lazy_field_handler(GovAction)  # type: ignore[arg-type]


def _decode_gov_action(value: Any) -> Any:
    """A governance action, chosen by its tag (``Summands "GovAction"``,
    cardano-ledger-conway ``Governance/Procedures.hs:935-955``), so that the error of
    the one matching action is the one reported."""
    if not decoding_cbor():
        return _GOV_ACTION_PLAN(value)
    if not isinstance(value, (list, tuple, IndefiniteList)) or not value:
        raise DeserializeException(f"GovAction: expected a tagged array, got {value!r}")
    action = _GOV_ACTIONS.get(check_tag("GovAction", value[0]))
    if action is None:
        raise invalid_key("(GovAction ConwayEra)", value[0])
    return action.from_primitive(value)


def _decode_proposal_reward_account(value: Any) -> bytes:
    # ``pProcReturnAddr :: AccountAddress`` (``fromCborAccountAddress``).
    reward_account(value)
    if not isinstance(value, bytes):
        raise DeserializeException(
            f"ProposalProcedure return account: expected bytes, got "
            f"{type(value).__name__}"
        )
    return value


@dataclass(repr=False)
class ProposalProcedure(ArrayCBORSerializable):
    """Represents a proposal procedure for governance actions."""

    # Below protocol version 12: ``decode (RecD ProposalProcedure ..)``
    # (``Governance/Procedures.hs:567-582``), a definite array of exactly four.
    _HASKELL_DECODER = (RECD, "")

    deposit: int = field(metadata={"object_hook": word_hook(word64, "Deposit")})
    """The deposit required to submit a proposal"""

    reward_account: bytes = field(
        metadata={"object_hook": _decode_proposal_reward_account}
    )
    """The reward account for the proposal"""

    gov_action: GovAction = field(metadata={"object_hook": _decode_gov_action})
    """The governance actions to be proposed"""

    anchor: Anchor
    """The metadata anchor for the proposal"""
