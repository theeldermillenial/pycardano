from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, unique
from typing import (
    Any,
    ClassVar,
    Dict,
    FrozenSet,
    Optional,
    Tuple,
    Type,
    TypeVar,
    Union,
)

from pprintpp import pformat

from pycardano._cborg import (
    cborg_hash,
    cborg_integer,
    cborg_word,
    check_cborg_integer,
    expect_list,
    indefinite_bytes,
    map_pairs,
)
from pycardano._immutable import ImmutableValue, _set
from pycardano._strict import (
    RECORD,
    SUM,
    check_arity,
    check_tag,
    decoding_cbor,
    decoding_protocol_version,
    era_name,
    invalid_key,
    recd,
    size_mismatch,
    url,
    word64,
    word_hook,
)
from pycardano.crypto.bech32 import bech32_decode, convertbits, encode
from pycardano.exception import (
    DecodingException,
    DeserializeException,
    SerializeException,
)
from pycardano.hash import (
    CIP129_PAYLOAD_SIZE,
    VERIFICATION_KEY_HASH_SIZE,
    VRF_KEY_HASH_SIZE,
    AnchorDataHash,
    PoolKeyHash,
    ScriptHash,
    VerificationKeyHash,
    VrfKeyHash,
    _hash_bytes,
    _hash_bytes_from_primitive,
    _typed_hash,
)
from pycardano.serialization import (
    ArrayCBORSerializable,
    CBORSpans,
    CodedSerializable,
    IndefiniteList,
    _cbor_head,
    limit_primitive_type,
)

__all__ = [
    "Certificate",
    "StakeCredential",
    "StakeRegistration",
    "StakeDeregistration",
    "StakeDelegation",
    "PoolRegistration",
    "PoolRetirement",
    "StakeRegistrationConway",
    "StakeDeregistrationConway",
    "VoteDelegation",
    "StakeAndVoteDelegation",
    "StakeRegistrationAndDelegation",
    "StakeRegistrationAndVoteDelegation",
    "StakeRegistrationAndDelegationAndVoteDelegation",
    "DRep",
    "DRepKind",
    "AuthCommitteeHotCertificate",
    "ResignCommitteeColdCertificate",
    "Anchor",
    "DRepCredential",
    "RegDRepCert",
    "UnregDRepCertificate",
    "UpdateDRepCertificate",
    "GovernanceCredential",
    "GovernanceKeyType",
    "GenesisKeyDelegation",
    "MIRPot",
    "MoveInstantaneousRewards",
    "MoveInstantaneousRewardsCert",
]

from pycardano.pool_params import PoolParams

unit_interval = Tuple[int, int]


def _decode_anchor_url(value):
    url(value, "Anchor url")
    if not isinstance(value, str):
        raise DeserializeException(
            f"Anchor url: expected a text string, got {type(value).__name__}"
        )
    return value


@dataclass(repr=False, init=False, slots=True)
class Anchor(ImmutableValue, ArrayCBORSerializable):
    """Represents an anchor in the Cardano blockchain that contains a URL and associated data hash.

    Anchors are used to provide additional metadata or reference external resources in certificates.

    Immutable and slotted (cardano-ledger-core ``BaseTypes.hs``: ``Anchor`` is a
    strict record). It compares by value and, as before, is not hashable.
    """

    url: str = field(metadata={"object_hook": _decode_anchor_url})
    """The URL pointing to the anchor's resource location. On the CBOR decode path
    it is a ``Url``: text of at most 128 bytes, 64 before protocol version 9
    (cardano-ledger-core ``BaseTypes.hs:679-686,1003-1012``)."""

    data_hash: AnchorDataHash
    """The hash of the data associated with this anchor"""

    def __init__(self, url: str, data_hash: AnchorDataHash):
        _set(self, "url", url)
        _set(self, "data_hash", data_hash)

    def __reduce__(self):
        return (self.__class__, (self.url, self.data_hash))

    @classmethod
    @limit_primitive_type(list, tuple, IndefiniteList)
    def from_primitive(
        cls: Type[Anchor], values: Union[list, tuple, IndefiniteList]
    ) -> Anchor:
        if decoding_cbor():
            # Below protocol version 12 ``Anchor`` is ``decode (RecD Anchor <! From
            # <! From)`` (cardano-ledger-core ``BaseTypes.hs:1003-1012``): a definite
            # array of exactly two, checked before the fields.
            recd(values, 2)
        elif len(values) > 2:
            # The lenient Python path would keep extra elements as ``unknown_fieldN``
            # attributes, which an immutable, slotted class cannot hold.
            check_arity("Anchor", values, 2)
        # An explicit base call: ``@dataclass(slots=True)`` rebuilds the class, so a
        # zero-argument ``super()`` here would name the class it replaced.
        return ArrayCBORSerializable.from_primitive.__func__(cls, values)

    def __repr__(self):
        return pformat({"url": self.url, "data_hash": self.data_hash}, indent=2)


# ``data Credential (kr :: KeyRole) = ScriptHashObj !ScriptHash | KeyHashObj
# !(KeyHash kr)`` (cardano-ledger-core ``Credential.hs:98-101``). The CBOR tag is 0 for
# a key hash and 1 for a script hash (``Credential.hs:322-339``).
_KEY_HASH_CODE = 0
_SCRIPT_HASH_CODE = 1


def _credential_parts(credential: Any) -> Tuple[int, bytes]:
    """The CBOR tag and the exact hash bytes of a credential's hash.

    The Python type of the hash is the constructor: a ``VerificationKeyHash`` (a
    ``PoolKeyHash`` included) makes a ``KeyHashObj``, a ``ScriptHash`` (a ``PolicyId``
    included) a ``ScriptHashObj``. Raw bytes name neither, and a hash now equals its
    raw bytes, so taking them as a script hash would build a credential that silently
    never equals the key credential meant. They are refused, as the class's type
    check refused them on encoding before."""
    if isinstance(credential, VerificationKeyHash):
        return _KEY_HASH_CODE, bytes(credential)
    if isinstance(credential, ScriptHash):
        return _SCRIPT_HASH_CODE, bytes(credential)
    raise TypeError(
        "A credential takes a VerificationKeyHash or a ScriptHash, got "
        f"{type(credential).__name__}"
    )


def _decode_credential_parts(name: str, values: Any) -> Tuple[int, bytes]:
    # ``Summands "Credential"`` (cardano-ledger-core ``Credential.hs:327-344``), that
    # is ``decodeRecordSum``: [0, keyhash] or [1, scripthash], a definite or an
    # indefinite array; the tag, then the hash, then the size.
    if not values:
        size_mismatch(SUM, name, values, 2)
    code = check_tag(name, values[0])
    if code != _KEY_HASH_CODE and code != _SCRIPT_HASH_CODE:
        raise DeserializeException(f"Invalid StakeCredential type {values[0]}")
    if len(values) < 2:
        size_mismatch(SUM, name, values, 2)
    raw = _hash_bytes_from_primitive(
        VerificationKeyHash if code == _KEY_HASH_CODE else ScriptHash, values[1]
    )
    size_mismatch(SUM, name, values, 2)
    return code, raw


class StakeCredential(ImmutableValue, ArrayCBORSerializable):
    """A credential: ``data Credential (kr :: KeyRole) = ScriptHashObj !ScriptHash |
    KeyHashObj !(KeyHash kr)`` (cardano-ledger-core ``Credential.hs:98-101``).

    A stake credential can either be a verification key hash or a script hash,
    used to identify stake rights and permissions.

    Immutable and slotted. It keeps the hash as exact ``bytes`` (``credential``
    returns a typed hash, a new but equal object on every read), so a credential
    costs no more than a tag and the bytes.

    Equality, hashing and ordering are Haskell's derived ``Eq``/``Ord``: on the
    constructor, then on the hash bytes. A key credential never equals a script
    credential with the same bytes, and every script credential sorts before every
    key credential. The key role is a phantom type in Haskell (``coerceKeyRole``,
    ``Keys/Internal.hs:84-96``, changes it without touching the value), so the role
    classes (:class:`DRepCredential`, ``CommitteeColdCredential``,
    ``CommitteeHotCredential``) compare by value with each other and with this class.
    """

    __slots__ = ("_CODE", "_raw")

    _CODE: int
    """CBOR tag: 0 for a key hash, 1 for a script hash."""

    _raw: bytes
    """The hash, as exact bytes."""

    credential: Union[VerificationKeyHash, ScriptHash]
    """The actual credential, either a verification key hash or script hash"""

    def __init__(self, credential: Union[VerificationKeyHash, ScriptHash]):
        code, raw = _credential_parts(credential)
        _set(self, "_CODE", code)
        _set(self, "_raw", raw)

    @classmethod
    def _from_raw(cls: Type[_C], code: int, raw: bytes) -> _C:
        """Build from a tag and exact, size-checked hash bytes, with no hash object."""
        obj = object.__new__(cls)
        _set(obj, "_CODE", code)
        _set(obj, "_raw", raw)
        return obj

    @property  # type: ignore[no-redef]
    def credential(self) -> Union[VerificationKeyHash, ScriptHash]:
        if self._CODE == _KEY_HASH_CODE:
            return _typed_hash(VerificationKeyHash, self._raw)
        return _typed_hash(ScriptHash, self._raw)

    def __reduce__(self):
        return (self.__class__, (self.credential,))

    @classmethod
    @limit_primitive_type(list, tuple, IndefiniteList)
    def from_primitive(cls: Type[_C], values: Union[list, tuple, IndefiniteList]) -> _C:
        if len(values) == 2:
            # The common case, decoded bytes of the right size, without the checks'
            # function calls. Anything else takes the checked path below.
            code, raw = values
            if (
                type(code) is int
                and (code == _KEY_HASH_CODE or code == _SCRIPT_HASH_CODE)
                and type(raw) is bytes
                and len(raw) == VERIFICATION_KEY_HASH_SIZE
            ):
                return cls._from_raw(code, raw)
        code, raw = _decode_credential_parts("Credential", values)
        return cls._from_raw(code, raw)

    def to_shallow_primitive(self):
        return [self._CODE, self._raw]

    def __eq__(self, other):
        if not isinstance(other, StakeCredential):
            return NotImplemented
        return self._CODE == other._CODE and self._raw == other._raw

    def __hash__(self):
        return hash(self._raw) ^ self._CODE

    def _haskell_ord_key(self):
        # ``data Credential = ScriptHashObj .. | KeyHashObj ..`` deriving Ord
        # (cardano-ledger-core Credential.hs): every script credential sorts before
        # every key credential, then by hash bytes. Map and set encodings follow
        # this order.
        return (1 - self._CODE, self._raw)

    def __lt__(self, other):
        if not isinstance(other, StakeCredential):
            return NotImplemented
        return self._haskell_ord_key() < other._haskell_ord_key()

    def __le__(self, other):
        if not isinstance(other, StakeCredential):
            return NotImplemented
        return self._haskell_ord_key() <= other._haskell_ord_key()

    def __gt__(self, other):
        if not isinstance(other, StakeCredential):
            return NotImplemented
        return self._haskell_ord_key() > other._haskell_ord_key()

    def __ge__(self, other):
        if not isinstance(other, StakeCredential):
            return NotImplemented
        return self._haskell_ord_key() >= other._haskell_ord_key()

    def __repr__(self):
        return pformat({"_CODE": self._CODE, "credential": self.credential}, indent=2)


_C = TypeVar("_C", bound=StakeCredential)


class IdFormat(Enum):
    """
    Id format definition.
    """

    CIP129 = "cip129"
    CIP105 = "cip105"


class CredentialType(Enum):
    """
    Credential type definition.
    """

    KEY_HASH = 0b0010
    """Key hash"""

    SCRIPT_HASH = 0b0011
    """Script hash"""


class GovernanceKeyType(Enum):
    """
    Governance key type definition.
    """

    CC_HOT = 0b0000
    """Committee cold hot key"""

    CC_COLD = 0b0001
    """Committee cold key"""

    DREP = 0b0010
    """DRep key"""


class GovernanceCredential(StakeCredential):
    """Represents a governance credential.

    A credential of a governance role. Equality, hashing, ordering and CBOR are
    :class:`StakeCredential`'s: Haskell's roles are phantom types, so a credential
    has the same value whatever its role. The role classes differ in their bech32
    prefix (CIP-105, CIP-129) and in their Python type.
    """

    __slots__ = ("id_format",)

    governance_key_type: ClassVar[GovernanceKeyType]
    """Governance key type (a class constant of each role class)."""

    id_format: IdFormat
    """Id format: presentation only (bech32 prefix and header), so it may be changed
    after construction. It takes no part in equality, hashing or CBOR."""

    _MUTABLE: ClassVar[FrozenSet[str]] = frozenset({"id_format"})

    def __init__(
        self,
        credential: Union[VerificationKeyHash, ScriptHash],
        id_format: IdFormat = IdFormat.CIP129,
    ):
        StakeCredential.__init__(self, credential)
        _set(self, "id_format", id_format)

    @classmethod
    def _from_raw(
        cls: Type[_G], code: int, raw: bytes, id_format: IdFormat = IdFormat.CIP129
    ) -> _G:
        obj = super()._from_raw(code, raw)
        _set(obj, "id_format", id_format)
        return obj

    def __reduce__(self):
        return (self.__class__, (self.credential, self.id_format))

    def __repr__(self):
        return f"{self.encode()}"

    def __bytes__(self):
        if self.id_format == IdFormat.CIP129:
            return self._compute_header_byte() + self._raw
        else:
            return self._raw

    @property
    def credential_type(self) -> CredentialType:
        """Credential type."""
        if self._CODE == _KEY_HASH_CODE:
            return CredentialType.KEY_HASH
        else:
            return CredentialType.SCRIPT_HASH

    def _compute_header_byte(self) -> bytes:
        """Compute the header byte."""
        return (
            self.governance_key_type.value << 4 | self.credential_type.value
        ).to_bytes(1, byteorder="big")

    def _compute_hrp(self, id_format: IdFormat = IdFormat.CIP129) -> str:
        """Compute human-readable prefix for bech32 encoder.

        Based on
        `miscellaneous section <https://github.com/cardano-foundation/CIPs/tree/master/CIP-0005#miscellaneous>`_
        in CIP-5.
        """
        prefix = ""
        if self.governance_key_type == GovernanceKeyType.CC_HOT:
            prefix = "cc_hot"
        elif self.governance_key_type == GovernanceKeyType.CC_COLD:
            prefix = "cc_cold"
        elif self.governance_key_type == GovernanceKeyType.DREP:
            prefix = "drep"

        suffix = "" if self._CODE == _KEY_HASH_CODE else "_script"

        return prefix + suffix if id_format == IdFormat.CIP105 else prefix

    def encode(self) -> str:
        """Encode the governance credential in Bech32 format.

        More info about Bech32 `here <https://github.com/bitcoin/bips/blob/master/bip-0173.mediawiki#Bech32>`_.

        Returns:
            str: Encoded governance credential in Bech32 format.
        """
        data = bytes(self)
        return encode(self._compute_hrp(self.id_format), data)

    @classmethod
    def decode(cls: Type[GovernanceCredential], data: str) -> GovernanceCredential:
        """Decode a bech32 string into a governance credential object.

        Args:
            data (str): Bech32-encoded string.

        Returns:
            GovernanceCredential: Decoded governance credential.

        Raises:
            DecodingException: When the input string is not a valid governance credential.
        """
        hrp, checksum, _ = bech32_decode(data)
        value = bytes(convertbits(checksum, 5, 8, False))
        if len(value) == VERIFICATION_KEY_HASH_SIZE:
            # CIP-105
            if "script" in hrp:
                return cls(credential=ScriptHash(value))
            else:
                return cls(credential=VerificationKeyHash(value))
        elif len(value) == CIP129_PAYLOAD_SIZE:
            header = value[0]
            payload = value[1:]

            key_type = GovernanceKeyType((header & 0xF0) >> 4)
            credential_type = CredentialType(header & 0x0F)

            if key_type != cls.governance_key_type:
                raise DecodingException(f"Invalid key type: {key_type}")

            if credential_type == CredentialType.KEY_HASH:
                return cls(credential=VerificationKeyHash(payload))
            elif credential_type == CredentialType.SCRIPT_HASH:
                return cls(credential=ScriptHash(payload))
            else:
                raise DecodingException(f"Invalid credential type: {credential_type}")
        else:
            raise DecodingException(f"Invalid data length: {len(value)}")


_G = TypeVar("_G", bound=GovernanceCredential)


class DRepCredential(GovernanceCredential):
    """Represents a Delegate Representative (DRep) credential.

    This credential type is specifically used for DReps in the governance system,
    inheriting from GovernanceCredential.
    """

    __slots__ = ()

    governance_key_type: ClassVar[GovernanceKeyType] = GovernanceKeyType.DREP


@unique
class DRepKind(Enum):
    """Enumerates the different types of Delegate Representatives (DReps).

    Defines the possible kinds of DReps in the Cardano governance system:
    - VERIFICATION_KEY_HASH: A DRep identified by a verification key hash
    - SCRIPT_HASH: A DRep identified by a script hash
    - ALWAYS_ABSTAIN: A special DRep that always abstains from voting
    - ALWAYS_NO_CONFIDENCE: A special DRep that always votes no confidence
    """

    VERIFICATION_KEY_HASH = 0
    SCRIPT_HASH = 1
    ALWAYS_ABSTAIN = 2
    ALWAYS_NO_CONFIDENCE = 3


# One shared ``(kind, id_format)`` pair per combination, so that a DRep keeps both in
# a single slot.
_DREP_META = {(k, f): (k, f) for k in DRepKind for f in IdFormat}


class DRep(ImmutableValue, ArrayCBORSerializable):
    """Represents a Delegate Representative (DRep) in the Cardano governance system.

    ``data DRep = DRepKeyHash !(KeyHash DRepRole) | DRepScriptHash !ScriptHash |
    DRepAlwaysAbstain | DRepAlwaysNoConfidence`` (cardano-ledger-core
    ``DRep.hs:67-72``).

    Immutable (except the presentation-only ``id_format``) and slotted. The hash is
    kept as exact ``bytes``; ``credential`` returns a typed hash, a new but equal
    object on every read. Equality, hashing and ordering are Haskell's derived ones:
    on the constructor (the :class:`DRepKind` value), then on the hash bytes.
    """

    __slots__ = ("_meta", "_raw")

    _meta: Tuple[DRepKind, IdFormat]
    """The kind and the id format, as one shared pair (``_DREP_META``)."""

    _raw: Optional[bytes]
    """The hash, as exact bytes, or ``None`` for the two kinds without one."""

    kind: DRepKind
    """The type of DRep (verification key, script hash, always abstain, or always no confidence)"""

    credential: Optional[Union[VerificationKeyHash, ScriptHash]]
    """The credential associated with this DRep, if applicable"""

    id_format: IdFormat
    """Id format: presentation only, so it may be changed after construction."""

    _MUTABLE: ClassVar[FrozenSet[str]] = frozenset({"id_format"})

    def __init__(
        self,
        kind: DRepKind,
        credential: Optional[Union[VerificationKeyHash, ScriptHash]] = None,
        id_format: IdFormat = IdFormat.CIP129,
    ):
        _set(self, "_meta", _DREP_META.get((kind, id_format)) or (kind, id_format))
        if credential is None:
            _set(self, "_raw", None)
        else:
            _set(
                self,
                "_raw",
                _hash_bytes(
                    (
                        VerificationKeyHash
                        if kind is DRepKind.VERIFICATION_KEY_HASH
                        else ScriptHash
                    ),
                    credential,
                ),
            )

    @classmethod
    def _from_raw(cls: Type[DRep], kind: DRepKind, raw: Optional[bytes]) -> DRep:
        obj = object.__new__(cls)
        _set(obj, "_meta", _DREP_META[(kind, IdFormat.CIP129)])
        _set(obj, "_raw", raw)
        return obj

    @property  # type: ignore[no-redef]
    def kind(self) -> DRepKind:
        return self._meta[0]

    @property  # type: ignore[no-redef]
    def id_format(self) -> IdFormat:
        return self._meta[1]

    @id_format.setter
    def id_format(self, id_format: IdFormat) -> None:
        kind = self._meta[0]
        _set(self, "_meta", _DREP_META.get((kind, id_format)) or (kind, id_format))

    @property  # type: ignore[no-redef]
    def credential(self) -> Optional[Union[VerificationKeyHash, ScriptHash]]:
        raw = self._raw
        if raw is None:
            return None
        if self._meta[0] is DRepKind.VERIFICATION_KEY_HASH:
            return _typed_hash(VerificationKeyHash, raw)
        return _typed_hash(ScriptHash, raw)

    def __reduce__(self):
        return (self.__class__, (self.kind, self.credential, self.id_format))

    def __repr__(self):
        return f"{self.encode()}"

    def __eq__(self, other):
        if not isinstance(other, DRep):
            return NotImplemented
        return self._meta[0] == other._meta[0] and self._raw == other._raw

    def __hash__(self):
        return hash((self._meta[0], self._raw))

    def _haskell_ord_key(self):
        # ``data DRep = DRepKeyHash | DRepScriptHash | DRepAlwaysAbstain |
        # DRepAlwaysNoConfidence`` deriving Ord (cardano-ledger-core DRep.hs). The
        # DRepKind values are in that constructor order.
        raw = self._raw
        return (self._meta[0].value, b"" if raw is None else raw)

    def __lt__(self, other):
        if not isinstance(other, DRep):
            return NotImplemented
        return self._haskell_ord_key() < other._haskell_ord_key()

    def __le__(self, other):
        if not isinstance(other, DRep):
            return NotImplemented
        return self._haskell_ord_key() <= other._haskell_ord_key()

    def __gt__(self, other):
        if not isinstance(other, DRep):
            return NotImplemented
        return self._haskell_ord_key() > other._haskell_ord_key()

    def __ge__(self, other):
        if not isinstance(other, DRep):
            return NotImplemented
        return self._haskell_ord_key() >= other._haskell_ord_key()

    def __bytes__(self):
        if self._raw is not None:
            drep_credential = DRepCredential(
                credential=self.credential, id_format=self.id_format
            )
            return bytes(drep_credential)
        return b""

    @classmethod
    @limit_primitive_type(list, tuple, IndefiniteList)
    def from_primitive(
        cls: Type[DRep], values: Union[list, tuple, IndefiniteList]
    ) -> DRep:
        if not values:
            raise DeserializeException("Size mismatch when decoding DRep: empty array")
        try:
            kind = DRepKind(check_tag("DRep", values[0]))
        except ValueError as e:
            if decoding_cbor():
                raise invalid_key("DRep", values[0]) from e
            raise DeserializeException(f"Invalid DRep type {values[0]}") from e

        # ``Summands "DRep"`` (cardano-ledger-core ``DRep.hs:90-110``), that is
        # ``decodeRecordSum``: [0, keyhash], [1, scripthash], [2], [3], each a
        # definite or an indefinite array; the tag, the hash, then the size.
        if kind == DRepKind.VERIFICATION_KEY_HASH or kind == DRepKind.SCRIPT_HASH:
            if len(values) < 2:
                size_mismatch(SUM, "DRep", values, 2)
            hash_type = (
                VerificationKeyHash
                if kind == DRepKind.VERIFICATION_KEY_HASH
                else ScriptHash
            )
            raw = _hash_bytes_from_primitive(hash_type, values[1])
            size_mismatch(SUM, "DRep", values, 2)
            return cls._from_raw(kind, raw)
        size_mismatch(SUM, "DRep", values, 1)
        return cls._from_raw(kind, None)

    def to_shallow_primitive(self):
        if self._raw is not None:
            return [self._meta[0].value, self._raw]
        return [self._meta[0].value]

    def encode(self) -> str:
        """Encode the DRep in Bech32 format.

        More info about Bech32 `here <https://github.com/bitcoin/bips/blob/master/bip-0173.mediawiki#Bech32>`_.

        Returns:
            str: Encoded DRep in Bech32 format.

        Examples:
            >>> vkey_bytes = bytes.fromhex("00000000000000000000000000000000000000000000000000000000")
            >>> credential = VerificationKeyHash(vkey_bytes)
            >>> print(DRep(kind=DRepKind.VERIFICATION_KEY_HASH, credential=credential).encode())
            drep1ygqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq7vlc9n
        """
        if self.kind == DRepKind.ALWAYS_ABSTAIN:
            return "drep_always_abstain"
        elif self.kind == DRepKind.ALWAYS_NO_CONFIDENCE:
            return "drep_always_no_confidence"
        elif self.credential is not None:
            drep_credential = DRepCredential(
                credential=self.credential, id_format=self.id_format
            )
            return drep_credential.encode()
        else:
            raise SerializeException("DRep credential is None")

    @classmethod
    def decode(cls: Type[DRep], data: str) -> DRep:
        """Decode a bech32 string into a DRep object.

        Args:
            data (str): Bech32-encoded string.

        Returns:
            DRep: Decoded DRep.

        Raises:
            DecodingException: When the input string is not a valid DRep.

        Examples:
            >>> credential = DRep.decode("drep1ygqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq7vlc9n")
            >>> khash = VerificationKeyHash(bytes.fromhex("00000000000000000000000000000000000000000000000000000000"))
            >>> assert credential == DRep(DRepKind.VERIFICATION_KEY_HASH, khash)
        """
        if data == "drep_always_abstain":
            return cls(kind=DRepKind.ALWAYS_ABSTAIN)
        elif data == "drep_always_no_confidence":
            return cls(kind=DRepKind.ALWAYS_NO_CONFIDENCE)
        else:
            drep_credential = DRepCredential.decode(data)
            return cls(
                kind=(
                    DRepKind.VERIFICATION_KEY_HASH
                    if isinstance(drep_credential.credential, VerificationKeyHash)
                    else DRepKind.SCRIPT_HASH
                ),
                credential=drep_credential.credential,
            )


# Certificate tags Conway introduced (``conwayTxCertDelegDecoder``, cardano-ledger-conway
# ``TxCert.hs:729-765``).
_FIRST_CONWAY_CERTIFICATE_CODE = 7

# The genesis delegation and MIR tags, which Conway refuses (``TxCert.hs:720-727``).
_RETIRED_CERTIFICATE_CODES = (5, 6)


class _TxCert(CodedSerializable):
    """A certificate: one alternative of Haskell's ``TxCert`` sum.

    ``ShelleyTxCert`` (cardano-ledger-shelley ``TxCert.hs:522-567``, Shelley to
    Babbage) and ``ConwayTxCert`` (cardano-ledger-conway ``TxCert.hs:712-765``, from
    protocol version 9) are both ``decodeRecordSum``: a definite or an indefinite
    array, the ``Word`` tag, the tag's fields, then the size. Before version 9 the
    Conway tags (7 to 18) are unknown keys.
    """

    @classmethod
    def _haskell_sum_name(cls) -> str:
        if decoding_protocol_version() >= 9:
            return "ConwayTxCert"
        return "ShelleyTxCert"

    @classmethod
    def _haskell_unknown_key(cls, code: int) -> DeserializeException:
        """The error of a tag no certificate has (or, before version 9, a Conway
        tag): ``invalidKey``, or Conway's ``fail`` for the retired tags 5 and 6
        (cardano-ledger-conway ``TxCert.hs:720-727``)."""
        if decoding_protocol_version() >= 9:
            if code == 5:
                return DeserializeException(
                    "Genesis delegation certificates are no longer supported"
                )
            if code == 6:
                return DeserializeException("MIR certificates are no longer supported")
            return invalid_key(f"(ConwayTxCert {era_name()})", code)
        return invalid_key(f"(ShelleyTxCert {era_name()})", code)

    @classmethod
    def from_primitive(cls, values):
        if (
            decoding_cbor()
            and isinstance(values, (list, tuple, IndefiniteList))
            and values
            and values[0] == cls._CODE
            and (
                # Conway's tags are unknown before version 9; the genesis delegation
                # and MIR tags fail with Conway's texts from it, before any field.
                cls._CODE >= _FIRST_CONWAY_CERTIFICATE_CODE
                if decoding_protocol_version() < 9
                else cls._CODE in _RETIRED_CERTIFICATE_CODES
            )
        ):
            raise cls._haskell_unknown_key(cls._CODE)
        return super().from_primitive(values)


@dataclass(repr=False)
class StakeRegistration(_TxCert):
    """Certificate for registering a stake credential."""

    _CODE: int = field(init=False, default=0)
    stake_credential: StakeCredential
    """The stake credential being registered"""


@dataclass(repr=False)
class StakeDeregistration(_TxCert):
    """Certificate for deregistering a stake credential."""

    _CODE: int = field(init=False, default=1)
    stake_credential: StakeCredential
    """The stake credential being deregistered"""


@dataclass(repr=False)
class StakeDelegation(_TxCert):
    """Certificate for delegating stake to a stake pool."""

    _CODE: int = field(init=False, default=2)
    stake_credential: StakeCredential
    """The stake credential being delegated"""

    pool_keyhash: PoolKeyHash
    """The hash of the pool's key to delegate to"""


@dataclass(repr=False)
class PoolRegistration(_TxCert):
    """Certificate for registering a stake pool."""

    _CODE: int = field(init=False, default=3)
    pool_params: PoolParams
    """The parameters defining the stake pool's configuration"""

    def to_primitive(self):
        pool_params = self.pool_params.to_primitive()
        if isinstance(pool_params, list):
            return [self._CODE, *pool_params]
        return super().to_primitive()

    @classmethod
    @limit_primitive_type(list, tuple, IndefiniteList)
    def from_primitive(
        cls: Type[PoolRegistration], values: Union[list, tuple, IndefiniteList]
    ) -> PoolRegistration:
        if not values or check_tag("PoolRegistration", values[0]) != 3:
            raise DeserializeException(
                f"Invalid PoolRegistration type {values[0] if values else None}"
            )
        if len(values) > 1 and isinstance(values[1], list):
            # A nested ``[3, [params]]`` is a pycardano convenience; Haskell's
            # pool certificate is flat (``decodePoolCert``), so CBOR refuses it.
            if decoding_cbor():
                raise DeserializeException(
                    "PoolRegistration: the pool parameters must be inlined"
                )
            check_arity("PoolRegistration", values, 2)
            return cls(
                pool_params=PoolParams.from_primitive(values[1]),
            )
        # [3, operator, vrf, pledge, cost, margin, reward account, owners, relays,
        # metadata]: the pool parameters are inlined, exactly nine.
        if not decoding_cbor():
            check_arity("PoolRegistration", values, 10)
            return cls(pool_params=PoolParams.from_primitive(values[1:]))
        # ``poolTxCertDecoder`` 3 (cardano-ledger-shelley ``TxCert.hs:557-561``):
        # ``decodeStakePoolParamsFlat`` inside the certificate's ``decodeRecordSum``,
        # so the size, 1 + 9, is checked after the parameters.
        name = cls._haskell_sum_name()
        if len(values) < 10:
            size_mismatch(SUM, name, values, 10)
        obj = cls(pool_params=PoolParams.from_primitive(list(values[1:10])))
        size_mismatch(SUM, name, values, 10)
        return obj


@dataclass(repr=False)
class PoolRetirement(_TxCert):
    """Certificate for retiring a stake pool."""

    _CODE: int = field(init=False, default=4)
    pool_keyhash: PoolKeyHash
    """The hash of the pool's key that is being retired"""

    epoch: int = field(metadata={"object_hook": word_hook(word64, "EpochNo")})
    """The epoch number when the pool will retire"""


def _genesis_key_hash(value: Any) -> VerificationKeyHash:
    # ``KeyHash GenesisRole`` / ``KeyHash GenesisDelegate``: ``decodeHash`` of 28 bytes.
    if not decoding_cbor():
        return VerificationKeyHash.from_primitive(value)
    return VerificationKeyHash(cborg_hash(value, VERIFICATION_KEY_HASH_SIZE))


def _vrf_key_hash(value: Any) -> VrfKeyHash:
    # ``VRFVerKeyHash GenDelegVRF``: ``decodeHash`` of 32 bytes.
    if not decoding_cbor():
        return VrfKeyHash.from_primitive(value)
    return VrfKeyHash(cborg_hash(value, VRF_KEY_HASH_SIZE))


@dataclass(repr=False)
class GenesisKeyDelegation(_TxCert):
    """A genesis key delegation certificate, Shelley to Babbage: ``GenesisDelegCert
    !(KeyHash GenesisRole) !(KeyHash GenesisDelegate) !(VRFVerKeyHash GenDelegVRF)``
    (cardano-ledger-shelley ``TxCert.hs:294-299``).

    ``[5, genesis key hash, delegate key hash, VRF key hash]``: tag 5 of the
    ``decodeRecordSum "ShelleyTxCert"`` decoder, four elements in all
    (``TxCert.hs:528-532``), encoded by ``encodeGenesisDelegCert`` (``TxCert.hs:
    500-505``). From protocol version 9 Conway refuses the tag: "Genesis delegation
    certificates are no longer supported".
    """

    _CODE: int = field(init=False, default=5)

    genesis_hash: VerificationKeyHash = field(
        metadata={"object_hook": _genesis_key_hash}
    )
    """The hash of the genesis key that delegates"""

    genesis_delegate_hash: VerificationKeyHash = field(
        metadata={"object_hook": _genesis_key_hash}
    )
    """The hash of the key the genesis key delegates to"""

    vrf_keyhash: VrfKeyHash = field(metadata={"object_hook": _vrf_key_hash})
    """The hash of the delegate's VRF verification key"""


@unique
class MIRPot(Enum):
    """``data MIRPot = ReservesMIR | TreasuryMIR``, encoded as the ``Word8`` 0 or 1
    (cardano-ledger-shelley ``TxCert.hs:329-343``)."""

    RESERVES = 0
    TREASURY = 1


def _decode_mir_pot(value: Any) -> MIRPot:
    # ``decodeWord >>= \\case 0 -> ..; 1 -> ..; k -> invalidKey k``: a word that is not
    # a pot is an unknown key of ``MIRPot``.
    if isinstance(value, MIRPot):
        return value
    word = cborg_word(value)
    if word == MIRPot.RESERVES.value:
        return MIRPot.RESERVES
    if word == MIRPot.TREASURY.value:
        return MIRPot.TREASURY
    raise DeserializeException(
        f"An error occured while decoding MIRPot not a valid key:.\nError: {value}"
    )


def _decode_mir_target(value: Any) -> Union[Dict[StakeCredential, int], int]:
    # ``DecCBOR MIRTarget`` (``TxCert.hs:366-372``) peeks at the token: a map is
    # ``StakeAddressesMIR (Map (Credential Staking) DeltaCoin)``, anything else is
    # ``SendToOppositePotMIR Coin`` (``decodeWord64``). ``DeltaCoin`` is an
    # ``Integer`` (``decodeInteger``), so it may be negative or a bignum. The map is
    # ``decodeMap``: below version 9 a repeated credential keeps the last entry, after
    # every pair has decoded (``Map.fromList``).
    if not decoding_cbor():
        if isinstance(value, dict):
            return dict(value)
        return value
    try:
        pairs = map_pairs(value)
    except DeserializeException:
        return cborg_word(value)
    rewards: Dict[StakeCredential, int] = {}
    for credential, delta in pairs:
        key = StakeCredential.from_primitive(credential)
        if indefinite_bytes(credential[1]):
            # ``decodeHash`` reads a definite-length byte string only. (M7.1.4d
            # brings the same check to every credential; this one is the MIR map's.)
            raise DeserializeException("expected bytes")
        rewards[key] = cborg_integer(delta)
    return rewards


def check_mir_deltas(data: bytes, spans: CBORSpans, certificates_start: int) -> None:
    """Check every ``DeltaCoin`` of the MIR certificates in the certificate list at
    ``data[certificates_start]`` as cborg's ``decodeInteger`` reads it
    (:func:`pycardano._cborg.check_cborg_integer`): a bignum must have the one-byte
    tag head and a definite byte string, which the decoded value no longer shows.
    Called by the transaction body over its original bytes, after the body decoded.
    """
    for cert_start, _ in spans.items(certificates_start):
        cert = spans.items(cert_start)
        if len(cert) < 2 or _cbor_head(data, cert[0][0])[:2] != (0, 6):
            continue
        record = spans.items(cert[1][0])
        target = record[1][0]
        if data[target] >> 5 != 5:
            continue  # ``SendToOppositePotMIR``: a ``Coin``, checked on decode
        for _, delta_start, _ in spans.entries(target):
            check_cborg_integer(data, delta_start)


@dataclass(repr=False)
class MoveInstantaneousRewards(ArrayCBORSerializable):
    """``MIRCert {mirPot :: MIRPot, mirRewards :: MIRTarget}`` (cardano-ledger-shelley
    ``TxCert.hs:356-396``): rewards moved from a pot to stake credentials, or a
    transfer to the other pot.

    ``rewards`` is either a map from stake credential to a ``DeltaCoin`` (an integer,
    negative allowed by the decoder; the ledger rules restrict it), the
    ``StakeAddressesMIR`` target, or an amount of lovelace, ``SendToOppositePotMIR``.

    Decoded by ``decodeRecordNamed "MIRCert" (const 2)``: a definite or an indefinite
    array, the pot and the target, then the size. Encoded as a definite array of two
    with the map in Haskell's ``Map`` order (by credential: script hashes first).
    """

    pot: MIRPot
    """The pot the rewards come from"""

    rewards: Union[Dict[StakeCredential, int], int]
    """Stake credentials and their reward deltas, or the lovelace sent to the other
    pot"""

    @classmethod
    def from_primitive(
        cls: Type[MoveInstantaneousRewards],
        value: Any,
        type_args: Optional[tuple] = None,
    ) -> MoveInstantaneousRewards:
        values = value
        if not decoding_cbor():
            if isinstance(values, MoveInstantaneousRewards):
                return values
            check_arity("MoveInstantaneousRewards", values, 2)
            return cls(
                pot=_decode_mir_pot(values[0]), rewards=_decode_mir_target(values[1])
            )
        expect_list(values)
        if len(values) < 2:
            # Haskell reads the missing fields from whatever follows the array.
            size_mismatch(RECORD, "MIRCert", values, 2)
        obj = cls(pot=_decode_mir_pot(values[0]), rewards=_decode_mir_target(values[1]))
        size_mismatch(RECORD, "MIRCert", values, 2)
        return obj

    def to_shallow_primitive(self) -> list:
        rewards = self.rewards
        if isinstance(rewards, dict):
            rewards = {k: rewards[k] for k in sorted(rewards)}
        return [self.pot.value, rewards]


@dataclass(repr=False)
class MoveInstantaneousRewardsCert(_TxCert):
    """A move instantaneous rewards certificate, Shelley to Babbage:
    ``ShelleyTxCertMir MIRCert``, ``[6, [pot, target]]`` (tag 6 of the
    ``decodeRecordSum "ShelleyTxCert"`` decoder, two elements in all,
    cardano-ledger-shelley ``TxCert.hs:533-535``). From protocol version 9 Conway
    refuses the tag: "MIR certificates are no longer supported"."""

    _CODE: int = field(init=False, default=6)

    move_instantaneous_rewards: MoveInstantaneousRewards
    """The pot and the target of the transfer"""


@dataclass(repr=False)
class StakeRegistrationConway(_TxCert):
    """Certificate for registering a stake credential in the Conway era."""

    _CODE: int = field(init=False, default=7)
    stake_credential: StakeCredential
    """The stake credential being registered"""

    coin: int = field(metadata={"object_hook": word_hook(word64, "Coin")})
    """The amount of coins associated with this registration"""


@dataclass(repr=False)
class StakeDeregistrationConway(_TxCert):
    """Certificate for deregistering a stake credential in the Conway era."""

    _CODE: int = field(init=False, default=8)
    stake_credential: StakeCredential
    """The stake credential being deregistered"""

    coin: int = field(metadata={"object_hook": word_hook(word64, "Coin")})
    """The amount of coins associated with this deregistration"""


@dataclass(repr=False)
class VoteDelegation(_TxCert):
    """Certificate for delegating voting power to a DRep."""

    _CODE: int = field(init=False, default=9)
    stake_credential: StakeCredential
    """The stake credential delegating its voting power"""

    drep: DRep
    """The DRep receiving the voting power delegation"""


@dataclass(repr=False)
class StakeAndVoteDelegation(_TxCert):
    """Certificate for delegating both stake and voting power."""

    _CODE: int = field(init=False, default=10)
    stake_credential: StakeCredential
    """The stake credential being delegated"""

    pool_keyhash: PoolKeyHash
    """The hash of the pool's key receiving the stake delegation"""

    drep: DRep
    """The DRep receiving the voting power delegation"""


@dataclass(repr=False)
class StakeRegistrationAndDelegation(_TxCert):
    """Certificate for registering stake and delegating to a pool."""

    _CODE: int = field(init=False, default=11)
    stake_credential: StakeCredential
    """The stake credential being registered and delegated"""

    pool_keyhash: PoolKeyHash
    """The hash of the pool's key receiving the delegation"""

    coin: int = field(metadata={"object_hook": word_hook(word64, "Coin")})
    """The amount of coins associated with this registration"""


@dataclass(repr=False)
class StakeRegistrationAndVoteDelegation(_TxCert):
    """Certificate for registering stake and delegating voting power."""

    _CODE: int = field(init=False, default=12)
    stake_credential: StakeCredential
    """The stake credential being registered"""

    drep: DRep
    """The DRep receiving the voting power delegation"""

    coin: int = field(metadata={"object_hook": word_hook(word64, "Coin")})
    """The amount of coins associated with this registration"""


@dataclass(repr=False)
class StakeRegistrationAndDelegationAndVoteDelegation(_TxCert):
    """Certificate for registering stake and delegating both stake and voting power."""

    _CODE: int = field(init=False, default=13)
    stake_credential: StakeCredential
    """The stake credential being registered and delegated"""

    pool_keyhash: PoolKeyHash
    """The hash of the pool's key receiving the stake delegation"""

    drep: DRep
    """The DRep receiving the voting power delegation"""

    coin: int = field(metadata={"object_hook": word_hook(word64, "Coin")})
    """The amount of coins associated with this registration"""


@dataclass(repr=False)
class AuthCommitteeHotCertificate(_TxCert):
    """Certificate for authorizing a committee hot key."""

    _CODE: int = field(init=False, default=14)
    committee_cold_credential: StakeCredential
    """The cold credential of the committee member"""

    committee_hot_credential: StakeCredential
    """The hot credential being authorized"""


@dataclass(repr=False)
class ResignCommitteeColdCertificate(_TxCert):
    """Certificate for resigning from the constitutional committee."""

    _CODE: int = field(init=False, default=15)
    committee_cold_credential: StakeCredential
    """The cold credential of the resigning committee member"""

    anchor: Optional[Anchor]
    """Optional anchor containing additional metadata about the resignation"""


@dataclass(repr=False)
class RegDRepCert(_TxCert):
    """Certificate for registering as a delegate representative (DRep)."""

    _CODE: int = field(init=False, default=16)
    drep_credential: DRepCredential
    """The credential of the DRep being registered"""

    coin: int = field(metadata={"object_hook": word_hook(word64, "Coin")})
    """The amount of coins associated with this registration"""

    anchor: Optional[Anchor] = field(default=None)
    """Optional anchor containing additional metadata about the DRep"""


@dataclass(repr=False)
class UnregDRepCertificate(_TxCert):
    """Certificate for unregistering as a delegate representative (DRep)."""

    _CODE: int = field(init=False, default=17)
    drep_credential: DRepCredential
    """The credential of the DRep being unregistered"""

    coin: int = field(metadata={"object_hook": word_hook(word64, "Coin")})
    """The amount of coins associated with this unregistration"""


@dataclass(repr=False)
class UpdateDRepCertificate(_TxCert):
    """Certificate for updating delegate representative (DRep) metadata."""

    _CODE: int = field(init=False, default=18)
    drep_credential: DRepCredential
    """The credential of the DRep being updated"""

    anchor: Optional[Anchor]
    """Optional anchor containing the updated metadata"""


Certificate = Union[
    StakeRegistration,
    StakeDeregistration,
    StakeDelegation,
    PoolRegistration,
    PoolRetirement,
    GenesisKeyDelegation,
    MoveInstantaneousRewardsCert,
    StakeRegistrationConway,
    StakeDeregistrationConway,
    VoteDelegation,
    StakeAndVoteDelegation,
    StakeRegistrationAndDelegation,
    StakeRegistrationAndVoteDelegation,
    StakeRegistrationAndDelegationAndVoteDelegation,
    AuthCommitteeHotCertificate,
    ResignCommitteeColdCertificate,
    RegDRepCert,
    UnregDRepCertificate,
    UpdateDRepCertificate,
]
