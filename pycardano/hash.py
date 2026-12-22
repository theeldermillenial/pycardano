"""All type of hashes in Cardano ledger spec."""

import sys
from typing import Type, TypeVar, Union

from pycardano._strict import InvalidByteSizeException, decoding_cbor
from pycardano.exception import DeserializeException
from pycardano.serialization import CBORSerializable, limit_primitive_type

__all__ = [
    "VERIFICATION_KEY_HASH_SIZE",
    "SCRIPT_HASH_SIZE",
    "TRANSACTION_HASH_SIZE",
    "DATUM_HASH_SIZE",
    "AUXILIARY_DATA_HASH_SIZE",
    "POOL_KEY_HASH_SIZE",
    "SCRIPT_DATA_HASH_SIZE",
    "VRF_KEY_HASH_SIZE",
    "POOL_METADATA_HASH_SIZE",
    "REWARD_ACCOUNT_HASH_SIZE",
    "CIP129_PAYLOAD_SIZE",
    "ConstrainedBytes",
    "VerificationKeyHash",
    "ScriptHash",
    "PolicyHash",
    "PolicyId",
    "ScriptDataHash",
    "TransactionId",
    "DatumHash",
    "AuxiliaryDataHash",
    "PoolKeyHash",
    "PoolMetadataHash",
    "VrfKeyHash",
    "RewardAccountHash",
    "AnchorDataHash",
]

VERIFICATION_KEY_HASH_SIZE = 28
SCRIPT_HASH_SIZE = 28
SCRIPT_DATA_HASH_SIZE = 32
TRANSACTION_HASH_SIZE = 32
DATUM_HASH_SIZE = 32
AUXILIARY_DATA_HASH_SIZE = 32
POOL_KEY_HASH_SIZE = 28
POOL_METADATA_HASH_SIZE = 32
VRF_KEY_HASH_SIZE = 32
REWARD_ACCOUNT_HASH_SIZE = 29
ANCHOR_DATA_HASH_SIZE = 32
CIP129_PAYLOAD_SIZE = 29


T = TypeVar("T", bound="ConstrainedBytes")


class ConstrainedBytes(CBORSerializable):
    """A wrapped class of bytes with constrained size.

    Args:
        payload (bytes): Hash in bytes.
    """

    __slots__ = "_payload"

    _payload: bytes

    MAX_SIZE = 32
    MIN_SIZE = 0

    def __init__(self, payload: bytes):
        # A real check, not an ``assert``: ``python -O`` strips asserts, and a hash of
        # the wrong size must be refused in every build (Haskell ``decodeHash``:
        # "Number of bytes mismatch").
        if not self.MIN_SIZE <= len(payload) <= self.MAX_SIZE:
            raise InvalidByteSizeException(
                f"Invalid byte size: {len(payload)} for class {self.__class__}, "
                f"expected size range: [{self.MIN_SIZE}, {self.MAX_SIZE}]"
            )
        object.__setattr__(self, "_payload", payload)

    def __setattr__(self, name, value):
        # Hashes are values: immutable, as Haskell's are, so they are safe as dict
        # keys and set members.
        raise AttributeError(f"{self.__class__.__name__} is immutable")

    def __delattr__(self, name):
        raise AttributeError(f"{self.__class__.__name__} is immutable")

    def __reduce__(self):
        return (self.__class__, (self._payload,))

    def __bytes__(self):
        return self.payload

    def __hash__(self):
        return hash(self.payload)

    # Haskell orders hashes by their bytes (``Ord`` of the underlying
    # ``ShortByteString``), which is Python's ``bytes`` order.
    def __lt__(self, other):
        if not isinstance(other, ConstrainedBytes):
            return NotImplemented
        return self.payload < other.payload

    def __le__(self, other):
        if not isinstance(other, ConstrainedBytes):
            return NotImplemented
        return self.payload <= other.payload

    def __gt__(self, other):
        if not isinstance(other, ConstrainedBytes):
            return NotImplemented
        return self.payload > other.payload

    def __ge__(self, other):
        if not isinstance(other, ConstrainedBytes):
            return NotImplemented
        return self.payload >= other.payload

    @property
    def payload(self) -> bytes:
        return self._payload

    def to_primitive(self) -> bytes:
        return self.payload

    @classmethod
    @limit_primitive_type(bytes, str)
    def from_primitive(cls: Type[T], value: Union[bytes, str]) -> T:
        if isinstance(value, str):
            # A hex string is a Python convenience. In CBOR the CDDL says bytes, and
            # Haskell refuses a text string there ("expected bytes").
            if decoding_cbor():
                raise DeserializeException(
                    f"{cls.__name__}: expected bytes, got a text string"
                )
            value = bytes.fromhex(value)
        return cls(value)

    def __eq__(self, other):
        if isinstance(other, ConstrainedBytes):
            return self.payload == other.payload
        else:
            return False

    def __repr__(self):
        return f"{self.__class__.__name__}(hex='{self.payload.hex()}')"

    def __str__(self):
        return self.payload.hex()


class VerificationKeyHash(ConstrainedBytes):
    """Hash of a Cardano verification key."""

    MAX_SIZE = MIN_SIZE = VERIFICATION_KEY_HASH_SIZE


class ScriptHash(ConstrainedBytes):
    """Hash of a policy/plutus script."""

    MAX_SIZE = MIN_SIZE = SCRIPT_HASH_SIZE


class PolicyHash(ScriptHash):
    pass


class PolicyId(ScriptHash):
    pass


class ScriptDataHash(ConstrainedBytes):
    """Hash of script data. See
    https://github.com/input-output-hk/cardano-ledger/blob/525844be05adae151e82069dcd0000f3301ca0d0/eras/alonzo/
    test-suite/cddl-files/alonzo.cddl#L79-L86"""

    MAX_SIZE = MIN_SIZE = SCRIPT_DATA_HASH_SIZE


class TransactionId(ConstrainedBytes):
    """Hash of a transaction."""

    MAX_SIZE = MIN_SIZE = TRANSACTION_HASH_SIZE


class DatumHash(ConstrainedBytes):
    """Hash of a datum"""

    MAX_SIZE = MIN_SIZE = DATUM_HASH_SIZE


class AuxiliaryDataHash(ConstrainedBytes):
    """Hash of auxiliary data"""

    MAX_SIZE = MIN_SIZE = AUXILIARY_DATA_HASH_SIZE


class PoolKeyHash(VerificationKeyHash):
    """Hash of a stake pool"""

    MAX_SIZE = MIN_SIZE = POOL_KEY_HASH_SIZE


class PoolMetadataHash(ConstrainedBytes):
    """Hash of a stake pool metadata.

    Haskell decodes it as a ``ByteArray`` of any length (``pmHash``,
    cardano-ledger-core ``StakePool.hs``); only the POOL rule limits it to at most
    32 bytes (``PoolMedataHashTooBig``). A registration with a shorter hash decodes,
    so the size is not checked here.
    """

    MIN_SIZE = 0
    MAX_SIZE = sys.maxsize


class VrfKeyHash(ConstrainedBytes):
    """Hash of a Cardano VRF key."""

    MAX_SIZE = MIN_SIZE = VRF_KEY_HASH_SIZE


class RewardAccountHash(ConstrainedBytes):
    """Hash of a Cardano VRF key."""

    MAX_SIZE = MIN_SIZE = REWARD_ACCOUNT_HASH_SIZE


class AnchorDataHash(ConstrainedBytes):
    """Hash of anchor data."""

    MAX_SIZE = MIN_SIZE = ANCHOR_DATA_HASH_SIZE
