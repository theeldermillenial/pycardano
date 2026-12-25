"""All type of hashes in Cardano ledger spec."""

import sys
from typing import Any, Type, TypeVar, Union

from pycardano._strict import (
    EXPECTED_BYTES,
    EXPECTED_STRING,
    InvalidByteSizeException,
    decoding_cbor,
    definite_bytes,
)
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


class ConstrainedBytes(bytes, CBORSerializable):
    """A fixed- or bounded-size byte string: a ``bytes`` subclass with no per-instance
    state beyond the bytes themselves.

    Haskell's hashes are newtypes over ``Hash`` (a ``ShortByteString``): the value is
    its bytes. Equality, hashing and ordering are ``bytes``' own (Haskell's derived
    ``Eq``/``Ord`` over the bytes), so a hash and the same raw bytes are the same dict
    key. Different hash types with the same bytes compare equal, as two Haskell values
    of different types would never be compared at all.

    Args:
        payload (bytes): Hash in bytes.
    """

    __slots__ = ()

    MAX_SIZE = 32
    MIN_SIZE = 0

    INDEFINITE_TEXT = EXPECTED_BYTES
    """What Haskell refuses an indefinite-length byte string with, below version 12
    (:func:`~pycardano._strict.definite_bytes`): "expected bytes" for a ``Hash``
    (``decodeBytes``); a ``ShortByteString`` or ``ByteArray`` type sets
    "expected string" (``decodeByteArray``)."""

    def __new__(cls: Type[T], payload: bytes) -> T:
        if isinstance(payload, str):
            # The wrapper this class replaced stored a ``str`` without complaint and
            # produced a CBOR text string. A hex string goes through
            # ``from_primitive``; the constructor takes bytes.
            raise TypeError(
                f"{cls.__name__}: expected bytes, got a str (use bytes.fromhex)"
            )
        # A real check, not an ``assert``: ``python -O`` strips asserts, and a hash of
        # the wrong size must be refused in every build (Haskell ``decodeHash``:
        # "Number of bytes mismatch").
        if not cls.MIN_SIZE <= len(payload) <= cls.MAX_SIZE:
            raise InvalidByteSizeException(
                f"Invalid byte size: {len(payload)} for class {cls}, "
                f"expected size range: [{cls.MIN_SIZE}, {cls.MAX_SIZE}]"
            )
        return bytes.__new__(cls, payload)

    def __init__(self, payload: bytes):
        # The bytes are set by ``__new__``. A no-op ``__init__`` keeps subclasses that
        # validate in ``__init__`` after ``super().__init__(...)`` working.
        pass

    def __reduce__(self):
        return (self.__class__, (bytes(self),))

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    @property
    def payload(self) -> bytes:
        return bytes(self)

    def to_primitive(self) -> bytes:
        return bytes(self)

    @classmethod
    @limit_primitive_type(bytes, str)
    def from_primitive(cls: Type[T], value: Union[bytes, str]) -> T:
        definite_bytes(value, cls.INDEFINITE_TEXT)
        if isinstance(value, str):
            # A hex string is a Python convenience. In CBOR the CDDL says bytes, and
            # Haskell refuses a text string there ("expected bytes").
            if decoding_cbor():
                raise DeserializeException(
                    f"{cls.__name__}: expected bytes, got a text string"
                )
            value = bytes.fromhex(value)
        if type(value) is cls:
            return value
        return cls(value)

    def __repr__(self):
        return f"{self.__class__.__name__}(hex='{self.hex()}')"

    def __str__(self):
        return self.hex()


def _hash_bytes(
    cls: Type[ConstrainedBytes], value: Union[bytes, ConstrainedBytes]
) -> bytes:
    """The exact ``bytes`` of a hash of type ``cls``, given as a hash or as raw bytes.

    Containers that are held by the million in a ledger state (credentials,
    transaction inputs, DReps) keep their hash as exact ``bytes`` and hand out a typed
    hash when the attribute is read. An exact ``bytes`` object is not tracked by the
    garbage collector, so it costs 16 bytes less than any instance of a class defined
    in Python. Raw bytes are size-checked as ``cls`` would check them.
    """
    if type(value) is bytes:
        if cls.MIN_SIZE <= len(value) <= cls.MAX_SIZE:
            return value
    elif isinstance(value, cls):
        return bytes(value)
    return bytes(cls(value))


def _hash_bytes_from_primitive(cls: Type[ConstrainedBytes], value: Any) -> bytes:
    """``cls.from_primitive(value)`` as exact ``bytes``. A decoded byte string of the
    right size is used as it is, without building a hash object first; anything else
    takes ``from_primitive``, with its checks and errors."""
    if type(value) is bytes and cls.MIN_SIZE <= len(value) <= cls.MAX_SIZE:
        return value
    return bytes(cls.from_primitive(value))


def _typed_hash(cls: Type[T], raw: bytes) -> T:
    """A hash of type ``cls`` over ``raw``, which is already size-checked."""
    return bytes.__new__(cls, raw)


class VerificationKeyHash(ConstrainedBytes):
    """Hash of a Cardano verification key."""

    __slots__ = ()

    MAX_SIZE = MIN_SIZE = VERIFICATION_KEY_HASH_SIZE


class ScriptHash(ConstrainedBytes):
    """Hash of a policy/plutus script."""

    __slots__ = ()

    MAX_SIZE = MIN_SIZE = SCRIPT_HASH_SIZE


class PolicyHash(ScriptHash):

    __slots__ = ()


class PolicyId(ScriptHash):

    __slots__ = ()


class ScriptDataHash(ConstrainedBytes):
    """Hash of script data. See
    https://github.com/input-output-hk/cardano-ledger/blob/525844be05adae151e82069dcd0000f3301ca0d0/eras/alonzo/
    test-suite/cddl-files/alonzo.cddl#L79-L86"""

    __slots__ = ()

    MAX_SIZE = MIN_SIZE = SCRIPT_DATA_HASH_SIZE


class TransactionId(ConstrainedBytes):
    """Hash of a transaction."""

    __slots__ = ()

    MAX_SIZE = MIN_SIZE = TRANSACTION_HASH_SIZE


class DatumHash(ConstrainedBytes):
    """Hash of a datum"""

    __slots__ = ()

    MAX_SIZE = MIN_SIZE = DATUM_HASH_SIZE


class AuxiliaryDataHash(ConstrainedBytes):
    """Hash of auxiliary data"""

    __slots__ = ()

    MAX_SIZE = MIN_SIZE = AUXILIARY_DATA_HASH_SIZE


class PoolKeyHash(VerificationKeyHash):
    """Hash of a stake pool"""

    __slots__ = ()

    MAX_SIZE = MIN_SIZE = POOL_KEY_HASH_SIZE


class PoolMetadataHash(ConstrainedBytes):
    """Hash of a stake pool metadata.

    Haskell decodes it as a ``ByteArray`` of any length (``pmHash``,
    cardano-ledger-core ``StakePool.hs``); only the POOL rule limits it to at most
    32 bytes (``PoolMedataHashTooBig``). A registration with a shorter hash decodes,
    so the size is not checked here.
    """

    __slots__ = ()

    MIN_SIZE = 0
    MAX_SIZE = sys.maxsize
    INDEFINITE_TEXT = EXPECTED_STRING  # ``pmHash :: ByteArray``


class VrfKeyHash(ConstrainedBytes):
    """Hash of a Cardano VRF key."""

    __slots__ = ()

    MAX_SIZE = MIN_SIZE = VRF_KEY_HASH_SIZE


class RewardAccountHash(ConstrainedBytes):
    """Hash of a Cardano VRF key."""

    __slots__ = ()

    MAX_SIZE = MIN_SIZE = REWARD_ACCOUNT_HASH_SIZE


class AnchorDataHash(ConstrainedBytes):
    """Hash of anchor data."""

    __slots__ = ()

    MAX_SIZE = MIN_SIZE = ANCHOR_DATA_HASH_SIZE
