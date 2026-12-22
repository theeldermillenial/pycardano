"""Decode-time checks that mirror the Haskell ledger's CBOR decoders.

The Haskell node rejects a transaction at decode time when a field is out of its
type's domain. These helpers apply the same checks on pycardano's decode path
(``from_cbor`` and ``from_primitive``), so that a byte string the Haskell node
rejects is rejected here too. Construction through the normal Python API is not
affected unless a value is itself invalid.

Haskell references (cardano-ledger, as linked by cardano-node 11.2.4):

* fixed-size bytes: ``decodeFixedSized`` / ``PinnedSizedBytes``
  (cardano-crypto-class ``Cardano.Crypto.PinnedSizedBytes``) and
  ``decodeHash`` ("Number of bytes mismatch");
* record and sum arity: ``decodeRecordNamed`` and ``decodeRecordSum``
  ("Size mismatch when decoding ...", cardano-ledger-binary ``Decoding/Coders.hs``);
* integers: ``decodeWord16`` ("expected word16") for ``TxIx``, ``Port`` and
  ``GovActionIx``; ``decodeWord64`` ("expected word") for ``Coin``, ``SlotNo``,
  ``EpochNo`` and ``ExUnits``. cborg's word decoders accept only major types 0
  (unsigned) and refuse a tag-2 bignum even when its value is small.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any, Callable

from pycardano.exception import DeserializeException, InvalidDataException

__all__ = [
    "InvalidByteSizeException",
    "BigNum",
    "decoding_cbor",
    "check_arity",
    "check_tag",
    "check_bytes",
    "word",
    "word16",
    "word64",
    "int64",
    "ex_units_word",
    "word_hook",
    "optional_word_hook",
]

WORD16_MAX = (1 << 16) - 1
WORD64_MAX = (1 << 64) - 1
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1


class InvalidByteSizeException(InvalidDataException, DeserializeException):
    """A fixed-size byte string has the wrong length.

    It is both an :class:`InvalidDataException` (raised when a hash, key or
    signature is built with the wrong size) and a :class:`DeserializeException`
    (raised when such bytes are decoded).
    """


class BigNum(int):
    """An integer that was encoded as a CBOR bignum (tag 2 or 3).

    It behaves exactly like :class:`int`. It exists so that decoders of fixed-width
    integer fields can refuse it: Haskell's ``decodeWord*`` and ``decodeInt*``
    refuse a bignum whatever its value, while ``decodeInteger`` (Plutus data,
    metadata) accepts it.
    """

    __slots__ = ()


def decode_positive_bignum(value: Any, immutable: bool) -> BigNum:
    if not isinstance(value, bytes):
        raise DeserializeException("Bignum (tag 2) content must be a byte string")
    return BigNum(int.from_bytes(value, "big"))


def decode_negative_bignum(value: Any, immutable: bool) -> BigNum:
    if not isinstance(value, bytes):
        raise DeserializeException("Bignum (tag 3) content must be a byte string")
    return BigNum(-1 - int.from_bytes(value, "big"))


_DECODING_CBOR: ContextVar[bool] = ContextVar("pycardano_decoding_cbor", default=False)


def decoding_cbor() -> bool:
    """Whether the current ``from_primitive`` call runs under ``from_cbor``.

    Some ``from_primitive`` methods also accept Python conveniences that never
    appear in valid CBOR, such as a hex string for a hash or a bech32 string for an
    address. Those are refused when the primitive came from CBOR, where the CDDL
    says ``bytes``.
    """
    return _DECODING_CBOR.get()


def check_arity(name: str, values: Any, low: int, high: int = -1) -> None:
    """Refuse an array whose length is not in ``[low, high]`` (``high`` defaults to ``low``)."""
    n = len(values)
    if high < 0:
        high = low
    if not low <= n <= high:
        expected = str(low) if low == high else f"{low} to {high}"
        raise DeserializeException(
            f"Size mismatch when decoding {name}: expected {expected} elements, got {n}"
        )


def check_tag(name: str, value: Any) -> int:
    """The sum-type tag at the head of a CBOR array: an unsigned integer, not a bool."""
    if type(value) is not int:
        raise DeserializeException(
            f"Invalid {name} tag: expected an unsigned integer, got {type(value).__name__}"
        )
    return value


def check_bytes(name: str, value: Any, size: int = -1) -> bytes:
    """A CBOR byte string, of exactly ``size`` bytes when ``size`` is given."""
    if not isinstance(value, bytes):
        raise DeserializeException(
            f"{name}: expected bytes, got {type(value).__name__}"
        )
    if size >= 0 and len(value) != size:
        raise InvalidByteSizeException(
            f"{name}: wrong length, expected {size} bytes but got {len(value)}"
        )
    return value


def word(value: Any, maximum: int, what: str) -> int:
    """An unsigned integer in ``[0, maximum]``, encoded as CBOR major type 0.

    ``bool`` (CBOR simple values) and :class:`BigNum` are refused, as Haskell's
    ``decodeWord*`` refuses them.

    The check applies on the CBOR decode path (:func:`decoding_cbor`). Python
    callers of ``from_primitive`` may build intermediate values outside the
    ledger's domain (a negative :class:`Value` difference, for instance), so for
    them the value passes through unchanged, as before.
    """
    if type(value) is not int or not 0 <= value <= maximum:
        if not decoding_cbor():
            return value
        if isinstance(value, int) and type(value) is not bool and 0 <= value <= maximum:
            reason = "a bignum"
        else:
            reason = repr(value)
        raise DeserializeException(
            f"{what}: expected an unsigned integer in [0, {maximum}], got {reason}"
        )
    return value


def word16(value: Any, what: str = "Word16") -> int:
    return word(value, WORD16_MAX, what)


def word64(value: Any, what: str = "Word64") -> int:
    return word(value, WORD64_MAX, what)


def ex_units_word(value: Any, what: str = "ExUnits") -> int:
    """An ``ExUnits`` component: decoded as ``Word64`` and then bounded by ``Int64``.

    Haskell: "values must not exceed maxBound :: Int64" (``Alonzo/Scripts.hs``).
    """
    return word(value, INT64_MAX, what)


def int64(value: Any, what: str = "Int64") -> int:
    """A signed integer in the ``Int64`` range, not a bool and not a bignum.

    As :func:`word`, the check applies on the CBOR decode path only.
    """
    if type(value) is not int or not INT64_MIN <= value <= INT64_MAX:
        if not decoding_cbor():
            return value
        raise DeserializeException(
            f"{what}: expected an integer in [{INT64_MIN}, {INT64_MAX}], got {value!r}"
        )
    return value


def word_hook(check: Callable[[Any, str], int], what: str) -> Callable[[Any], int]:
    """A dataclass-field ``object_hook`` that applies ``check`` when the field is decoded."""

    def hook(value: Any) -> int:
        return check(value, what)

    return hook


def optional_word_hook(
    check: Callable[[Any, str], int], what: str
) -> Callable[[Any], Any]:
    """As :func:`word_hook`, for a field whose CBOR value may be ``null``."""

    def hook(value: Any) -> Any:
        if value is None:
            return None
        return check(value, what)

    return hook
