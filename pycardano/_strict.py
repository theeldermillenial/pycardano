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

from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction
from typing import Any, Callable, Iterator, Optional

from pycardano.exception import DeserializeException, InvalidDataException

__all__ = [
    "InvalidByteSizeException",
    "BigNum",
    "decoding_cbor",
    "DEFAULT_DECODE_PROTOCOL_VERSION",
    "decoding_protocol_version",
    "decode_context",
    "check_arity",
    "check_tag",
    "is_indefinite_array",
    "SUM",
    "RECORD",
    "RECD",
    "excess_terms",
    "size_mismatch",
    "recd",
    "era_name",
    "invalid_key",
    "check_bytes",
    "word",
    "word8",
    "word16",
    "word32",
    "word64",
    "int64",
    "ex_units_word",
    "word_hook",
    "optional_word_hook",
    "unit_interval",
    "non_negative_interval",
    "bounded_text",
    "url",
    "dns_name",
    "reward_account",
    "show_header",
]

WORD8_MAX = (1 << 8) - 1
WORD16_MAX = (1 << 16) - 1
WORD32_MAX = (1 << 32) - 1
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


# --- Protocol version of the decoder (audit fix 13) -------------------------------
#
# Haskell decodes with a ``Version`` and gates rules on it with
# ``ifDecoderVersionAtLeast`` (cardano-ledger-binary ``Decoding/Decoder.hs``). The
# node always decodes an era's transactions at that era's ``eraProtVerLow``
# (ouroboros-consensus ``Shelley/Ledger/Block.hs``, ``eraDecoder @era``): 2 for
# Shelley, 3 Allegra, 4 Mary, 5 Alonzo, 7 Babbage, 9 Conway. Every gate below 12
# that pycardano applies is at version 9, the start of Conway.
#
# pycardano has one ``TransactionBody`` and one ``TransactionWitnessSet`` for every
# era. Some Conway rules are not version gates but belong to the Conway decoders
# themselves (the non-empty field guards of ``ConwayTxBodyRaw``, ``OSet`` for
# certificates). pycardano applies those from version 9 on, which selects exactly
# the Conway decoders for real chain data, since Conway decodes at 9 and every
# earlier era below 9.

DEFAULT_DECODE_PROTOCOL_VERSION = 9
"""The major protocol version ``from_cbor`` decodes with when none is given:
Conway's ``eraProtVerLow``, the version the node decodes Conway transactions at."""

MIN_DECODE_PROTOCOL_VERSION = 2
MAX_DECODE_PROTOCOL_VERSION = 11
"""Version 12 is Dijkstra, whose decoders (no duplicate witnesses, no list-form
redeemers, ...) pycardano does not implement."""

_DECODE_PROTOCOL_VERSION: ContextVar[int] = ContextVar(
    "pycardano_decode_protocol_version", default=DEFAULT_DECODE_PROTOCOL_VERSION
)


def decoding_protocol_version() -> int:
    """The major protocol version of the current CBOR decode."""
    return _DECODE_PROTOCOL_VERSION.get()


def check_protocol_version(protocol_version: Any) -> int:
    if (
        type(protocol_version) is not int
        or not MIN_DECODE_PROTOCOL_VERSION
        <= protocol_version
        <= MAX_DECODE_PROTOCOL_VERSION
    ):
        raise ValueError(
            f"No decoder for protocol version {protocol_version!r}: pycardano decodes "
            f"major versions {MIN_DECODE_PROTOCOL_VERSION} to "
            f"{MAX_DECODE_PROTOCOL_VERSION}"
        )
    return protocol_version


@contextmanager
def decode_context(protocol_version: Optional[int] = None) -> Iterator[int]:
    """Run ``from_primitive`` calls as a CBOR decode at ``protocol_version``.

    ``from_cbor`` enters this context itself. Code that decodes CBOR with
    :func:`pycardano.serialization.loads` and then calls ``from_primitive`` can enter
    it to get the same rules. Without a version, the version of the enclosing context
    is kept (9 outside of any), so ``with decode_context(7): Transaction.load(path)``
    decodes at version 7.
    """
    version = (
        _DECODE_PROTOCOL_VERSION.get()
        if protocol_version is None
        else check_protocol_version(protocol_version)
    )
    token = _DECODING_CBOR.set(True)
    version_token = _DECODE_PROTOCOL_VERSION.set(version)
    try:
        yield version
    finally:
        _DECODE_PROTOCOL_VERSION.reset(version_token)
        _DECODING_CBOR.reset(token)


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


def is_indefinite_array(values: Any) -> bool:
    """Whether a decoded CBOR array used the indefinite-length encoding."""
    # Imported here: pycardano.serialization imports this module.
    from pycardano.serialization import IndefiniteList

    return isinstance(values, IndefiniteList)


# --- Haskell's record decoders (cardano-ledger-binary ``Decoding/Decoder.hs`` and
# ``Decoding/Coders.hs`` at cardano-ledger 8af7a3a9) ---------------------------------
#
# Every record and sum of the ledger is read by one of three decoders, and which one
# decides whether an indefinite-length array is accepted:
#
# * ``decodeRecordSum name`` (``Decoder.hs:660-665``), used by ``Summands`` in Coders
#   (``Coders.hs:479, 514``): the array header, the ``Word`` tag, the fields of that
#   tag, then ``decodeListLikeT`` (``Decoder.hs:690-699``). A definite array must have
#   exactly as many elements as the tag's fields ("Size mismatch when decoding Sum
#   <name>"), an indefinite one must end with a break right after them ("Excess terms
#   in array"). Both encodings are accepted.
# * ``decodeRecordNamed name`` (``Decoder.hs:644-658``) with a real field decoder:
#   the same, with "Record <name>" and the two sizes the other way round.
# * ``decode (RecD ..)`` (``Coders.hs:482``): ``decodeRecordNamed "RecD"`` runs with
#   ``pure`` as its decoder, so the size is checked *before* any field, and for an
#   indefinite array the break is required where the first field is: an indefinite
#   array is always refused. Below protocol version 12 this is how ``Anchor``,
#   ``GovActionId``, ``VotingProcedure``, ``ProposalProcedure``, ``Constitution``,
#   ``ExUnits``, ``Prices``, the Mary ``Value`` and the Shelley-MA auxiliary data
#   decode.
#
# The texts below are ``Show`` of cardano-ledger-binary's ``DecoderError``
# (``DecoderErrorSizeMismatch``, ``DecoderErrorCustom``), recorded from the Haskell
# ledger in test/resources/haskell/ledger_oracle/conway_tx_decode.json (stage 6).

SUM = "Sum"
RECORD = "Record"
RECD = "RecD"


def excess_terms(name: str) -> DeserializeException:
    """``DecoderErrorCustom name "Excess terms in array"``."""
    return DeserializeException(
        f"An error occured while decoding {name}.\nError: Excess terms in array"
    )


def size_mismatch(kind: str, name: str, values: Any, size: int) -> None:
    """Refuse ``values`` unless it holds exactly ``size`` elements, as
    ``decodeListLikeT`` does after the fields of ``decodeRecordSum`` (``kind`` SUM) or
    ``decodeRecordNamed`` (``kind`` RECORD).

    An indefinite array with too many elements fails with "Excess terms in array". A
    definite one fails with Haskell's size mismatch. Haskell reads the fields of an
    array that is too short from whatever follows it, so its text for that case
    depends on the surrounding bytes; the size mismatch is reported instead.
    """
    n = len(values)
    if n == size:
        return
    if n > size and is_indefinite_array(values):
        raise excess_terms(name)
    expected, found = (size, n) if kind == SUM else (n, size)
    raise DeserializeException(
        f"Size mismatch when decoding {kind} {name}.\n"
        f"Expected {expected}, but found {found}."
    )


# The era of each major protocol version, as Haskell's ``Show`` of an era type names
# it (``eraProtVerLow`` to ``eraProtVerHigh`` of each era).
_ERA_NAMES = {
    2: "ShelleyEra",
    3: "AllegraEra",
    4: "MaryEra",
    5: "AlonzoEra",
    6: "AlonzoEra",
    7: "BabbageEra",
    8: "BabbageEra",
    9: "ConwayEra",
    10: "ConwayEra",
    11: "ConwayEra",
}


def era_name() -> str:
    """The Haskell name of the era the current decode is in."""
    version = decoding_protocol_version()
    return _ERA_NAMES.get(version, "DijkstraEra" if version > 11 else "ShelleyEra")


def invalid_key(type_name: str, key: Any) -> DeserializeException:
    """``invalidKey`` (cardano-ledger-binary ``Decoding/Decoder.hs``): the text cborg
    reports for an unknown tag of a ``decodeRecordSum`` or ``Summands`` decoder,
    ``type_name`` being Haskell's ``Show`` of the decoded type."""
    return DeserializeException(
        f"An error occured while decoding (Int,{type_name}) not a valid key:."
        f"\nError: {key}"
    )


def recd(values: Any, size: int) -> None:
    """``decode (RecD ..)`` of a record of ``size`` fields, checked before the fields
    as Haskell checks it: an indefinite array is refused, a definite one must have
    exactly ``size`` elements (``Coders.hs:482``, ``Decoder.hs:644-658, 690-699``)."""
    if is_indefinite_array(values):
        raise excess_terms("RecD")
    if len(values) != size:
        raise DeserializeException(
            "Size mismatch when decoding Record RecD.\n"
            f"Expected {len(values)}, but found {size}."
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


def word8(value: Any, what: str = "Word8") -> int:
    return word(value, WORD8_MAX, what)


def word16(value: Any, what: str = "Word16") -> int:
    return word(value, WORD16_MAX, what)


def word32(value: Any, what: str = "Word32") -> int:
    return word(value, WORD32_MAX, what)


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


# --- Bounded rationals, bounded text and account addresses (audit fixes 9, 10) ----


def _bounded_ratio(value: Any, what: str, unit: bool) -> Any:
    """A ``BoundedRatio`` decoded from a tag-30 rational.

    Haskell (cardano-ledger-core ``BaseTypes.hs:394-424``, the plain decoder used
    below version 12): ``decodeRationalWithTag`` (cardano-ledger-binary
    ``Decoding/Decoder.hs:514-527``) reads tag 30 and two integers of any size
    (``decodeInteger``) and builds ``n % d``, which is reduced and carries
    the sign on the numerator; ``boundRational`` then (``BaseTypes.hs:349-361``) requires the
    reduced numerator and denominator to fit a ``Word64`` and the value to lie in the type's range:
    ``[0, 1]`` for ``UnitInterval``, ``[0, maxBound :: Word64]`` for
    ``NonNegativeInterval``. cbor2 decodes tag 30 into a reduced :class:`Fraction`,
    so only the bounds are left to check. A denominator of zero is already refused
    by cbor2, as by ``decodeRationalWithoutTag``.
    """
    if not decoding_cbor():
        return value
    if not isinstance(value, Fraction):
        raise DeserializeException(
            f"{what}: expected a rational number (tag 30), got {type(value).__name__}"
        )
    n, d = value.numerator, value.denominator
    if not (0 <= n <= WORD64_MAX and 0 < d <= WORD64_MAX) or (unit and n > d):
        raise DeserializeException(f"{what}: BoundedRatio out of bounds: {n}/{d}")
    return value


def unit_interval(value: Any, what: str = "UnitInterval") -> Any:
    """A ``UnitInterval``: a tag-30 rational in ``[0, 1]``."""
    return _bounded_ratio(value, what, True)


def non_negative_interval(value: Any, what: str = "NonNegativeInterval") -> Any:
    """A ``NonNegativeInterval``: a tag-30 rational in ``[0, 2^64 - 1]``."""
    return _bounded_ratio(value, what, False)


def bounded_text(value: Any, what: str, limit: int = 128, limit_before_9: int = 64):
    """A text string of at most ``limit`` UTF-8 bytes (``limit_before_9`` before
    protocol version 9).

    Haskell's ``Url`` and ``DnsName`` (cardano-ledger-core ``BaseTypes.hs:679-698``):
    ``ifDecoderVersionAtLeast (natVersion @9) (textDecCBOR 128) (textDecCBOR 64)``,
    where the size is ``lengthWord8``, the UTF-8 byte length (``textSizeN``,
    ``BaseTypes.hs:645-659``, "Text exceeds 128 bytes").
    """
    if not decoding_cbor():
        return value
    if not isinstance(value, str):
        raise DeserializeException(
            f"{what}: expected a text string, got {type(value).__name__}"
        )
    bound = limit if decoding_protocol_version() >= 9 else limit_before_9
    size = len(value.encode("utf-8"))
    if size > bound:
        raise DeserializeException(f"{what}: Text exceeds {bound} bytes, got {size}")
    return value


def url(value: Any, what: str = "Url") -> Any:
    return bounded_text(value, what)


def dns_name(value: Any, what: str = "DnsName") -> Any:
    return bounded_text(value, what)


ACCOUNT_ADDRESS_SIZE = 29


def _is_indefinite(value: bytes) -> bool:
    # Imported here: pycardano.serialization imports this module.
    from pycardano.serialization import IndefiniteByteString

    return isinstance(value, IndefiniteByteString)


def show_header(header: int) -> str:
    """``show`` of an address ``Header`` (cardano-ledger-core ``Address.hs:543-544``):
    ``"0b"`` and the binary digits, without leading zeros (``showIntAtBase 2``)."""
    return f"0b{header:b}"


def reward_account(value: Any) -> Any:
    """The bytes of an account (reward) address, checked as Haskell decodes them.

    ``decodeAccountAddressT`` (cardano-ledger-core ``Address.hs:938-955``): the header
    must be ``0b111x000x`` (``header .&. 0b11101110 == 0b11100000``), a 28-byte key
    or script hash follows, and nothing may be left over. Used for withdrawals, pool
    reward accounts, proposal return accounts and treasury withdrawals. The error
    texts are Haskell's (``guardLength``, ``decodeHash``, ``ensureBufIsConsumed``);
    a value that is not a definite-length byte string fails as cborg's
    ``decodeByteArray`` does.
    """
    if not decoding_cbor():
        return value
    # ``decCBOR @ShortByteString`` is cborg's ``decodeByteArray``: a definite-length
    # byte string. An indefinite-length one arrives as an ``IndefiniteByteString``.
    if not isinstance(value, bytes) or _is_indefinite(value):
        raise DeserializeException("expected string")
    if not value:
        raise DeserializeException("Decoding Header: Not enough bytes for decoding")
    if value[0] & 0b11101110 != 0b11100000:
        raise DeserializeException(
            f"Invalid header for the account address: {show_header(value[0])}"
        )
    if len(value) < ACCOUNT_ADDRESS_SIZE:
        raise DeserializeException(
            f"Decoding Hash: Not enough bytes supplied: {len(value) - 1}. "
            f"Expected: {ACCOUNT_ADDRESS_SIZE - 1}"
        )
    if len(value) > ACCOUNT_ADDRESS_SIZE:
        raise DeserializeException(
            f"Decoding AccountAddress: Left over bytes: "
            f"{len(value) - ACCOUNT_ADDRESS_SIZE}"
        )
    return value
