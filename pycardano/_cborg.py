"""Field decoders that fail with the texts of Haskell's own decoders.

The pre-Conway certificates and the protocol parameter update proposal (body key 6)
decode with these. Each one checks a decoded CBOR value as the Haskell decoder of
the same field checks the token stream, and when it refuses the value it raises
the text that decoder fails with: cborg's primitive decoders ("expected word",
"expected word32", "expected bytes", ...), cardano-ledger-binary's ``decodeHash``,
``decodeRationalWithTag`` and ``boundRational``, and the ledger's own ``fail``
messages. The texts were recorded from the Haskell ledger (cardano-node 11.2.4) in
``test/resources/haskell/ledger_oracle/conway_tx_decode.json`` (the ``s7`` rows).

Outside a CBOR decode (``decoding_cbor()`` false) the values are taken as given.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any, Iterable, Tuple

from pycardano._strict import (
    INT64_MAX,
    INT64_MIN,
    WORD16_MAX,
    WORD32_MAX,
    WORD64_MAX,
    decoding_cbor,
)
from pycardano.exception import DeserializeException

__all__ = [
    "check_cborg_integer",
    "indefinite_bytes",
    "bounded_ratio",
    "cborg_hash",
    "cborg_int64",
    "cborg_integer",
    "cborg_word",
    "cborg_word16",
    "cborg_word32",
    "expect_list",
    "map_pairs",
]


def _plain_int(value: Any) -> bool:
    """An integer encoded as CBOR major type 0 or 1: not a bool, not a bignum."""
    return type(value) is int


def cborg_word(value: Any, maximum: int = WORD64_MAX, text: str = "expected word"):
    """cborg's ``decodeWord`` / ``decodeWord64`` ("expected word"), ``decodeWord32``
    ("expected word32") and ``decodeWord16`` ("expected word16"): an unsigned integer
    of major type 0 within the type's range. A bignum is refused, whatever its value.
    """
    if not _plain_int(value) or not 0 <= value <= maximum:
        if not decoding_cbor():
            return value
        raise DeserializeException(text)
    return value


def cborg_word32(value: Any) -> int:
    return cborg_word(value, WORD32_MAX, "expected word32")


def cborg_word16(value: Any) -> int:
    return cborg_word(value, WORD16_MAX, "expected word16")


def cborg_int64(value: Any) -> int:
    """``decodeInt64`` (``decodeInt`` on a 64-bit platform): "expected int"."""
    if not _plain_int(value) or not INT64_MIN <= value <= INT64_MAX:
        if not decoding_cbor():
            return value
        raise DeserializeException("expected int")
    return value


def cborg_integer(value: Any) -> int:
    """``decodeInteger``: any integer, a bignum included ("expected integer")."""
    if isinstance(value, int) and type(value) is not bool:
        return int(value)
    if not decoding_cbor():
        return value
    raise DeserializeException("expected integer")


def check_cborg_integer(data: bytes, offset: int) -> None:
    """``decodeInteger`` over the encoded item at ``data[offset]``, for what the
    decoded value cannot show: cborg reads a bignum as an ``Integer`` only when its
    tag head is the single byte 0xc2 or 0xc3 and the tag holds a definite-length byte
    string (cborg ``Codec.CBOR.Read``, ``TypeInteger``). A tag 2 or 3 written with a
    longer head (0xd8 0x02, ...), or around an indefinite byte string, is refused with
    "expected integer", whatever its value. Recorded from the Haskell ledger in the
    ``s7 mir delta bignum ...`` and ``s7 update ... bignum ...`` rows. Integers of
    major types 0 and 1 pass, however their argument is written; anything else was
    refused when the value decoded."""
    initial = data[offset]
    if initial >> 5 in (0, 1):
        return
    if initial in (0xC2, 0xC3) and data[offset + 1] >> 5 == 2:
        if data[offset + 1] & 31 != 31:
            return
    raise DeserializeException("expected integer")


def indefinite_bytes(value: Any) -> bool:
    # Imported here: pycardano.serialization imports pycardano._strict.
    from pycardano.serialization import IndefiniteByteString

    return isinstance(value, IndefiniteByteString)


def cborg_hash(value: Any, size: int) -> bytes:
    """``decodeHash`` of a hash of ``size`` bytes (cardano-crypto-class
    ``Cardano.Crypto.Hash.Class``): a definite-length byte string ("expected bytes"),
    of exactly ``size`` bytes ("Number of bytes mismatch. Expected .. number of
    bytes, but got ..")."""
    if not decoding_cbor():
        return value
    if not isinstance(value, bytes) or indefinite_bytes(value):
        raise DeserializeException("expected bytes")
    if len(value) != size:
        raise DeserializeException(
            f"Number of bytes mismatch. Expected {size} number of bytes, "
            f"but got {len(value)}"
        )
    return bytes(value)


def expect_list(value: Any) -> Any:
    """cborg's ``decodeListLenOrIndef``: an array, definite or indefinite."""
    from pycardano.serialization import IndefiniteList

    if not isinstance(value, (list, tuple, IndefiniteList)):
        raise DeserializeException("expected list len or indef")
    return value


def map_pairs(value: Any) -> Iterable[Tuple[Any, Any]]:
    """The pairs of a CBOR map in their encoded order, repeated keys included
    (cborg's ``decodeMapLenOrIndef``: "expected map len or indef")."""
    from pycardano.cbor import FrozenDict
    from pycardano.serialization import DuplicateKeyMap

    if type(value) is DuplicateKeyMap:
        return value.pairs
    if isinstance(value, (dict, FrozenDict)):
        return value.items()
    raise DeserializeException("expected map len or indef")


def _show_rational(value: Fraction) -> str:
    # Haskell's ``Show (Ratio Integer)``: ``showsPrec 8`` of each side, so a negative
    # numerator is in parentheses.
    n = str(value.numerator)
    if value.numerator < 0:
        n = f"({n})"
    return f"{n} % {value.denominator}"


def bounded_ratio(value: Any, unit: bool) -> Fraction:
    """A ``UnitInterval`` (``unit``) or a ``NonNegativeInterval`` below version 12:
    ``decodeRationalWithTag`` then ``boundRational`` (cardano-ledger-core
    ``BaseTypes.hs``). cbor2 decodes tag 30 into a reduced :class:`Fraction` and
    refuses a zero denominator and a pair that is not two integers itself; a value
    that is not tag 30 is refused here ("Expected tag"). The bounds: the reduced
    numerator in ``[0, 2^64 - 1]`` (and at most the denominator for a unit
    interval), the denominator at most ``2^64 - 1``."""
    if not decoding_cbor():
        return value
    if not isinstance(value, Fraction):
        raise DeserializeException("Expected tag")
    n, d = value.numerator, value.denominator
    if not (0 <= n <= WORD64_MAX and d <= WORD64_MAX) or (unit and n > d):
        raise DeserializeException(
            "An error occured while decoding BoundedRatio.\nError: "
            + _show_rational(value)
        )
    return value
