"""The Byron address decoder Haskell runs on an address in a transaction output.

When the header byte of an address is ``0x82`` (a CBOR array of two), Haskell's
``decodeAddrStateLenientT`` hands the whole buffer to ``decodeBootstrapAddress``
(cardano-ledger-core ``Cardano/Ledger/Address.hs:643-675, 695-704``), which runs
``decodeFull' byronProtVer`` of the Byron ledger's ``Address`` and fails with
``show`` of the ``DecoderError``. That decoder, at the pinned cardano-ledger
(8af7a3a9):

* ``Address`` = ``decodeCrcProtected`` (``eras/byron/ledger/impl/src/Cardano/Chain/
  Common/Address.hs:172-180``, ``CBOR.hs:97-98, 125-140``): a list of two, the CRC-protected
  bytes behind tag 24 (``decodeNestedCborBytes``, cardano-ledger-binary
  ``Decoding.hs:213-239``), a ``Word32`` CRC that must equal the CRC32 of those
  bytes, then ``decodeFull'`` of the bytes as the triple below;
* the triple ``(AddressHash Address', Attributes AddrAttributes, AddrType)``: a
  28-byte Blake2b-224 hash, the attributes and the address type;
* ``Attributes AddrAttributes`` (``AddrAttributes.hs:121-143``, ``Attributes.hs:
  213-235``): a ``Map Word8 LByteString`` whose keys must increase strictly; then,
  from the highest key down, key 1 must hold the CBOR of an ``HDAddressPayload``
  (canonical bytes) and key 2 the CBOR of a canonical ``Word32`` network magic;
  other keys are kept unparsed;
* ``AddrType`` (``AddrSpendingData.hs:108-113``): a canonical ``Word8``, 0
  (``ATVerKey``) or 2 (``ATRedeem``);
* nothing may follow the address (``decodeFull'``).

The error texts are cborg's and cardano-ledger-binary's, recorded from the
cardano-node 11.2.4 ledger libraries (``test_address_error_text.py``), with the
byte offsets cborg reports. The token reader below mirrors cborg's checks for the
few token kinds this decoder reads: a token whose head is cut short is "end of
input" at the token, a token of another kind is "expected ..." at the token, a
string whose payload is cut short is "end of input" where the payload starts.
"""

from __future__ import annotations

import zlib
from typing import Callable, Dict, NoReturn, Tuple

from pycardano.exception import DeserializeException

__all__ = ["decode_byron_address_cbor", "haskell_show_string"]

BYRON_ADDRESS_HEADER = 0x82
"""``headerByron`` (``Address.hs:546-552``): a list of two."""

_TRIPLE = "((AbstractHash Blake2b_224 Address'),(Attributes AddrAttributes),AddrType)"
_ADDRESS_HASH_SIZE = 28
_MAX_INT = (1 << 63) - 1

# GHC.Show.showLitChar: the names of the control characters below space.
_ASCII_NAMES = (
    "NUL SOH STX ETX EOT ENQ ACK a b t n v f r SO SI DLE DC1 DC2 DC3 DC4 NAK SYN "
    "ETB CAN EM SUB ESC FS GS RS US"
).split()


def haskell_show_string(s: str) -> str:
    """``show`` of a Haskell ``String`` (``GHC.Show.showLitString``).

    A ``ByteString`` shows as the string of its bytes as Latin-1 characters.
    """
    out = ['"']
    for i, c in enumerate(s):
        o = ord(c)
        nxt = s[i + 1] if i + 1 < len(s) else ""
        if c == '"':
            out.append('\\"')
        elif c == "\\":
            out.append("\\\\")
        elif o > 127:
            out.append(f"\\{o}")
            if nxt.isdigit() and nxt.isascii():
                out.append("\\&")
        elif o == 127:
            out.append("\\DEL")
        elif o >= 32:
            out.append(c)
        else:
            out.append("\\" + _ASCII_NAMES[o])
            if o == 14 and nxt == "H":  # "\SO" then "H" would read as "\SOH"
                out.append("\\&")
    out.append('"')
    return "".join(out)


def _show_bytes(b: bytes) -> str:
    return haskell_show_string(b.decode("latin-1"))


class _Failure(Exception):
    """cborg's ``DeserialiseFailure offset message``."""

    def __init__(self, offset: int, message: str):
        super().__init__(message)
        self.offset = offset
        self.message = message

    def show(self) -> str:
        return f"DeserialiseFailure {self.offset} {haskell_show_string(self.message)}"


def _minimal(value: int, ai: int) -> bool:
    if value < 24:
        return ai == value
    if value < 1 << 8:
        return ai == 24
    if value < 1 << 16:
        return ai == 25
    if value < 1 << 32:
        return ai == 26
    return ai == 27


class _Reader:
    """A cursor over one CBOR buffer that fails as cborg does."""

    def __init__(self, buf: bytes, offset: int = 0):
        self.buf = buf
        self.offset = offset

    def fail(self, message: str, offset: int = -1) -> NoReturn:
        raise _Failure(self.offset if offset < 0 else offset, message)

    def _head(self) -> Tuple[int, int, int, int]:
        """(major type, additional info, argument or -1, offset after the head)."""
        start, buf = self.offset, self.buf
        if start >= len(buf):
            self.fail("end of input")
        major, ai = buf[start] >> 5, buf[start] & 0x1F
        if ai < 24:
            return major, ai, ai, start + 1
        if ai < 28:
            end = start + 1 + (1 << (ai - 24))
            if end > len(buf):
                self.fail("end of input")
            return major, ai, int.from_bytes(buf[start + 1 : end], "big"), end
        return major, ai, -1, start + 1  # indefinite length, break or reserved

    def _count(self, major: int, expected: str) -> Tuple[int, int, int]:
        m, ai, value, end = self._head()
        # A string, list or map length is an ``Int``: cborg refuses one above
        # ``maxBound``, as a token of the wrong kind.
        if m != major or value < 0 or (major in (2, 4, 5) and value > _MAX_INT):
            self.fail(expected)
        return value, ai, end

    def tag(self) -> int:
        value, _, self.offset = self._count(6, "expected tag")
        return value

    def list_len(self) -> int:
        value, _, self.offset = self._count(4, "expected list len")
        return value

    def map_len(self) -> int:
        value, _, self.offset = self._count(5, "expected map len")
        return value

    def word(self, maximum: int, name: str, canonical: bool = False) -> int:
        value, ai, end = self._count(0, f"expected {name}")
        if value > maximum:
            self.fail(f"expected {name}")
        if canonical and not _minimal(value, ai):
            self.fail(f"non-canonical {name}")
        self.offset = end
        return value

    def bytes_(
        self, expected: str = "expected bytes", canonical: bool = False
    ) -> bytes:
        size, ai, end = self._count(2, expected)
        if canonical and not _minimal(size, ai):
            self.fail("non-canonical length prefix")
        if end + size > len(self.buf):
            self.fail("end of input", end)
        self.offset = end + size
        return self.buf[end : self.offset]


def _decode_full(label: str, data: bytes, decoder: Callable[[_Reader], object]):
    """``decodeFull'`` rendered as ``toCborError`` renders its ``DecoderError``
    (the ``Buildable`` text of cardano-ledger-binary ``DecoderError``)."""
    r = _Reader(data)
    try:
        value = decoder(r)
    except _Failure as e:
        raise _Rendered(
            f"Deserialisation failure while decoding {label}.\n"
            f"CBOR failed with error: {e.show()}"
        )
    if r.offset != len(data):
        # The "/n" is Haskell's own text.
        raise _Rendered(
            f"Found unexpected leftover bytes while decoding {label}./n"
            f"Leftover: {_show_bytes(data[r.offset:])}"
        )
    return value


class _Rendered(Exception):
    """An inner ``decodeFull`` failure, as the text ``toCborError`` fails with."""


def _attributes(r: _Reader) -> Dict[int, bytes]:
    count = r.map_len()
    entries = []
    previous = -1
    for _ in range(count):
        key = r.word(0xFF, "word8")
        value = r.bytes_()
        if key <= previous:
            r.fail("Canonicity violation while decoding Map")
        previous = key
        entries.append((key, value))
    # ``foldrM`` over the map's ascending list: the highest key is parsed first.
    for key, value in reversed(entries):
        try:
            if key == 1:
                _decode_full(
                    "HDAddressPayload", value, lambda x: x.bytes_(canonical=True)
                )
            elif key == 2:
                _decode_full(
                    "NetworkMagic",
                    value,
                    lambda x: x.word(0xFFFFFFFF, "word32", canonical=True),
                )
        except _Rendered as e:
            r.fail(str(e))
    return dict(entries)


def _triple(r: _Reader) -> Tuple[bytes, Dict[int, bytes], int]:
    if r.list_len() != 3:
        r.fail("expected list of length 3")
    root = r.bytes_("expected string")
    if len(root) != _ADDRESS_HASH_SIZE:
        r.fail(
            "An error occured while decoding AbstractHash.\n"
            "Error: Bytes not expected length"
        )
    attributes = _attributes(r)
    addr_type = r.word(0xFF, "word8", canonical=True)
    if addr_type not in (0, 2):
        r.fail(f"Found unknown tag {addr_type} while decoding AddrType")
    return root, attributes, addr_type


def _crc_protected(r: _Reader) -> Tuple[Tuple[bytes, Dict[int, bytes], int], int]:
    # The header byte 0x82 is the list of two ``enforceSize`` reads.
    r.offset = 1
    tag = r.tag()
    if tag != 24:
        r.fail(f"Found unknown tag {tag} while decoding decodeNestedCborTag")
    body = r.bytes_()
    expected = r.word(0xFFFFFFFF, "word32")
    actual = zlib.crc32(body) & 0xFFFFFFFF
    if actual != expected:
        r.fail(
            f"decodeCrcProtected, expected CRC {expected} was not the computed one, "
            f"which was {actual}"
        )
    try:
        triple = _decode_full(_TRIPLE, body, _triple)
    except _Rendered as e:
        r.fail(str(e))
    return triple, expected


def decode_byron_address_cbor(
    buf: bytes,
) -> Tuple[bytes, Dict[int, bytes], int, int]:
    """Decode the bytes of a Byron address as ``decodeBootstrapAddress`` does.

    Returns:
        The address root, the attributes (key to raw value bytes), the address
        type and the CRC.

    Raises:
        DeserializeException: with the text Haskell fails with, ``show`` of the
            ``DecoderError`` (``Address.hs:700-703``).
    """
    r = _Reader(buf)
    try:
        (root, attributes, addr_type), crc = _crc_protected(r)
    except _Failure as e:
        raise DeserializeException(
            f'DecoderErrorDeserialiseFailure "Address" ({e.show()})'
        ) from None
    if r.offset != len(buf):
        raise DeserializeException(
            f'DecoderErrorLeftover "Address" {_show_bytes(buf[r.offset:])}'
        )
    return root, attributes, addr_type, crc
