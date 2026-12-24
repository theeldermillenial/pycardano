"""Address decode errors carry Haskell's exact text.

The texts are the ones the Haskell ledger fails with, recorded from the
cardano-node 11.2.4 ledger libraries in
test/resources/haskell/ledger_oracle/conway_tx_decode.json (stage-5 vectors and
the address rows of the earlier stages; see gen_conway_tx_vectors.py). Haskell
reports a failed transaction as ``DecoderErrorDeserialiseFailure "Tx"
(DeserialiseFailure offset "<text>")``; the ``<text>`` is what the address decoder
``fail``s with, and pycardano raises a DeserializeException with that text.

Haskell sources (cardano-ledger 8af7a3a9):

* ``Cardano/Ledger/Address.hs`` (cardano-ledger-core): ``Show Header`` (543-544,
  ``showIntAtBase 2``, no leading zeros), ``decodeAddrStateLenientT`` (643-675: the
  header 0x82 selects the Byron decoder), ``ensureBufIsConsumed`` (678-692),
  ``decodeBootstrapAddress`` (695-704, ``fail $ show e``), ``decodeHash``
  (747-767), ``guardLength`` (791-802), ``failDecoding`` (828-830), the
  variable-length words (832-883), ``fromCborAccountAddress`` (913-916) and
  ``decodeAccountAddressT`` (938-955);
* the Byron ``Address`` decoder: ``eras/byron/ledger/impl/src/Cardano/Chain/Common/
  Address.hs:172-180``, ``CBOR.hs:97-98, 125-140`` (``decodeCrcProtected``),
  ``AddrAttributes.hs:121-143``, ``Attributes.hs:213-235``,
  ``AddrSpendingData.hs:108-113`` (``AddrType``); cardano-ledger-binary
  ``Decoding.hs:213-239`` (``decodeNestedCborTag``).
"""

import json
import re
from pathlib import Path

import pytest

from pycardano import Address, Transaction
from pycardano._byron_address import haskell_show_string
from pycardano._strict import decode_context, reward_account, show_header
from pycardano.exception import DeserializeException

VECTORS = json.loads(
    (
        Path(__file__).parent.parent
        / "resources"
        / "haskell"
        / "ledger_oracle"
        / "conway_tx_decode.json"
    ).read_text()
)["vectors"]

# GHC.Show.showLitString, read back: the escapes ``show`` of a String writes.
_NAMED = {
    name: code
    for code, name in enumerate(
        "NUL SOH STX ETX EOT ENQ ACK BEL BS HT LF VT FF CR SO SI DLE DC1 DC2 DC3 "
        "DC4 NAK SYN ETB CAN EM SUB ESC FS GS RS US SP".split()
    )
}
_NAMED["DEL"] = 127
_SINGLE = {"a": 7, "b": 8, "f": 12, "n": 10, "r": 13, "t": 9, "v": 11}
_SINGLE.update({'"': 34, "\\": 92, "'": 39})


def read_haskell_string(literal: str) -> str:
    """The String a Haskell string literal (as ``show`` writes it) stands for."""
    assert literal[0] == literal[-1] == '"'
    s, out, i = literal[1:-1], [], 0
    while i < len(s):
        if s[i] != "\\":
            out.append(s[i])
            i += 1
            continue
        i += 1
        if s[i] == "&":
            i += 1
        elif s[i] in _SINGLE:
            out.append(chr(_SINGLE[s[i]]))
            i += 1
        elif s[i].isdigit():
            j = i
            while j < len(s) and s[j].isdigit():
                j += 1
            out.append(chr(int(s[i:j])))
            i = j
        else:
            name = max((n for n in _NAMED if s.startswith(n, i)), key=len)
            out.append(chr(_NAMED[name]))
            i += len(name)
    return "".join(out)


_TX_FAILURE = re.compile(
    r'DecoderErrorDeserialiseFailure "Tx" \(DeserialiseFailure \d+ (".*")\)', re.S
)
_ADDRESS_TEXT = re.compile(
    r"Decoding (Header|Hash|Shelley Address|Addr|AccountAddress|SlotNo|TxIx|CertIx): "
    r"|Invalid header for the account address: "
    r'|DecoderError(DeserialiseFailure|Leftover) "Address" '
)
# The rows where a text string stands for an address: cborg's ``decodeByteArray``.
_TEXT_ADDRESS_ROWS = {
    "output address as bech32 text (bad checksum)",
    "output address as valid bech32 text",
    "output address as hex text",
    "withdrawal reward addr as text",
}


def _haskell_text(vector) -> str:
    """The text the decoder failed with, or "" for another kind of failure."""
    m = _TX_FAILURE.fullmatch(vector["haskell_error"])
    return read_haskell_string(m.group(1)) if m else ""


# Other items where address bytes are due (an indefinite-length byte string among
# them): cborg's ``decodeByteArray`` again.
_ITEM_ROWS = "s5 address item "

ADDRESS_ROWS = [
    v
    for v in VECTORS
    if not v["haskell_ok"]
    and (
        v["name"] in _TEXT_ADDRESS_ROWS
        or v["name"].startswith(_ITEM_ROWS)
        or _ADDRESS_TEXT.match(_haskell_text(v)) is not None
    )
]


def test_address_rows_cover_every_stage_5_rejection():
    rows = {v["name"] for v in ADDRESS_ROWS}
    stage5 = {v["name"] for v in VECTORS if v["name"].startswith("s5 ")}
    accepted = {v["name"] for v in VECTORS if v["haskell_ok"]}
    assert stage5 - accepted <= rows
    assert _TEXT_ADDRESS_ROWS <= rows
    items = {v["name"] for v in ADDRESS_ROWS if v["name"].startswith(_ITEM_ROWS)}
    assert len(items) == 14
    assert {_row(name) for name in items} == {"expected string"}
    assert len(rows) > 150


@pytest.mark.parametrize("vector", ADDRESS_ROWS, ids=lambda v: v["name"])
def test_address_error_text_is_haskells(vector):
    with pytest.raises(DeserializeException) as e:
        Transaction.from_cbor(
            bytes.fromhex(vector["cbor"]),
            protocol_version=vector.get("protocol_version", 10),
        )
    assert str(e.value) == _haskell_text(vector)


def _row(name: str) -> str:
    (v,) = [v for v in VECTORS if v["name"] == name]
    return _haskell_text(v)


def test_header_shows_without_leading_zeros():
    # Show Header: showIntAtBase 2 (Address.hs:543-544).
    assert show_header(0x02) == "0b10"
    assert show_header(0x00) == "0b0"
    assert show_header(0x82) == "0b10000010"
    assert _row("s5 shelley header 0x02") == (
        "Decoding Shelley Address: Invalid header. Unused bits are not suppose to "
        "be set: 0b10"
    )
    with decode_context(10):
        with pytest.raises(DeserializeException) as e:
            Address.from_primitive(bytes([0x0E]) + bytes(28))
    assert str(e.value) == _row("s5 shelley header 0x0e")


def test_lone_byron_header_fails_in_the_byron_decoder():
    # decodeAddrStateLenientT (Address.hs:659-660): header 0x82 is a Byron address,
    # and decodeBootstrapAddress fails with show of the DecoderError (701-702).
    text = (
        'DecoderErrorDeserialiseFailure "Address" (DeserialiseFailure 1 "end of input")'
    )
    assert _row("s5 byron lone header") == text
    for version in (4, 7, 10):
        with decode_context(version):
            with pytest.raises(DeserializeException) as e:
                Address.from_primitive(b"\x82")
        assert str(e.value) == text


def test_account_address_texts():
    # decodeAccountAddressT (Address.hs:938-955) at the CBOR decoder's
    # fromCborAccountAddress (913-916).
    cases = [
        (b"", "s5 withdrawal account empty"),
        (b"\xe1", "s5 withdrawal account header only"),
        (b"\x02" + bytes(28), "s5 withdrawal account header 0x02"),
        (b"\xe1" + bytes(27), "s5 withdrawal account 27-byte hash"),
        (b"\xe1" + bytes(29), "s5 withdrawal account trailing byte"),
    ]
    for raw, row in cases:
        with decode_context(10):
            with pytest.raises(DeserializeException) as e:
                reward_account(raw)
        assert str(e.value) == _row(row)
    assert _row("s5 withdrawal account header 0x02") == (
        "Invalid header for the account address: 0b10"
    )


@pytest.mark.parametrize(
    "s, shown",
    [
        # GHC.Show.showLitString: named control characters, "\SO\&H", numeric
        # escapes for characters above DEL with "\&" before a digit.
        ("\x00", '"\\NUL"'),
        ("\x0eH", '"\\SO\\&H"'),
        ("\x0eI", '"\\SOI"'),
        ('\x80\xff"\\\nA', '"\\128\\255\\"\\\\\\nA"'),
        ("\xc85", '"\\200\\&5"'),
        # Only an ASCII digit takes "\&" (Haskell's isDigit).
        ("\xc8\xb2", '"\\200\\178"'),
        ("\x7f1", '"\\DEL1"'),
        ("\x07\x08\t\n\x0b\x0c\r ", '"\\a\\b\\t\\n\\v\\f\\r "'),
    ],
)
def test_haskell_show_string(s, shown):
    assert haskell_show_string(s) == shown
    assert read_haskell_string(shown) == s
