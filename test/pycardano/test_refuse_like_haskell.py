"""Decoders refuse what Haskell refuses: indefinite-length byte strings in ledger
byte fields, and malformed tag-30 rationals (M7.1.4d).

The stage-7 vectors of test/resources/haskell/ledger_oracle/conway_tx_decode.json
(see gen_conway_tx_vectors.py, "Stage 7") rewrite every byte string of the accepted
earlier vectors as an indefinite-length one, and put malformed rationals into pool
margins, parameter updates and committee quorums, with the verdict and text of the
cardano-node 11.2.4 ledger libraries. test_haskell_oracle_conway.py checks the
verdicts; this module checks the texts, and the rules behind them.

Haskell sources (cardano-ledger 8af7a3a9, cardano-ledger-binary unless named):

* ``Decoding/Decoder.hs:353-363`` (``decodeBytes``) and ``1376-1385``
  (``decodeByteArray``): definite-length only below version 12; cborg 0.2.10.0
  ``Codec/CBOR/Read.hs:1049-1058`` gives "expected bytes" and "expected string";
* ``Decoding/Decoder.hs:518-526`` (``decodeRationalWithoutTag``), ``Plain.hs:159-189``
  (``decodeRationalWithTag``, ``assertTag``), cardano-ledger-core
  ``BaseTypes.hs:394-428`` (``BoundedRatio``);
* cardano-ledger-core ``Metadata.hs:172`` (metadata bytes take indefinite strings);
  plutus-core's ``Data`` decoder takes them too.
"""

import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import pytest
from cbor2 import CBORTag

from pycardano import Transaction, TransactionId, VerificationKeyHash, _strict
from pycardano._strict import (
    DEFINITE_BYTES_UNTIL,
    EXPECTED_BYTES,
    EXPECTED_STRING,
    BigNum,
    IndefiniteBigNum,
    decode_context,
    decode_rational,
    definite_bytes,
    definite_text,
    url,
)
from pycardano.exception import DeserializeException
from pycardano.plutus import PlutusData
from pycardano.serialization import (
    IndefiniteByteString,
    IndefiniteTextString,
    _loads_scan,
    loads,
)
from pycardano.transaction import AssetName

from .test_address_error_text import _TX_FAILURE, read_haskell_string

VECTORS = json.loads(
    (
        Path(__file__).parent.parent
        / "resources"
        / "haskell"
        / "ledger_oracle"
        / "conway_tx_decode.json"
    ).read_text()
)["vectors"]
# The stage-7 rows of M7.1.4d. The other ``s7`` rows (genesis delegation, MIR and
# update proposals, M7.1.4e) and their texts are checked in test_haskell_pre_conway.py.
STAGE7_FAMILIES = (
    "s7 indefinite ",
    "s7 plutus ",
    "s7 metadata ",
    "s7 rational ",
    "s7 self-describe ",
)
STAGE7 = [v for v in VECTORS if v["name"].startswith(STAGE7_FAMILIES)]


def _haskell_text(vector) -> str:
    m = _TX_FAILURE.fullmatch(vector["haskell_error"])
    return read_haskell_string(m.group(1)) if m else vector["haskell_error"]


def _decode(vector):
    return Transaction.from_cbor(
        bytes.fromhex(vector["cbor"]),
        protocol_version=vector.get("protocol_version", 10),
    )


def test_stage7_rows_recorded():
    refused = [v for v in STAGE7 if not v["haskell_ok"]]
    texts = {_haskell_text(v) for v in refused}
    assert {EXPECTED_BYTES, EXPECTED_STRING, "expected integer"} <= texts
    # Every field position of the earlier stages, and the places Haskell accepts them.
    assert len([v for v in STAGE7 if v["name"].startswith("s7 indefinite")]) >= 130
    assert any(v["haskell_ok"] for v in STAGE7 if "plutus data" in v["name"])
    assert any(v["haskell_ok"] for v in STAGE7 if "metadata" in v["name"])
    # Text strings: ``Url`` and ``DnsName`` refuse an indefinite one, metadata text
    # takes it.
    text_rows = [v for v in STAGE7 if v["name"].startswith("s7 indefinite text")]
    assert any(not v["haskell_ok"] for v in text_rows)
    assert any(v["haskell_ok"] and "aux data" in v["name"] for v in text_rows)


# Inside a script reference (tag 24) Haskell decodes the script with
# ``decodeNestedCbor`` and reports its failure as the nested decode's whole error,
# offset included; pycardano reports the inner text alone.
_NESTED_SCRIPT = 'Script: DecoderErrorDeserialiseFailure "Script" (DeserialiseFailure '


# Tag 55799 outside of a rational: pycardano now keeps the tag under ``from_cbor``,
# so the field refuses it as it refuses any unexpected tag, with that field's own
# text (and, around the outputs, a TypeError), not cborg's. Verdict only here; the
# verdicts are checked in test_haskell_oracle_conway.py.
_UNEXPECTED_TAG_TEXT = {
    "s7 self-describe around the fee",
    "s7 self-describe around a tx id",
    "s7 self-describe around the outputs",
    "s7 self-describe around the transaction",
}


def test_self_describe_rows_recorded():
    names = {v["name"] for v in STAGE7 if not v["haskell_ok"]}
    assert _UNEXPECTED_TAG_TEXT <= names
    assert len([n for n in names if n.startswith("s7 self-describe")]) == 7


@pytest.mark.parametrize(
    "vector",
    [v for v in STAGE7 if v["name"] in _UNEXPECTED_TAG_TEXT],
    ids=lambda v: v["name"],
)
def test_stage7_self_describe_refused(vector):
    with pytest.raises(Exception):
        _decode(vector)


@pytest.mark.parametrize(
    "vector",
    [
        v
        for v in STAGE7
        if not v["haskell_ok"] and v["name"] not in _UNEXPECTED_TAG_TEXT
    ],
    ids=lambda v: v["name"],
)
def test_stage7_error_text_matches_haskell(vector):
    with pytest.raises(DeserializeException) as exc:
        _decode(vector)
    text = _haskell_text(vector)
    if text.startswith(_NESTED_SCRIPT):
        assert text.endswith(f'"{exc.value}")')
    else:
        assert str(exc.value) == text


# --- The version gate --------------------------------------------------------------


def _indefinite(payload: bytes) -> IndefiniteByteString:
    return IndefiniteByteString(payload, (1, len(payload) - 1))


def test_gate_refuses_below_version_12_on_the_decode_path():
    assert DEFINITE_BYTES_UNTIL == 12
    value = _indefinite(bytes(32))
    for version in (2, 9, 11):
        with decode_context(version):
            with pytest.raises(DeserializeException, match="^expected bytes$"):
                TransactionId.from_primitive(value)
            with pytest.raises(DeserializeException, match="^expected string$"):
                AssetName.from_primitive(value)


def test_gate_accepts_from_version_12():
    # pycardano decodes at most version 11; the gate itself follows Haskell's
    # ``ifDecoderVersionAtLeast (natVersion @12)``.
    with decode_context(11):
        token = _strict._DECODE_PROTOCOL_VERSION.set(12)
        try:
            assert TransactionId.from_primitive(_indefinite(bytes(32))) == bytes(32)
        finally:
            _strict._DECODE_PROTOCOL_VERSION.reset(token)


def test_gate_leaves_the_python_api_alone():
    # Outside of a CBOR decode, an IndefiniteByteString is just bytes.
    assert TransactionId.from_primitive(_indefinite(bytes(32))) == bytes(32)
    assert definite_bytes(_indefinite(b"ab")) == b"ab"


def test_gate_passes_definite_and_other_values():
    with decode_context(10):
        assert definite_bytes(b"ab") == b"ab"
        assert definite_bytes(123) == 123
        assert definite_bytes(None) is None


def test_text_gate_refuses_below_version_12_on_the_decode_path():
    # ``decodeString`` (``Decoding/Decoder.hs:1555-1561``) has the same gate as
    # ``decodeBytes``: cborg's definite-only ``decodeString`` below version 12.
    value = IndefiniteTextString("https://a", (1, 8))
    for version in (2, 9, 11):
        with decode_context(version):
            with pytest.raises(DeserializeException, match="^expected string$"):
                url(value)
            assert definite_text("https://a") == "https://a"
    with decode_context(11):
        token = _strict._DECODE_PROTOCOL_VERSION.set(12)
        try:
            assert url(value) == "https://a"
        finally:
            _strict._DECODE_PROTOCOL_VERSION.reset(token)
    # Outside of a CBOR decode, an IndefiniteTextString is just a str.
    assert definite_text(value) == "https://a"


@dataclass
class _Owner(PlutusData):
    CONSTR_ID = 0
    pkh: VerificationKeyHash
    blob: bytes


def test_plutus_data_takes_indefinite_bytes():
    # d8799f 5f 4e..4e ff 5f 41 01 41 02 ff ff: Constr 0 [pkh in chunks, h'0102' in chunks]
    pkh = bytes(range(28))
    raw = (
        b"\xd8\x79\x9f"
        + b"\x5f\x4e"
        + pkh[:14]
        + b"\x4e"
        + pkh[14:]
        + b"\xff"
        + b"\x5f\x41\x01\x41\x02\xff"
        + b"\xff"
    )
    owner = _Owner.from_cbor(raw)
    assert owner.pkh == pkh
    assert owner.blob == b"\x01\x02"
    assert owner.to_cbor() == raw
    # The context ends with the Plutus data: a ledger field refuses again.
    with decode_context(10):
        with pytest.raises(DeserializeException, match="^expected bytes$"):
            VerificationKeyHash.from_primitive(_indefinite(pkh))


# --- Tag-30 rationals --------------------------------------------------------------


@pytest.mark.parametrize(
    "content, text",
    [
        ([1, None], "expected integer"),
        ([None, 2], "expected integer"),
        ([1, True], "expected integer"),
        ([1.0, 2], "expected integer"),
        (["1/2", None], "expected integer"),
        ([Fraction(1, 2), 1], "expected integer"),
        ([IndefiniteBigNum(1), 2], "expected integer"),
        ([1, 2, None], "expected integer"),
        ([1, 2, 3], "Size mismatch when decoding Rational.\nExpected 2, but found 3."),
        ([], "Size mismatch when decoding Rational.\nExpected 2, but found 0."),
        ([1, 0], "Denominator cannot be zero"),
        ([1, BigNum(0)], "Denominator cannot be zero"),
        (1, "expected list len or indef"),
        (b"\x01", "expected list len or indef"),
        (None, "expected list len or indef"),
    ],
)
def test_decode_rational_refuses(content, text):
    with pytest.raises(DeserializeException) as exc:
        decode_rational(content, False)
    assert str(exc.value) == text


def test_decode_rational_accepts():
    assert decode_rational([1, 2], False) == Fraction(1, 2)
    assert decode_rational((2, 4), False) == Fraction(1, 2)
    assert decode_rational([-1, -2], False) == Fraction(1, 2)
    assert decode_rational([1, -2], False) == Fraction(-1, 2)
    assert decode_rational([BigNum(1 << 64), BigNum(1 << 65)], False) == Fraction(1, 2)


@pytest.mark.parametrize(
    "payload, text",
    [
        ("d81e8201f6", "expected integer"),
        ("d81e82c25f4101ff02", "expected integer"),
        ("d81e8201c25f4102ff", "expected integer"),
        (
            "d81e83010203",
            "Size mismatch when decoding Rational.\nExpected 2, but found 3.",
        ),
        ("d81e820100", "Denominator cannot be zero"),
        ("d81e01", "expected list len or indef"),
    ],
)
def test_loads_refuses_malformed_rationals_on_both_routes(payload, text):
    raw = bytes.fromhex(payload)
    for decode in (loads, _loads_scan):
        with pytest.raises(DeserializeException) as exc:
            decode(raw)
        assert str(exc.value) == text


def test_bignum_with_indefinite_bytes_on_both_routes():
    # Plutus data takes it; it remembers its encoding for the rational check.
    raw = bytes.fromhex("c25f4101ff")
    for decode in (loads, _loads_scan):
        value = decode(raw)
        assert value == 1 and type(value) is IndefiniteBigNum
    assert type(loads(bytes.fromhex("c24101"))) is BigNum
    assert loads(bytes.fromhex("d81e9f0102ff")) == Fraction(1, 2)


# A minimal Conway transaction: one input, one output, fee 1.
_TXIN = "825820" + "00" * 32 + "00"
_OUT = "82581d60" + "00" * 28 + "01"


def _tx(inputs_hex: str) -> bytes:
    return bytes.fromhex("84a300" + inputs_hex + "0181" + _OUT + "0201a0f5f6")


@pytest.mark.parametrize("tag_head", ["d819", "d81c", "d81d", "d90100"])
def test_reference_tags_stay_tags_on_both_routes(tag_head):
    # cbor2 resolves 25, 28, 29 and 256 (shared values, string references) and hands
    # back the value without its tag; cborg knows none of them, so a ledger decoder
    # meets a tag it does not expect. The 11.2.4 node refuses ``256(258([...]))`` as
    # inputs with "Expecteg tag 258 but got tag 256" (VNODE-526's oracle rows).
    raw = bytes.fromhex(tag_head + "8101")
    for decode in (loads, _loads_scan):
        value = decode(raw)
        assert isinstance(value, CBORTag) and value.tag == int(tag_head[2:], 16)
    with pytest.raises(DeserializeException):
        Transaction.from_cbor(_tx(tag_head + "d9010281" + _TXIN), protocol_version=9)
    assert Transaction.from_cbor(_tx("d9010281" + _TXIN), protocol_version=9)
