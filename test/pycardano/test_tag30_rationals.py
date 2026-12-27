"""Tag-30 rationals read over their element heads, as Haskell reads them (vibe-node
M7.1.4d, VNODE-686).

The ledger reads a ``BoundedRatio`` (a pool margin, a committee threshold, the voting
thresholds, protocol-parameter ratios) below protocol version 12 with
cardano-ledger-binary's ``decodeRationalWithTag`` (``Plain.hs:159-168``, through
``BoundedRatio``'s ``decCBOR``, cardano-ledger-core ``BaseTypes.hs:387-428``):
``assertTag 30`` (``Plain.hs:180-189``), a definite or indefinite array, exactly two
elements through cborg's ``decodeInteger`` and a denominator other than zero. The
decoder is the same at every version below 12, so a pre-Conway pool margin reads as
a Conway one. ``decodeInteger`` takes a bignum under the one-byte tag heads ``0xc2``
and ``0xc3`` only: under ``d8 02``, ``d9 00 02`` or ``da 00 00 00 02`` the element is
"expected integer".

pycardano's own tag-30 decoder saw the elements after cbor2 had resolved their tags,
so it took those bignums. With the cbor2 fork's 6.3.0.post1 release, cbor2's tag 30
decides instead (``_CBOR2_READS_RATIONALS``). Evidence:
test/resources/haskell/ledger_oracle/conway_rationals_tag_heads.json, the pinned
11.2.4 ledger oracle's answers (image ID in the file).
"""

import json
import re
from fractions import Fraction
from hashlib import blake2b
from pathlib import Path

import pytest

from pycardano import Transaction
from pycardano.exception import DeserializeException
from pycardano.serialization import (
    _CBOR2_READS_RATIONALS,
    _HAS_DECODE_HOOKS,
    _loads_scan,
    loads,
)

VECTORS = json.loads(
    (
        Path(__file__).parent.parent
        / "resources"
        / "haskell"
        / "ledger_oracle"
        / "conway_rationals_tag_heads.json"
    ).read_text()
)
ROWS = VECTORS["rows"]
REFUSED = [r for r in ROWS if not r["haskell"]["ok"]]
ACCEPTED = [r for r in ROWS if r["haskell"]["ok"]]
_FAILURE_TEXT = re.compile(r'DeserialiseFailure \d+ "(.*)"\)$', re.S)

# Stock cbor2 reads tag 30 as ``Fraction(*value)``, so pycardano keeps its own tag-30
# decoder there (``decode_rational``), which cannot see an element's head form.
needs_cbor2_fork = pytest.mark.xfail(
    not _CBOR2_READS_RATIONALS,
    reason="the installed cbor2 does not read tag 30 over the element heads",
    strict=True,
)


@pytest.mark.skipif(
    not _HAS_DECODE_HOOKS, reason="stock cbor2: the head checks are strict xfails"
)
def test_the_cbor2_fork_reads_rationals_itself():
    # The fork's cbor2 (recognised by its decode hooks; the project pins its
    # 6.3.0.post1 release) must pass the import-time probe. If the probe stopped
    # recognising it, the head checks below would turn into xfails and the suite
    # would stay green while Transaction.from_cbor accepted the 26 rows Haskell
    # refuses.
    assert _CBOR2_READS_RATIONALS


def test_the_vectors_are_the_pinned_oracles():
    assert VECTORS["oracle"]["image_id"] == (
        "sha256:0d75268a21b0d6b1be8c1976c1e2716e454c3d78e5931f2dcd16845bba9ab30f"
    )
    assert VECTORS["oracle"]["target"] == "cardano-node 11.2.4"
    assert len(REFUSED) == 26
    assert {r["version"] for r in ROWS} == {9}


def _haskell_text(row) -> str:
    match = _FAILURE_TEXT.search(row["haskell"]["error"])
    assert match, row["haskell"]["error"]
    return match.group(1).replace("\\n", "\n")


@needs_cbor2_fork
@pytest.mark.parametrize("row", REFUSED, ids=[r["name"] for r in REFUSED])
def test_a_bignum_under_a_longer_tag_head_is_refused(row):
    with pytest.raises(DeserializeException) as refusal:
        Transaction.from_cbor(bytes.fromhex(row["tx"]), protocol_version=row["version"])
    assert str(refusal.value) == _haskell_text(row) == "expected integer"


@pytest.mark.parametrize("row", ACCEPTED, ids=[r["name"] for r in ACCEPTED])
def test_rationals_haskell_accepts_still_decode(row):
    raw = bytes.fromhex(row["tx"])
    tx = Transaction.from_cbor(raw, protocol_version=row["version"])
    assert tx.id.payload.hex() == row["haskell"]["txid"]
    assert tx.to_cbor() == raw


# A pre-Conway transaction holding one pool registration whose margin is 1/20
# (``d81e820114``): the pool margin row of the vectors without Conway's set tags, as
# ``[body, witnesses, isValid, auxiliary data]`` (Alonzo, Babbage) and, with a TTL, as
# ``[body, witnesses, auxiliary data]`` (Shelley to Mary).
_POOL_CERT = (
    "04818a03581c" + bytes(range(0x50, 0x6C)).hex() + "5820"
    "606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f"
    "1a1dcd65001a1443fd00"
    + "{margin}"
    + "581de0"
    + bytes(range(0x70, 0x8C)).hex()
    + "81581c"
    + bytes(range(0x70, 0x8C)).hex()
    + "838400190bb9440a000001f68301f67172656c61792e6578616d706c652e636f6d"
    "82026f7372762e6578616d706c652e636f6d"
    "82781a68747470733a2f2f6578616d706c652e636f6d2f612e6a736f6e"
    "5820" + bytes(range(0xB0, 0xD0)).hex()
)
_BODY = (
    "0081825820" + bytes(range(0xE0, 0x100)).hex() + "00"
    "018182581d60" + bytes(range(0xE1, 0xFD)).hex() + "1a004c4b40"
    "021a00030d40"
)


def _pre_conway_tx(version: int, margin: str) -> bytes:
    if version < 5:
        return bytes.fromhex(
            "83a5" + _BODY + "031a00989680" + _POOL_CERT.format(margin=margin) + "a0f6"
        )
    return bytes.fromhex("84a4" + _BODY + _POOL_CERT.format(margin=margin) + "a0f5f6")


PRE_CONWAY_VERSIONS = [2, 3, 4, 5, 6, 7, 8]
LONGER_BIGNUM_HEADS = {
    "numerator d8 02": "d81e82d802410114",
    "denominator d9 00 02": "d81e8201d900024114",
    "numerator da 00 00 00 02": "d81e82da00000002410114",
    "indefinite, denominator d8 02": "d81e9f01d8024114ff",
}


@needs_cbor2_fork
@pytest.mark.parametrize("version", PRE_CONWAY_VERSIONS)
@pytest.mark.parametrize(
    "margin", LONGER_BIGNUM_HEADS.values(), ids=list(LONGER_BIGNUM_HEADS)
)
def test_pre_conway_pool_margin_with_a_longer_bignum_head_is_refused(version, margin):
    with pytest.raises(DeserializeException, match="^expected integer$"):
        Transaction.from_cbor(_pre_conway_tx(version, margin), protocol_version=version)


@pytest.mark.parametrize("version", PRE_CONWAY_VERSIONS)
@pytest.mark.parametrize(
    "margin, value",
    [
        ("d81e820114", Fraction(1, 20)),
        ("d81e82c2410114", Fraction(1, 20)),  # bignums under the one-byte head
        ("d81e8201c24114", Fraction(1, 20)),
        ("d81e9f0114ff", Fraction(1, 20)),  # indefinite
        ("d9001e820114", Fraction(1, 20)),  # a longer head on tag 30 itself
        ("d81e82180114", Fraction(1, 20)),  # a non-minimal numerator head
    ],
)
def test_pre_conway_pool_margin_still_decodes(version, margin, value):
    raw = _pre_conway_tx(version, margin)
    tx = Transaction.from_cbor(raw, protocol_version=version)
    assert tx.transaction_body.certificates[0].pool_params.margin == value
    assert tx.to_cbor() == raw
    body = raw[1:-2] if version < 5 else raw[1:-3]
    assert tx.id.payload == blake2b(body, digest_size=32).digest()


@needs_cbor2_fork
@pytest.mark.parametrize(
    "payload",
    ["d81e82d802410102", "d81e8201d900024102", "d81e82da00000002410101"],
)
def test_loads_refuses_a_longer_bignum_head_on_both_routes(payload):
    for decode in (loads, _loads_scan):
        with pytest.raises(DeserializeException) as refusal:
            decode(bytes.fromhex(payload))
        assert str(refusal.value) == "expected integer"
