"""Native scripts decoded as the Haskell node decodes them, at any nesting depth.

Haskell decodes a native script with ``DecCBOR (Annotator (TimelockRaw era))``
(cardano-ledger-allegra ``Scripts.hs:246-259``) and, below protocol version 3, with
Shelley's ``DecCBOR (Annotator (MultiSigRaw era))`` (cardano-ledger-shelley
``Scripts.hs:271-285``): a ``RequireMOf`` count is ``Int`` (``decodeInt``, "expected
int"), a slot is ``SlotNo`` (``decodeWord64``, "expected word"), and the sub-scripts are
``decodeStrictSeq`` of the same decoder (``decodeNoBytesTimelock``, ``Scripts.hs:289-291``)
with no nesting bound.

The rows in test/resources/haskell/ledger_oracle/native_script_decode.json carry the
answers of the pinned cardano-node 11.2.4 ledger oracle for native scripts at those
bounds and nested 2000 and 15000 deep, in every place a transaction carries one: the
witness set (key 1), the ``[metadata, scripts]`` and tag-259 auxiliary data, and the
reference scripts of an output and of the collateral return. 168 rows were frozen
from vibe-node's oracle goldens; 30 ``conway probe`` rows (the sub-script list as a
map, under tag 258 or as bytes, a bool or a bignum count or slot, non-minimal integers,
indefinite-length arrays) were asked of the same oracle image (see the file's
``description``). The answers are frozen, so these tests need neither Docker nor the
oracle.
"""

import json
import re
from hashlib import blake2b
from pathlib import Path
from test.pycardano.test_address_error_text import read_haskell_string

import pytest

from pycardano import Transaction
from pycardano import nativescript as ns
from pycardano import serialization
from pycardano.exception import DeserializeException
from pycardano.nativescript import (
    InvalidBefore,
    InvalidHereAfter,
    NativeScript,
    ScriptAll,
    ScriptAny,
    ScriptNofK,
    ScriptPubkey,
)
from pycardano.serialization import IndefiniteList, dumps, original_cbor

VECTORS_FILE = (
    Path(__file__).parent.parent
    / "resources"
    / "haskell"
    / "ledger_oracle"
    / "native_script_decode.json"
)
VECTORS = json.loads(VECTORS_FILE.read_text())
ROWS = VECTORS["rows"]
PINNED_IMAGE = "sha256:0d75268a21b0d6b1be8c1976c1e2716e454c3d78e5931f2dcd16845bba9ab30f"

# The leaf of the deep rows: RequireSignature of the key hash b0 b1 ... cb.
_SIG = b"\x82\x00\x58\x1c" + bytes((0xB0 + i) % 256 for i in range(28))

# Two refusals give a text other than Haskell's (the verdicts agree, text only):
#
# * a reference script: Haskell decodes the tag-24 bytes with a nested decoder and
#   wraps its failure (``Script: DecoderErrorDeserialiseFailure "Script" (...)``); the
#   fork gives the inner text alone;
# * tag-259 auxiliary data: the fork's ``AuxiliaryData`` tries each form and reports
#   "Couldn't parse auxiliary data: ..." when none fits.
_NESTED = re.compile(
    r'Script: DecoderErrorDeserialiseFailure "Script" '
    r"\(DeserialiseFailure \d+ (\".*\")\)",
    re.S,
)
_AUX_WRAPPED = "Couldn't parse auxiliary data: "

_PREFIX = '"Tx" (DeserialiseFailure '


def _raw(row) -> bytes:
    if "depth" in row:
        return (
            bytes.fromhex(row["prefix"])
            + b"\x82\x01\x81" * row["depth"]
            + _SIG
            + bytes.fromhex(row["suffix"])
        )
    return bytes.fromhex(row["cbor"])


def _haskell_text(row) -> str:
    err = row["error"]
    assert err.startswith("DecoderErrorDeserialiseFailure " + _PREFIX), err
    rest = err[len("DecoderErrorDeserialiseFailure " + _PREFIX) : -1]
    offset, _, literal = rest.partition(" ")
    assert offset.isdigit(), err
    return read_haskell_string(literal)


@pytest.fixture(params=["hooked", "scan"])
def route(request, monkeypatch):
    """Both decode routes: the single cbor2 pass with decode hooks (the cbor2 fork)
    and the byte scan after a stock cbor2 decode."""
    if request.param == "scan":
        monkeypatch.setattr(serialization, "_HAS_DECODE_HOOKS", False)
    elif not serialization._HAS_DECODE_HOOKS:
        pytest.skip("the installed cbor2 has no decode hooks")
    return request.param


def _decode(row) -> Transaction:
    return Transaction.from_cbor(_raw(row), protocol_version=row["protocol_version"])


def _ids(rows):
    return [pytest.param(r, id=r["name"]) for r in rows]


def test_the_rows_are_the_pinned_oracles():
    assert VECTORS["oracle"] == {
        "image_id": PINNED_IMAGE,
        "target": "cardano-node 11.2.4",
    }
    assert len(ROWS) == 198 and len({r["name"] for r in ROWS}) == 198
    assert sum(r["ok"] for r in ROWS) == 70
    assert sum(r["name"].startswith("conway probe ") for r in ROWS) == 30
    deep = [r for r in ROWS if "depth" in r]
    assert sorted({r["depth"] for r in deep}) == [2000, 15000] and len(deep) == 10
    assert all(r["ok"] for r in deep)
    for r in deep:
        assert blake2b(_raw(r), digest_size=32).hexdigest() == r["cbor_blake2b"]


def _fork_text_matches(row, text: str) -> bool:
    haskell = _haskell_text(row)
    nested = _NESTED.fullmatch(haskell)
    if nested is not None:
        return text == read_haskell_string(nested.group(1))
    if row["name"].endswith(", aux alonzo"):
        return text.startswith(_AUX_WRAPPED)
    return text == haskell


@pytest.mark.parametrize("row", _ids(ROWS))
def test_verdict_is_haskells(row, route):
    if row["ok"]:
        _decode(row)
        return
    with pytest.raises(DeserializeException) as exc:
        _decode(row)
    assert _fork_text_matches(row, str(exc.value))


def test_the_text_rules_are_used():
    refused = [r for r in ROWS if not r["ok"]]
    nested = [r for r in refused if _NESTED.fullmatch(_haskell_text(r))]
    aux = [r for r in refused if r["name"].endswith(", aux alonzo")]
    assert (len(refused), len(nested), len(aux)) == (128, 26, 25)


def _scripts(tx: Transaction):
    """The memoized native scripts of ``tx``: the witness set's and the reference
    scripts' (Haskell hashes these over their original bytes)."""
    out = list(tx.transaction_witness_set.native_scripts or [])
    outputs = list(tx.transaction_body.outputs)
    if tx.transaction_body.collateral_return is not None:
        outputs.append(tx.transaction_body.collateral_return)
    for o in outputs:
        script = getattr(o, "script", None)
        if isinstance(script, NativeScript):
            out.append(script)
    return out


ACCEPTED = [r for r in ROWS if r["ok"]]


@pytest.mark.parametrize("row", _ids(ACCEPTED))
def test_accepted_rows_keep_haskells_bytes(row, route):
    raw = _raw(row)
    tx = _decode(row)
    # ``txIdTxBody``: blake2b-256 of the body's original bytes.
    body = original_cbor(tx.transaction_body)
    assert blake2b(body, digest_size=32).hexdigest() == row["txid"]
    for script in _scripts(tx):
        kept = original_cbor(script)
        assert kept is not None and kept in raw
    if "depth" in row:
        # Held off (no verdict): ``Transaction.id`` and ``to_cbor`` check a memoized
        # value by encoding it again, and ``validate`` and the encoder still recurse
        # once per nesting level.
        return
    assert str(tx.id) == row["txid"]
    if "reencode_blake2b" not in row:  # the probe rows
        return
    reencoded = tx.to_cbor()
    assert len(reencoded) == row["reencode_len"]
    assert blake2b(reencoded, digest_size=32).hexdigest() == row["reencode_blake2b"]


# --- any depth ----------------------------------------------------------------------


def _nested(kind: str, depth: int) -> bytes:
    """A script nested ``depth`` deep through ``kind`` sub-script lists."""
    head, tail = {
        "all": (b"\x82\x01\x81", b""),
        "any": (b"\x82\x02\x81", b""),
        "mof": (b"\x83\x03\x01\x81", b""),
        "all indefinite": (b"\x82\x01\x9f", b"\xff"),
        "indefinite all": (b"\x9f\x01\x81", b"\xff"),
    }[kind]
    return head * depth + _SIG + tail * depth


_KINDS = {
    "all": ScriptAll,
    "any": ScriptAny,
    "mof": ScriptNofK,
    "all indefinite": ScriptAll,
    "indefinite all": ScriptAll,
}


@pytest.mark.parametrize("kind", list(_KINDS))
def test_native_scripts_have_no_nesting_limit(kind, route):
    raw = _nested(kind, 15000)
    script = NativeScript.from_cbor(raw)
    assert original_cbor(script) == raw
    depth = 0
    while not isinstance(script, ScriptPubkey):
        assert type(script) is _KINDS[kind] and len(script.native_scripts) == 1
        if kind == "mof":
            assert script.n == 1
        script = script.native_scripts[0]
        depth += 1
    assert depth == 15000
    assert bytes(script.key_hash) == _SIG[4:]


def test_python_values_have_no_nesting_limit():
    # ``from_primitive`` outside a CBOR decode, and the primitive back (compared as
    # bytes: comparing 15000-deep lists recurses in CPython before 3.12).
    value = [0, _SIG[4:]]
    for _ in range(15000):
        value = [1, [value]]
    script = NativeScript.from_primitive(value)
    assert ns._primitive_cbor(script.to_primitive()) == _nested("all", 15000)
    assert script._dedup_cbor() == _nested("all", 15000)


def test_the_primitive_is_the_recursive_one():
    # ``_encode`` gives what ``CBORSerializable._to_primitive`` gives.
    kh = ScriptPubkey.from_primitive([0, _SIG[4:]]).key_hash
    script = ScriptAll(
        [
            ScriptPubkey(kh),
            ScriptAny(IndefiniteList([InvalidBefore(5), ScriptPubkey(kh)])),
            ScriptNofK(-2, [InvalidHereAfter(7)]),
            ScriptAll(tuple([ScriptPubkey(kh)])),
        ]
    )
    reference = serialization.CBORSerializable._to_primitive(script)
    assert script.to_primitive() == reference
    assert type(script.to_primitive()[1][1][1]) is IndefiniteList
    assert type(script.to_primitive()[1][3][1]) is tuple
    assert NativeScript.from_cbor(script.to_cbor()).to_cbor() == script.to_cbor()
    # The witness set's de-duplication key: the bytes ``dumps`` gives.
    for s in [script, *script.native_scripts, ScriptNofK(1 << 70, []), ScriptAll([])]:
        assert s._dedup_cbor() == dumps(s.to_primitive())


# --- Haskell's field and list decoders ----------------------------------------------

_SEQ_NOT_A_LIST = [
    ("a map", b"\x82\x01\xa1" + _SIG + b"\x00"),
    ("tag 258", b"\x82\x01\xd9\x01\x02\x81" + _SIG),
    ("bytes", b"\x82\x01\x41\x00"),
    ("an integer", b"\x82\x01\x00"),
]


@pytest.mark.parametrize(
    "raw", [pytest.param(raw, id=name) for name, raw in _SEQ_NOT_A_LIST]
)
@pytest.mark.parametrize("version", [2, 9])
def test_sub_scripts_are_a_list(raw, version):
    # ``decodeStrictSeq`` reads ``decodeListLenOrIndef``: anything but an array is
    # refused (cborg: "expected list len or indef"). The fork took a map's keys.
    with pytest.raises(DeserializeException, match="^expected list len or indef$"):
        NativeScript.from_cbor(raw, protocol_version=version)


@pytest.mark.parametrize(
    "raw, text",
    [
        (b"\x83\x03\xf5\x80", "expected int"),  # a bool
        (b"\x83\x03\xc2\x41\x01\x80", "expected int"),  # a bignum, whatever its value
        (b"\x82\x04\xc2\x41\x01", "expected word"),
        (b"\x82\x05\x61a", "expected word"),  # text
        (b"\x82\x04\xf4", "expected word"),
    ],
)
def test_counts_and_slots_are_cborgs(raw, text):
    with pytest.raises(DeserializeException, match=f"^{text}$"):
        NativeScript.from_cbor(raw)


def test_non_minimal_integers_are_taken():
    # cborg's ``decodeInt`` and ``decodeWord64`` take any head width.
    script = NativeScript.from_cbor(b"\x83\x03\x1b" + (1).to_bytes(8, "big") + b"\x80")
    assert script.n == 1
    slot = NativeScript.from_cbor(b"\x82\x04\x1b" + (5).to_bytes(8, "big"))
    assert slot.before == 5


def test_the_first_failure_is_haskells():
    # Depth first, left to right: the count before the sub-scripts, an inner script
    # before the outer script's size.
    bad_inner = b"\x82\x04\x20"  # [4, -1]
    with pytest.raises(DeserializeException, match="^expected int$"):
        NativeScript.from_cbor(b"\x83\x03\xf5\x81" + bad_inner)
    with pytest.raises(DeserializeException, match="^expected word$"):
        NativeScript.from_cbor(b"\x83\x01\x81" + bad_inner + b"\x00")
    with pytest.raises(DeserializeException, match="Sum TimelockRaw"):
        NativeScript.from_cbor(b"\x83\x01\x81" + _SIG + b"\x00")


# --- mutation checks: each Haskell rule is load-bearing ------------------------------


def _disagreements():
    out = []
    for row in ROWS:
        try:
            _decode(row)
            ok = True
        except DeserializeException:
            ok = False
        except RecursionError:
            ok = False
        if ok != row["ok"]:
            out.append(row["name"])
    return out


@pytest.mark.parametrize(
    "mutant, caught",
    [
        ("count not checked", "conway native script mof int max + 1, witness key 1"),
        ("slot not checked", "conway native script start negative, aux alonzo"),
        ("shelley count not checked", "shelley mof bignum, witness key 1"),
        ("recursive decode", "conway native script nested 2000, witness key 1"),
        ("recursive primitive", "conway native script nested 15000, witness key 1"),
    ],
)
def test_mutant_is_caught(mutant, caught, monkeypatch):
    assert not _disagreements()
    if mutant == "count not checked":
        monkeypatch.setattr(ns, "cborg_int64", lambda v: v)
    elif mutant == "slot not checked":
        monkeypatch.setattr(ns, "cborg_word", lambda v: v)
    elif mutant == "shelley count not checked":
        monkeypatch.setattr(ns, "cborg_int64", lambda v: v)
    elif mutant == "recursive decode":
        iterative = ns._decode

        def recursive(value):
            # Sub-scripts on the call stack, as the fork decoded them before.
            frame = ns._open(value, True)
            if frame.cls is not ScriptAll or not isinstance(frame.values[0], list):
                return iterative(value)
            return ScriptAll([recursive(s) for s in frame.values[0]])

        monkeypatch.setattr(ns, "_decode", recursive)
    elif mutant == "recursive primitive":
        monkeypatch.setattr(
            NativeScript,
            "_to_primitive",
            serialization.CBORSerializable._to_primitive,
        )
    assert caught in _disagreements()


def test_the_python_span_reader_has_no_nesting_limit():
    # With a stock cbor2 the original bytes of a part are found by a pure-Python
    # reader of item boundaries, which must take any depth too.
    for row in ROWS:
        raw = _raw(row)
        assert serialization._py_item_end(raw, 0) == len(raw)
        if serialization._TokenReader is not None:
            assert serialization.CBORSpans(raw).end(0) == len(raw)
    deep = b"\x9f" * 20000 + b"\xd8\x18\x5f\x41\x00\xff" + b"\xff" * 20000
    assert serialization._py_item_end(deep + b"\x00", 0) == len(deep)
    assert serialization._py_item_end(b"\xa1" * 20000 + b"\x00" * 20001, 0) == 40001
