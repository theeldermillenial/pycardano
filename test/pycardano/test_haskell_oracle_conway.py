"""Differential tests: pycardano's decode verdicts against the Haskell ledger.

The vectors in test/resources/haskell/ledger_oracle/conway_tx_decode.json are
hand-built Conway transactions with the Haskell ledger's answer for each one,
recorded from the cardano-node 11.2.4 ledger libraries (see
gen_conway_tx_vectors.py next to the JSON). The answers are frozen, so these
tests need neither Docker nor the oracle.

For every vector pycardano must accept exactly when Haskell accepts, decoding at
the vector's protocol version. For every vector Haskell accepts, the tx id
pycardano computes must equal Haskell's tx id (blake2b-256 of the original body
bytes), the transaction must re-encode byte for byte, and for the stage-2 vectors
the witness set, auxiliary data, datum and native script hashes must be the ones
Haskell takes over the original bytes.

Rows pycardano still gets wrong are listed below with the number of the fix
that resolves them, from the ranked list in the vibe-node pycardano audit
(2026-12-22, section 5). They are strict xfails: once a fix lands, the row
passes, the xfail fails, and the row must be removed from the list.
"""

import json
from hashlib import blake2b
from pathlib import Path

import pytest

from pycardano import Transaction
from pycardano.plutus import datum_hash
from pycardano.serialization import dumps

VECTORS_FILE = (
    Path(__file__).parent.parent
    / "resources"
    / "haskell"
    / "ledger_oracle"
    / "conway_tx_decode.json"
)
VECTORS = json.loads(VECTORS_FILE.read_text())["vectors"]

# Audit fix numbers: 1 original bytes (MemoBytes), 2 fixed-size bytes, 3 governance
# actions, 4 record arity, 5 bytes only where the CDDL says bytes, 6 integer
# domains, 7 sets and maps, 8 value invariants, 9 addresses, 10 pool registration
# and URL bounds.

# Every row of the audit's fixes 1 to 13 is resolved. The stage-4 rows below wait
# for the fix of the review defect named (1 repeated keys in Plutus data, metadata
# and redeemers; 2 repeated keys before version 9; 3 the transaction array; 4 the
# redeemer index and tag; 5 the update field in Conway; 6 Plutus data bounds; 7
# metadata bounds).
PENDING_VERDICT: dict = {
    "s4 babbage datum map repeated key": "review defect 1",
    "s4 babbage metadata bytes 65": "review defect 7",
    "s4 babbage metadata label repeated": "review defect 2",
    "s4 babbage mint repeated asset name": "review defect 2",
    "s4 babbage mint repeated policy": "review defect 2",
    "s4 babbage output multiasset repeated policy": "review defect 2",
    "s4 babbage tx 3 elements with aux data": "review defect 3",
    "s4 babbage withdrawals repeated account": "review defect 2",
    "s4 body update field": "review defect 5",
    "s4 datum bignum 65 bytes": "review defect 6",
    "s4 datum bignum tag non-minimal head": "review defect 6",
    "s4 datum bytes 65": "review defect 6",
    "s4 datum bytes 65 inside constr": "review defect 6",
    "s4 datum constr holding map with repeated key": "review defect 1",
    "s4 datum indefinite bytes chunk 65": "review defect 6",
    "s4 datum indefinite map repeated key": "review defect 1",
    "s4 datum map key that repeats inside": "review defect 1",
    "s4 datum map repeated key": "review defect 1",
    "s4 datum map repeated key interleaved": "review defect 1",
    "s4 datum nested map repeated key": "review defect 1",
    "s4 datum self-described": "review defect 6",
    "s4 datum tag 102 constructor 2^64": "review defect 6",
    "s4 datum tag 102 constructor as bignum": "review defect 6",
    "s4 datum tag 102 constructor negative": "review defect 6",
    "s4 datum tag 102 fields not a list": "review defect 6",
    "s4 datum tag 102 holding a map": "review defect 6",
    "s4 datum tag 102 one element": "review defect 6",
    "s4 datum tag 102 three elements": "review defect 6",
    "s4 datum tag 121 holding a map": "review defect 6",
    "s4 datum tag 121 holding an int": "review defect 6",
    "s4 datum tag 128": "review defect 6",
    "s4 datum tag 1401": "review defect 6",
    "s4 datum tag 200": "review defect 6",
    "s4 datum tag 24": "review defect 6",
    "s4 datum tag 258": "review defect 6",
    "s4 datum true": "review defect 6",
    "s4 inline datum bytes 65": "review defect 6",
    "s4 inline datum map repeated key": "review defect 1",
    "s4 inline datum tag 200": "review defect 6",
    "s4 mary tx with metadata": "review defect 3",
    "s4 metadata alonzo form nested map repeated key": "review defect 1",
    "s4 metadata alonzo form text 65 bytes": "review defect 7",
    "s4 metadata array form text 65 bytes": "review defect 7",
    "s4 metadata bignum 1": "review defect 7",
    "s4 metadata bytes 65": "review defect 7",
    "s4 metadata float": "review defect 7",
    "s4 metadata indefinite bytes 65": "review defect 7",
    "s4 metadata indefinite text 65 bytes": "review defect 7",
    "s4 metadata label bignum": "review defect 7",
    "s4 metadata label negative": "review defect 7",
    "s4 metadata map in list repeated key": "review defect 1",
    "s4 metadata map key text 65 bytes": "review defect 7",
    "s4 metadata nested map repeated key": "review defect 1",
    "s4 metadata nested text 65 bytes": "review defect 7",
    "s4 metadata null": "review defect 7",
    "s4 metadata self-described": "review defect 7",
    "s4 metadata tag": "review defect 7",
    "s4 metadata text 65 UTF-8 bytes": "review defect 7",
    "s4 metadata text 65 bytes": "review defect 7",
    "s4 metadata true": "review defect 7",
    "s4 redeemer data bytes 65": "review defect 6",
    "s4 redeemer data map repeated key": "review defect 1",
    "s4 redeemer list data tag 200": "review defect 6",
    "s4 redeemer list index 2^32": "review defect 4",
    "s4 redeemer map index 2^32": "review defect 4",
    "s4 redeemer map index as bignum": "review defect 4",
    "s4 redeemer map tag as bool": "review defect 4",
    "s4 redeemers map repeated key, different data": "review defect 1",
    "s4 shelley metadata text 65 bytes": "review defect 3",
    "s4 shelley tx with is-valid flag": "review defect 3",
    "s4 shelley tx with metadata": "review defect 3",
    "s4 tx 3 elements ending in false": "review defect 3",
    "s4 tx 3 elements ending in true": "review defect 3",
    "s4 tx 3 elements with aux data": "review defect 3",
    "s4 tx indefinite 3 elements with aux data": "review defect 3",
}
PENDING_TXID: dict = {}
PENDING_REENCODE = {"s4 tx 3 elements with null aux data": "review defect 3"}

# Haskell accepts, pycardano refuses, and the refusal is kept on purpose for now:
# pycardano's decoder rejects every map with a repeated key (feat/cbor2-indefinite),
# while Haskell's redeemer map decoder keeps the last entry for a repeated key
# (``Map.fromList``, cardano-ledger-alonzo ``TxWits.hs:588-595``).
KNOWN_DIVERGENCE = {"s2 redeemers map duplicate key"}


def _reason(pending) -> str:
    return pending if isinstance(pending, str) else f"audit fix #{pending}"


def _params(pending, rows=None):
    out = []
    for v in VECTORS if rows is None else rows:
        marks = []
        if v["name"] in pending:
            marks.append(
                pytest.mark.xfail(strict=True, reason=_reason(pending[v["name"]]))
            )
        if v["name"] in KNOWN_DIVERGENCE:
            marks.append(
                pytest.mark.xfail(strict=True, reason="repeated map keys stay refused")
            )
        out.append(pytest.param(v, id=v["name"], marks=marks))
    return out


def _decode(v):
    # Vectors without a version were decoded by Haskell at protocol version 10.
    return Transaction.from_cbor(
        bytes.fromhex(v["cbor"]), protocol_version=v.get("protocol_version", 10)
    )


def test_pending_rows_exist():
    names = {v["name"] for v in VECTORS}
    assert set(PENDING_VERDICT) <= names
    assert set(PENDING_TXID) <= names
    assert set(PENDING_REENCODE) <= names
    assert KNOWN_DIVERGENCE <= names


@pytest.mark.parametrize("vector", _params(PENDING_VERDICT))
def test_decode_verdict_matches_haskell(vector):
    if vector["haskell_ok"]:
        _decode(vector)
    else:
        with pytest.raises(Exception):
            _decode(vector)


ACCEPTED = [
    v
    for v in VECTORS
    if v["haskell_ok"]
    and v["name"] not in PENDING_VERDICT
    and v["name"] not in KNOWN_DIVERGENCE
]


@pytest.mark.parametrize("vector", _params(PENDING_TXID, ACCEPTED))
def test_tx_id_matches_haskell(vector):
    assert str(_decode(vector).id) == vector["haskell_txid"]


@pytest.mark.parametrize("vector", _params(PENDING_REENCODE, ACCEPTED))
def test_accepted_tx_reencodes_byte_for_byte(vector):
    # Every part of a decoded transaction keeps its original bytes, so encoding it
    # again gives back the input exactly.
    raw = bytes.fromhex(vector["cbor"])
    tx = _decode(vector)
    if "haskell_reencode" in vector:
        # Sent without the is-valid flag: Haskell writes the flag back (``AlonzoTx``
        # always encodes four elements, cardano-ledger-alonzo ``Tx.hs``).
        raw = bytes.fromhex(vector["haskell_reencode"])
    elif raw[0] == 0x9F:
        # A transaction is not memoized in Haskell either: it encodes as a definite
        # array of its (memoized) parts (``toCBORForMempoolSubmission``,
        # cardano-ledger-alonzo ``Tx.hs:540-564``).
        raw = b"\x84" + raw[1:-1]
    assert tx.to_cbor() == raw
    body = tx.transaction_body
    assert body.original_cbor is not None
    assert body.to_cbor() == body.original_cbor


WITH_PARTS = [v for v in ACCEPTED if "haskell_witnesses_hash" in v]


@pytest.mark.parametrize("vector", _params({}, WITH_PARTS))
def test_witness_set_hash_matches_haskell(vector):
    wits = _decode(vector).transaction_witness_set
    assert blake2b(wits.to_cbor(), digest_size=32).hexdigest() == (
        vector["haskell_witnesses_hash"]
    )


@pytest.mark.parametrize(
    "vector", _params({}, [v for v in WITH_PARTS if "haskell_auxdata_hash" in v])
)
def test_auxiliary_data_hash_matches_haskell(vector):
    aux = _decode(vector).auxiliary_data
    assert str(aux.hash()) == vector["haskell_auxdata_hash"]


@pytest.mark.parametrize(
    "vector", _params({}, [v for v in WITH_PARTS if "datum_hashes" in v])
)
def test_datum_hashes_over_original_bytes(vector):
    wits = _decode(vector).transaction_witness_set
    # Duplicated datums collapse into one, as in Haskell's ``TxDats`` map.
    expected = list(dict.fromkeys(vector["datum_hashes"]))
    assert [str(datum_hash(d)) for d in wits.plutus_data] == expected
    # The datums enter the script integrity hash as their original bytes.
    assert dumps(wits.plutus_data) == bytes.fromhex(vector["datums_cbor"])


@pytest.mark.parametrize(
    "vector", _params({}, [v for v in WITH_PARTS if "native_script_hashes" in v])
)
def test_native_script_hashes_over_original_bytes(vector):
    wits = _decode(vector).transaction_witness_set
    expected = list(dict.fromkeys(vector["native_script_hashes"]))
    assert [str(s.hash()) for s in wits.native_scripts] == expected


@pytest.mark.parametrize(
    "vector", _params({}, [v for v in WITH_PARTS if "redeemers_cbor" in v])
)
def test_redeemers_keep_original_bytes(vector):
    wits = _decode(vector).transaction_witness_set
    assert dumps(wits.redeemer) == bytes.fromhex(vector["redeemers_cbor"])
