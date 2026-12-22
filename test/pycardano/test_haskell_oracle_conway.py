"""Differential tests: pycardano's decode verdicts against the Haskell ledger.

The vectors in test/resources/haskell/ledger_oracle/conway_tx_decode.json are
hand-built Conway transactions with the Haskell ledger's answer for each one,
recorded from the cardano-node 11.2.4 ledger libraries (see
gen_conway_tx_vectors.py next to the JSON). The answers are frozen, so these
tests need neither Docker nor the oracle.

For every vector pycardano must accept exactly when Haskell accepts. For every
vector Haskell accepts, the tx id pycardano computes must equal Haskell's tx id
(blake2b-256 of the original body bytes).

Rows pycardano still gets wrong are listed below with the number of the fix
that resolves them, from the ranked list in the vibe-node pycardano audit
(2026-12-22, section 5). They are strict xfails: once a fix lands, the row
passes, the xfail fails, and the row must be removed from the list.
"""

import json
from pathlib import Path

import pytest

from pycardano import Transaction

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

PENDING_VERDICT = {
    "valid: proposal update committee": 3,
    "valid: proposal new constitution": 3,
    "inputs duplicated in set": 7,
    "output pointer addr slot 2^40": 9,
    "output pointer addr dangling varint": 9,
    "output multiasset zero qty": 8,
    "output multiasset empty inner map": 8,
    "withdrawal reward addr 28 bytes": 9,
    "body missing fee": 7,
    "pool reg margin 3/2 (> 1)": 10,
    "certs duplicated in set": 7,
    "proposal anchor url 129 bytes": 10,
    "proposal HardFork to PV 11.0": 3,
    "voting procedures empty map": 7,
}
PENDING_TXID = {
    "valid: output map form with datum hash": 1,
    "txin index non-minimal uint (190000)": 1,
    "output map form, addr+value only": 1,
    "fee non-minimal uint (1a000000c8)": 1,
    "body indefinite-length map": 1,
    "body keys out of order": 1,
    "outputs indefinite array": 1,
}


def _params(pending):
    out = []
    for v in VECTORS:
        marks = []
        if v["name"] in pending:
            marks.append(
                pytest.mark.xfail(
                    strict=True, reason=f"audit fix #{pending[v['name']]}"
                )
            )
        out.append(pytest.param(v, id=v["name"], marks=marks))
    return out


def _decode(v):
    return Transaction.from_cbor(bytes.fromhex(v["cbor"]))


def test_pending_rows_exist():
    names = {v["name"] for v in VECTORS}
    assert set(PENDING_VERDICT) <= names
    assert set(PENDING_TXID) <= names


@pytest.mark.parametrize("vector", _params(PENDING_VERDICT))
def test_decode_verdict_matches_haskell(vector):
    if vector["haskell_ok"]:
        _decode(vector)
    else:
        with pytest.raises(Exception):
            _decode(vector)


@pytest.mark.parametrize(
    "vector", [p for p in _params(PENDING_TXID) if p.values[0]["haskell_ok"]]
)
def test_tx_id_matches_haskell(vector):
    if vector["name"] in PENDING_VERDICT:
        pytest.skip("pycardano does not decode this valid transaction yet")
    assert str(_decode(vector).id) == vector["haskell_txid"]
