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
    "mint qty 2^63 (> Int64)": 6,
    "mint qty -2^63-1 (< Int64)": 6,
    "mint qty as bignum 1": 6,
    "output multiasset qty as bignum 1": 6,
    "valid: proposal update committee": 3,
    "valid: proposal new constitution": 3,
    "txin txid as hex text": 5,
    "txin index 65536 (> Word16)": 6,
    "txin index -1": 6,
    "txin index as bignum 0": 6,
    "txin index true": 6,
    "txin 3-element array": 4,
    "inputs duplicated in set": 7,
    "collateral txin index 65536": 6,
    "output address as valid bech32 text": 5,
    "output pointer addr slot 2^40": 9,
    "output pointer addr dangling varint": 9,
    "output coin 2^64 (> Word64, bignum)": 6,
    "output coin as bignum 2000000": 6,
    "output coin negative": 6,
    "output value coin negative": 6,
    "output value coin 2^64": 6,
    "output map-form coin negative": 6,
    "output multiasset zero qty": 8,
    "output multiasset empty inner map": 8,
    "output multiasset qty 2^64 (> Word64)": 6,
    "output policy id as hex text": 5,
    "output value 3-element array": 4,
    "output legacy 4-element array": 4,
    "output map-form datum option 3-element array": 4,
    "fee negative": 6,
    "fee as bignum": 6,
    "fee 2^64 (> Word64)": 6,
    "fee true": 6,
    "ttl as bignum tag 2": 6,
    "ttl > Word64": 6,
    "ttl negative": 6,
    "validity start negative": 6,
    "validity start > Word64": 6,
    "validity start as bignum": 6,
    "withdrawal amount negative": 6,
    "withdrawal amount > Word64": 6,
    "withdrawal reward addr 28 bytes": 9,
    "total collateral negative": 6,
    "total collateral > Word64": 6,
    "treasury value negative": 6,
    "donation negative": 6,
    "donation > Word64": 6,
    "required signers hash as text": 5,
    "body missing fee": 7,
    "tx 5-element array": 4,
    "redeemer ex units Word64 max": 6,
    "redeemer ex units mem negative": 6,
    "redeemer ex units steps > Word64": 6,
    "redeemer ex units as bignum": 6,
    "redeemer ex units 3-element array": 4,
    "pool reg relay port 70000": 6,
    "pool reg relay port -1": 6,
    "pool reg relay single host name port 70000": 6,
    "pool reg relay ipv4 3 bytes": 10,
    "pool reg relay 5-element single host addr": 4,
    "pool reg margin 3/2 (> 1)": 10,
    "pool reg operator 27 bytes": 4,
    "pool reg vrf key hash 31 bytes": 4,
    "pool reg pledge negative": 6,
    "pool reg cost > Word64": 6,
    "pool reg metadata 3-element array": 4,
    "pool retirement epoch negative": 6,
    "pool retirement 4-element array": 4,
    "stake reg (tag 0) 3-element array": 4,
    "stake deleg pool hash 27 bytes": 4,
    "vote deleg DRep [2, hash] (extra field)": 4,
    "vote deleg DRep keyhash 27 bytes": 4,
    "vote deleg DRep [0] (missing hash)": 4,
    "reg cert credential 3-array": 4,
    "reg cert credential 1-array": 4,
    "reg cert credential hash 27 bytes": 4,
    "reg cert credential hash as text": 5,
    "reg cert (tag 7) coin negative": 6,
    "reg cert (tag 7) coin > Word64": 6,
    "reg cert (tag 7) coin as bignum": 6,
    "unreg cert (tag 8) refund negative": 6,
    "reg drep (tag 16) deposit negative": 6,
    "reg drep (tag 16) anchor hash 31 bytes": 4,
    "auth committee hot (tag 14) 4-element array": 4,
    "certs duplicated in set": 7,
    "proposal anchor url 129 bytes": 10,
    "proposal anchor 3-element array": 4,
    "proposal 5-element array": 4,
    "proposal deposit negative": 6,
    "proposal info action [6, 0] (extra field)": 4,
    "proposal HardFork to PV 11.0": 3,
    "voting procedures empty map": 7,
    "vote gov action id 3-element array": 4,
    "vote voter 3-element array": 4,
    "vote procedure 3-element array": 4,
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
