"""Build hand-made Conway transactions and record the Haskell ledger's verdict on each.

Every vector is a full Conway transaction, built byte by byte so that exactly one
thing differs from a valid baseline. The Haskell verdict comes from the ledger
oracle of the vibe-node project (``infra/ledger-oracle``), a small program linked
against the exact library set of cardano-node 11.2.4 (cardano-ledger-conway
1.24.0.2). For each vector it runs ``decodeFullAnnotator`` of ``Tx TopTx ConwayEra``
at protocol version 10 and, when Haskell accepts, returns the tx id computed over
the original body bytes. The stage-2 vectors (names starting with ``s2``) may name
another era and protocol version (Babbage at 7, for the rules before version 9);
the stage-3 vectors (``s3``) cover governance actions, addresses, pool registrations
and bootstrap witnesses, Conway at 10 or Babbage at 7. The stage-4 vectors (``s4``)
cover repeated map keys, the transaction array, redeemer indexes, the update field
and the Plutus data and metadata bounds, and also use Shelley (2), Allegra (3) and
Mary (4). The stage-5 vectors (``s5``) cover the address error texts: Shelley
headers, the Byron decoder and account addresses. The stage-6 vectors (``s6``)
cover the records Haskell decodes from a definite or an indefinite array (and the
ones it refuses indefinite), each encoded definite, indefinite and malformed, the
same value in both encodings inside a set, one whole transaction of indefinite
records, Shelley's MultiSig, and Byron addresses in more positions and eras; they
use Shelley (2), Mary (4), Babbage (7) and Conway (10). The ``s6 review`` rows
add legacy and map outputs at every era (Alonzo at 6 too), null ``ExUnits``, the
Shelley ``Update`` record and repeated map keys whose dropped entry is malformed. The
stage-7 vectors (``s7``) cover the genesis delegation and MIR certificates and the
parameter updates inside the ``Update`` field, at Shelley (2), Allegra (3), Mary (4),
Alonzo (5 and 6) and Babbage (7 and 8), Conway's refusal of certificate tags 5 and 6
at 9 and 10, the first transaction of each pre-Conway golden block of
ouroboros-consensus (``consensus_golden_txs.json``), and 300 seeded fuzz rows. They
also cover what Haskell refuses below version 12: every byte string of the accepted
stage-1 to stage-6 vectors, one per era and position, rewritten as an
indefinite-length one ("expected bytes" or "expected string"; Plutus data and
metadata take it), and malformed tag-30 rationals as a pool margin, a pledge
influence and a committee quorum. For the accepted stage-2 to stage-7 vectors the
oracle also decodes the
witness set (kind ``witnesses``) and the auxiliary data (kind ``auxdata``) and
returns their hashes over the original bytes, and the expected datum and native
script hashes are computed from the vector's own bytes. A vector Haskell
re-encodes differently (an indefinite transaction array, a transaction sent without
its is-valid flag) records that encoding.

The answers are written to ``conway_tx_decode.json`` next to this file. The test
suite reads only that JSON, so running the tests needs no Docker and no oracle.

Regenerate (needs Docker and the oracle image)::

    python test/resources/haskell/ledger_oracle/gen_conway_tx_vectors.py

``LEDGER_ORACLE_IMAGE`` names another build of the same oracle (one with more
operations; the library set, and so every answer, is the same).

Pass ``--check`` to compare the oracle's current answers with the committed file
instead of rewriting it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

# ``LEDGER_ORACLE_IMAGE`` names another tag of the oracle (the -m757r build answers
# the same); the answers record its version.
ORACLE_IMAGE = os.environ.get("LEDGER_ORACLE_IMAGE", "vibe-node/ledger-oracle:11.2.4")
PROTOCOL_VERSION = [10, 0]
OUT = Path(__file__).with_name("conway_tx_decode.json")


# --- CBOR building blocks ---------------------------------------------------------


def h(major: int, v: int) -> bytes:
    """A minimal CBOR head."""
    if v < 24:
        return bytes([major << 5 | v])
    for ai, n in ((24, 1), (25, 2), (26, 4), (27, 8)):
        if v < (1 << (8 * n)):
            return bytes([major << 5 | ai]) + v.to_bytes(n, "big")
    raise ValueError(v)


def uint(v: int) -> bytes:
    return h(0, v)


def nint(v: int) -> bytes:
    """A negative integer ``v`` (v < 0)."""
    return h(1, -1 - v)


def bs(b: bytes) -> bytes:
    return h(2, len(b)) + b


def text(s: str) -> bytes:
    return h(3, len(s.encode())) + s.encode()


def arr(*xs: bytes) -> bytes:
    return h(4, len(xs)) + b"".join(xs)


def mp(*kv: tuple) -> bytes:
    return h(5, len(kv)) + b"".join(k + v for k, v in kv)


def tag(t: int, x: bytes) -> bytes:
    return h(6, t) + x


def set258(*xs: bytes) -> bytes:
    return tag(258, arr(*xs))


def bignum(v: int) -> bytes:
    """``v`` as a tag-2 positive bignum, whatever its size."""
    n = max(1, (v.bit_length() + 7) // 8)
    return tag(2, bs(v.to_bytes(n, "big")))


def indef_map(*kv: tuple) -> bytes:
    return b"\xbf" + b"".join(k + v for k, v in kv) + b"\xff"


TRUE, FALSE, NULL = b"\xf5", b"\xf4", b"\xf6"

TXID = bytes(range(32))
VKEY = bytes([7]) * 32
SIG = bytes([9]) * 64
PKH = bytes([0xAB]) * 28
H32 = bytes([0xCD]) * 32
POLICY = bytes([0xCD]) * 28
ADDR = bytes([0x61]) + PKH  # enterprise key address, mainnet
REWARD = bytes([0xE1]) + PKH  # reward account, mainnet, key credential


def txin(txid: bytes = TXID, ix: bytes = uint(0)) -> bytes:
    return arr(bs(txid), ix)


def out(addr: bytes = bs(ADDR), val: bytes = uint(2_000_000)) -> bytes:
    return arr(addr, val)


def body(*extra: tuple, inputs=None, outputs=None, fee=uint(200_000)) -> bytes:
    kv = [
        (uint(0), inputs or set258(txin())),
        (uint(1), outputs or arr(out())),
        (uint(2), fee),
    ] + list(extra)
    return mp(*kv)


def wits(w: bytes = None, *extra: tuple) -> bytes:
    return mp((uint(0), w or set258(arr(bs(VKEY), bs(SIG)))), *extra)


def tx(
    b: bytes = None, w: bytes = None, valid: bytes = TRUE, aux: bytes = NULL
) -> bytes:
    return arr(b or body(), w or wits(), valid, aux)


def ptr_addr(vb: bytes) -> bytes:
    return bytes([0x41]) + PKH + vb


def varint(n: int) -> bytes:
    o = [n & 0x7F]
    n >>= 7
    while n:
        o.append(0x80 | (n & 0x7F))
        n >>= 7
    return bytes(reversed(o))


CRED = arr(uint(0), bs(PKH))


def certs(*cs: bytes) -> tuple:
    return (uint(4), set258(*cs))


def pool_reg(
    relays: bytes = arr(),
    meta: bytes = NULL,
    operator: bytes = bs(PKH),
    vrf: bytes = bs(H32),
    margin: bytes = tag(30, arr(uint(1), uint(2))),
    pledge: bytes = uint(0),
    cost: bytes = uint(340_000_000),
) -> bytes:
    return arr(
        uint(3),
        operator,
        vrf,
        pledge,
        cost,
        margin,
        bs(REWARD),
        set258(bs(PKH)),
        relays,
        meta,
    )


def anchor(url: bytes = b"a", hsh: bytes = bs(H32)) -> bytes:
    return arr(h(3, len(url)) + url, hsh)


def gov_action_id(txid: bytes = bs(TXID), ix: bytes = uint(0)) -> bytes:
    return arr(txid, ix)


def proposal(action: bytes = arr(uint(6)), url: bytes = b"a", deposit=uint(100)):
    return (uint(20), set258(arr(deposit, bs(REWARD), action, anchor(url))))


def votes(voter: bytes = arr(uint(4), bs(PKH)), gaid: bytes = None, proc=None):
    return (
        uint(19),
        mp((voter, mp((gaid or gov_action_id(), proc or arr(uint(1), NULL))))),
    )


def redeemers(ex_units: bytes = arr(uint(1), uint(1))) -> tuple:
    # Conway map form: {[tag, index] => [data, ex_units]}
    return (uint(5), mp((arr(uint(0), uint(0)), arr(uint(0), ex_units))))


def vectors() -> dict:
    from pycardano import Address  # only to spell the address as bech32 text

    V = {}
    V["baseline"] = tx()

    # --- valid transactions that exercise each field (Haskell accepts them) ----------
    SCRIPT_CRED = arr(uint(1), bs(PKH))
    V["valid: ttl, validity start, aux data hash"] = tx(
        body((uint(3), uint(1000)), (uint(7), bs(H32)), (uint(8), uint(10)))
    )
    V["valid: withdrawal"] = tx(body((uint(5), mp((bs(REWARD), uint(1_000_000))))))
    V["valid: mint +1 and -1"] = tx(
        body((uint(9), mp((bs(POLICY), mp((bs(b"a"), uint(1)), (bs(b"b"), nint(-1)))))))
    )
    V["valid: mint Int64 max"] = tx(
        body((uint(9), mp((bs(POLICY), mp((bs(b"a"), uint((1 << 63) - 1)))))))
    )
    V["mint qty 2^63 (> Int64)"] = tx(
        body((uint(9), mp((bs(POLICY), mp((bs(b"a"), uint(1 << 63)))))))
    )
    V["mint qty -2^63-1 (< Int64)"] = tx(
        body((uint(9), mp((bs(POLICY), mp((bs(b"a"), nint(-(1 << 63) - 1)))))))
    )
    V["mint qty as bignum 1"] = tx(
        body((uint(9), mp((bs(POLICY), mp((bs(b"a"), bignum(1)))))))
    )
    V["output multiasset qty as bignum 1"] = tx(
        body(
            outputs=arr(
                out(
                    val=arr(
                        uint(2_000_000), mp((bs(POLICY), mp((bs(b"tok"), bignum(1)))))
                    )
                )
            )
        )
    )
    V["valid: output multiasset qty 2^64-1"] = tx(
        body(
            outputs=arr(
                out(
                    val=arr(
                        uint(2_000_000),
                        mp((bs(POLICY), mp((bs(b"tok"), uint((1 << 64) - 1))))),
                    )
                )
            )
        )
    )
    V["valid: script data hash, collateral, required signers"] = tx(
        body(
            (uint(11), bs(H32)),
            (uint(13), set258(txin(ix=uint(1)))),
            (uint(14), set258(bs(PKH))),
        )
    )
    V["valid: network id, collateral return, total collateral, reference inputs"] = tx(
        body(
            (uint(15), uint(1)),
            (uint(16), out()),
            (uint(17), uint(5_000_000)),
            (uint(18), set258(txin(ix=uint(2)))),
        )
    )
    V["valid: treasury value and donation"] = tx(
        body((uint(21), uint(10)), (uint(22), uint(5)))
    )
    V["valid: redeemer"] = tx(w=wits(None, redeemers()))
    V["valid: output map form with datum hash"] = tx(
        body(
            outputs=arr(
                mp(
                    (uint(0), bs(ADDR)),
                    (uint(1), uint(2_000_000)),
                    (uint(2), arr(uint(0), bs(H32))),
                )
            )
        )
    )
    V["valid: output legacy with datum hash"] = tx(
        body(outputs=arr(arr(bs(ADDR), uint(2_000_000), bs(H32))))
    )
    V["valid: pool relays of every kind"] = tx(
        body(
            certs(
                pool_reg(
                    relays=arr(
                        arr(uint(0), uint(3001), bs(b"\1\2\3\4"), NULL),
                        arr(uint(0), NULL, NULL, bs(bytes(16))),
                        arr(uint(1), uint(3001), text("relay.example")),
                        arr(uint(1), NULL, text("relay.example")),
                        arr(uint(2), text("example")),
                    ),
                    meta=arr(text("https://example"), bs(bytes(32))),
                )
            )
        )
    )
    for code, cert in [
        (0, arr(uint(0), CRED)),
        (1, arr(uint(1), SCRIPT_CRED)),
        (2, arr(uint(2), CRED, bs(PKH))),
        (4, arr(uint(4), bs(PKH), uint(300))),
        (7, arr(uint(7), CRED, uint(2_000_000))),
        (8, arr(uint(8), CRED, uint(2_000_000))),
        (9, arr(uint(9), CRED, arr(uint(0), bs(PKH)))),
        (9, arr(uint(9), CRED, arr(uint(1), bs(PKH)))),
        (9, arr(uint(9), CRED, arr(uint(2)))),
        (9, arr(uint(9), CRED, arr(uint(3)))),
        (10, arr(uint(10), CRED, bs(PKH), arr(uint(2)))),
        (11, arr(uint(11), CRED, bs(PKH), uint(2_000_000))),
        (12, arr(uint(12), CRED, arr(uint(3)), uint(2_000_000))),
        (13, arr(uint(13), CRED, bs(PKH), arr(uint(0), bs(PKH)), uint(2_000_000))),
        (14, arr(uint(14), CRED, SCRIPT_CRED)),
        (15, arr(uint(15), CRED, NULL)),
        (15, arr(uint(15), CRED, anchor())),
        (16, arr(uint(16), CRED, uint(500_000_000), NULL)),
        (16, arr(uint(16), SCRIPT_CRED, uint(500_000_000), anchor())),
        (17, arr(uint(17), CRED, uint(500_000_000))),
        (18, arr(uint(18), CRED, NULL)),
        (18, arr(uint(18), CRED, anchor())),
    ]:
        V[f"valid: cert tag {code} {cert.hex()[-12:]}"] = tx(body(certs(cert)))
    V["valid: two certs in a set"] = tx(
        body(certs(arr(uint(0), CRED), arr(uint(0), SCRIPT_CRED)))
    )
    V["valid: proposal info action"] = tx(body(proposal()))
    V["valid: proposal no confidence"] = tx(body(proposal(action=arr(uint(3), NULL))))
    V["valid: proposal no confidence with prev id"] = tx(
        body(proposal(action=arr(uint(3), gov_action_id())))
    )
    V["valid: proposal treasury withdrawals"] = tx(
        body(proposal(action=arr(uint(2), mp((bs(REWARD), uint(1))), NULL)))
    )
    V["valid: proposal parameter change (min fee a)"] = tx(
        body(proposal(action=arr(uint(0), NULL, mp((uint(0), uint(44))), NULL)))
    )
    V["valid: proposal update committee"] = tx(
        body(
            proposal(
                action=arr(
                    uint(4),
                    NULL,
                    set258(CRED),
                    mp((SCRIPT_CRED, uint(100))),
                    tag(30, arr(uint(2), uint(3))),
                )
            )
        )
    )
    V["valid: proposal new constitution"] = tx(
        body(proposal(action=arr(uint(5), NULL, arr(anchor(), NULL))))
    )
    for code, voter in enumerate([arr(uint(c), bs(PKH)) for c in range(5)]):
        V[f"valid: vote by voter tag {code}"] = tx(body(votes(voter=voter)))
    V["valid: vote with anchor"] = tx(body(votes(proc=arr(uint(0), anchor()))))

    # --- witnesses: fixed-size bytes and record arity -------------------------------
    V["vkey-wit sig 63 bytes (short-signature case)"] = tx(
        w=wits(set258(arr(bs(VKEY), bs(SIG[:63]))))
    )
    V["vkey-wit sig 65 bytes"] = tx(w=wits(set258(arr(bs(VKEY), bs(SIG + b"\0")))))
    V["vkey-wit sig empty"] = tx(w=wits(set258(arr(bs(VKEY), bs(b"")))))
    V["vkey-wit vkey 31 bytes"] = tx(w=wits(set258(arr(bs(VKEY[:31]), bs(SIG)))))
    V["vkey-wit vkey 33 bytes"] = tx(w=wits(set258(arr(bs(VKEY + b"\0"), bs(SIG)))))
    V["vkey-wit vkey 64 bytes (extended)"] = tx(
        w=wits(set258(arr(bs(VKEY + VKEY), bs(SIG))))
    )
    V["vkey-wit sig as text"] = tx(w=wits(set258(arr(bs(VKEY), text(SIG.hex())))))
    V["vkey-wit vkey as text"] = tx(w=wits(set258(arr(text(VKEY.hex()), bs(SIG)))))
    V["vkey-wit 3-element array"] = tx(w=wits(set258(arr(bs(VKEY), bs(SIG), uint(0)))))
    V["vkey-wit 1-element array"] = tx(w=wits(set258(arr(bs(VKEY)))))
    V["vkey-wit duplicated in set"] = tx(
        w=wits(set258(arr(bs(VKEY), bs(SIG)), arr(bs(VKEY), bs(SIG))))
    )

    # --- inputs ---------------------------------------------------------------------
    V["txin txid as hex text"] = tx(body(inputs=set258(arr(text(TXID.hex()), uint(0)))))
    V["txin txid 31 bytes"] = tx(body(inputs=set258(txin(TXID[:31]))))
    V["txin txid 33 bytes"] = tx(body(inputs=set258(txin(TXID + b"\0"))))
    V["txin index 65535 (max Word16)"] = tx(body(inputs=set258(txin(ix=uint(65535)))))
    V["txin index 65536 (> Word16)"] = tx(body(inputs=set258(txin(ix=uint(65536)))))
    V["txin index -1"] = tx(body(inputs=set258(txin(ix=nint(-1)))))
    V["txin index as bignum 0"] = tx(body(inputs=set258(txin(ix=bignum(0)))))
    V["txin index true"] = tx(body(inputs=set258(txin(ix=TRUE))))
    V["txin index non-minimal uint (190000)"] = tx(
        body(inputs=set258(txin(ix=b"\x19\x00\x00")))
    )
    V["txin 3-element array"] = tx(body(inputs=set258(arr(bs(TXID), uint(0), uint(0)))))
    V["txin 1-element array"] = tx(body(inputs=set258(arr(bs(TXID)))))
    V["inputs duplicated in set"] = tx(body(inputs=set258(txin(), txin())))
    V["inputs empty set"] = tx(body(inputs=set258()))
    V["inputs untagged array"] = tx(body(inputs=arr(txin())))
    V["inputs unsorted set"] = tx(
        body(inputs=set258(txin(ix=uint(1)), txin(ix=uint(0))))
    )
    V["collateral txin index 65536"] = tx(
        body((uint(13), set258(txin(ix=uint(65536)))))
    )
    V["reference input txid 31 bytes"] = tx(body((uint(18), set258(txin(TXID[:31])))))

    # --- outputs --------------------------------------------------------------------
    V["output address as bech32 text (bad checksum)"] = tx(
        body(
            outputs=arr(
                out(
                    addr=text(
                        "addr1v84tk4tk4tk4tk4tk4tk4tk4tk4tk4tk4tk4tk4tk4tk4tkccl6hd"
                    )
                )
            )
        )
    )
    V["output address as valid bech32 text"] = tx(
        body(outputs=arr(out(addr=text(Address.from_primitive(ADDR).encode()))))
    )
    V["output address as hex text"] = tx(body(outputs=arr(out(addr=text(ADDR.hex())))))
    V["output addr network nibble 2"] = tx(
        body(outputs=arr(out(addr=bs(bytes([0x62]) + PKH))))
    )
    V["output addr 1 trailing byte"] = tx(body(outputs=arr(out(addr=bs(ADDR + b"\0")))))
    V["output addr 1 byte short"] = tx(body(outputs=arr(out(addr=bs(ADDR[:-1])))))
    V["output addr header type 9"] = tx(
        body(outputs=arr(out(addr=bs(bytes([0x91]) + PKH))))
    )
    V["output pointer addr slot 2^40"] = tx(
        body(
            outputs=arr(out(addr=bs(ptr_addr(varint(1 << 40) + varint(1) + varint(1)))))
        )
    )
    V["output pointer addr dangling varint"] = tx(
        body(
            outputs=arr(
                out(addr=bs(ptr_addr(varint(1) + varint(1) + varint(1) + b"\x81")))
            )
        )
    )
    V["output coin 2^64-1 (max Word64)"] = tx(
        body(outputs=arr(out(val=uint((1 << 64) - 1))))
    )
    V["output coin 2^64 (> Word64, bignum)"] = tx(
        body(outputs=arr(out(val=bignum(1 << 64))))
    )
    V["output coin as bignum 2000000"] = tx(
        body(outputs=arr(out(val=bignum(2_000_000))))
    )
    V["output coin negative"] = tx(body(outputs=arr(out(val=nint(-5)))))
    V["output value coin negative"] = tx(
        body(
            outputs=arr(
                out(val=arr(nint(-5), mp((bs(POLICY), mp((bs(b"tok"), uint(1)))))))
            )
        )
    )
    V["output value coin 2^64"] = tx(
        body(
            outputs=arr(
                out(
                    val=arr(
                        bignum(1 << 64), mp((bs(POLICY), mp((bs(b"tok"), uint(1)))))
                    )
                )
            )
        )
    )
    V["output map-form coin negative"] = tx(
        body(outputs=arr(mp((uint(0), bs(ADDR)), (uint(1), nint(-5)))))
    )
    V["output multiasset zero qty"] = tx(
        body(
            outputs=arr(
                out(
                    val=arr(
                        uint(2_000_000), mp((bs(POLICY), mp((bs(b"tok"), uint(0)))))
                    )
                )
            )
        )
    )
    V["output multiasset empty inner map"] = tx(
        body(outputs=arr(out(val=arr(uint(2_000_000), mp((bs(POLICY), mp()))))))
    )
    V["output multiasset qty 2^64 (> Word64)"] = tx(
        body(
            outputs=arr(
                out(
                    val=arr(
                        uint(2_000_000),
                        mp((bs(POLICY), mp((bs(b"tok"), bignum(1 << 64))))),
                    )
                )
            )
        )
    )
    V["output asset name 32 bytes"] = tx(
        body(
            outputs=arr(
                out(
                    val=arr(
                        uint(2_000_000), mp((bs(POLICY), mp((bs(b"x" * 32), uint(1)))))
                    )
                )
            )
        )
    )
    V["output asset name 33 bytes"] = tx(
        body(
            outputs=arr(
                out(
                    val=arr(
                        uint(2_000_000), mp((bs(POLICY), mp((bs(b"x" * 33), uint(1)))))
                    )
                )
            )
        )
    )
    V["output asset name as text"] = tx(
        body(
            outputs=arr(
                out(
                    val=arr(
                        uint(2_000_000), mp((bs(POLICY), mp((text("tok"), uint(1)))))
                    )
                )
            )
        )
    )
    V["output policy id 27 bytes"] = tx(
        body(
            outputs=arr(
                out(
                    val=arr(
                        uint(2_000_000),
                        mp((bs(POLICY[:27]), mp((bs(b"tok"), uint(1))))),
                    )
                )
            )
        )
    )
    V["output policy id as hex text"] = tx(
        body(
            outputs=arr(
                out(
                    val=arr(
                        uint(2_000_000),
                        mp((text(POLICY.hex()), mp((bs(b"tok"), uint(1))))),
                    )
                )
            )
        )
    )
    V["output value 3-element array"] = tx(
        body(
            outputs=arr(
                out(
                    val=arr(
                        uint(2_000_000),
                        mp((bs(POLICY), mp((bs(b"tok"), uint(1))))),
                        uint(0),
                    )
                )
            )
        )
    )
    V["output legacy datum hash 31 bytes"] = tx(
        body(outputs=arr(arr(bs(ADDR), uint(2_000_000), bs(H32[:31]))))
    )
    V["output legacy 4-element array"] = tx(
        body(outputs=arr(arr(bs(ADDR), uint(2_000_000), bs(H32), uint(0))))
    )
    V["output map form, addr+value only"] = tx(
        body(outputs=arr(mp((uint(0), bs(ADDR)), (uint(1), uint(2_000_000)))))
    )
    V["output map-form datum hash 31 bytes"] = tx(
        body(
            outputs=arr(
                mp(
                    (uint(0), bs(ADDR)),
                    (uint(1), uint(2_000_000)),
                    (uint(2), arr(uint(0), bs(H32[:31]))),
                )
            )
        )
    )
    V["output map-form datum option 3-element array"] = tx(
        body(
            outputs=arr(
                mp(
                    (uint(0), bs(ADDR)),
                    (uint(1), uint(2_000_000)),
                    (uint(2), arr(uint(0), bs(H32), uint(0))),
                )
            )
        )
    )

    # --- body integers --------------------------------------------------------------
    V["fee non-minimal uint (1a000000c8)"] = tx(
        body(fee=b"\x1a" + (200).to_bytes(4, "big"))
    )
    V["fee negative"] = tx(body(fee=nint(-1)))
    V["fee as bignum"] = tx(body(fee=bignum(200_000)))
    V["fee 2^64 (> Word64)"] = tx(body(fee=bignum(1 << 64)))
    V["fee true"] = tx(body(fee=TRUE))
    V["ttl 2^64-1 (max Word64)"] = tx(body((uint(3), uint((1 << 64) - 1))))
    V["ttl as bignum tag 2"] = tx(body((uint(3), bignum(5))))
    V["ttl > Word64"] = tx(body((uint(3), bignum(1 << 64))))
    V["ttl negative"] = tx(body((uint(3), nint(-1))))
    V["validity start negative"] = tx(body((uint(8), nint(-1))))
    V["validity start > Word64"] = tx(body((uint(8), bignum(1 << 64))))
    V["validity start as bignum"] = tx(body((uint(8), bignum(5))))
    V["withdrawal amount negative"] = tx(body((uint(5), mp((bs(REWARD), nint(-1))))))
    V["withdrawal amount > Word64"] = tx(
        body((uint(5), mp((bs(REWARD), bignum(1 << 64)))))
    )
    V["withdrawal reward addr 28 bytes"] = tx(
        body((uint(5), mp((bs(bytes([0xE1]) + PKH[:27]), uint(0)))))
    )
    V["withdrawal reward addr as text"] = tx(
        body((uint(5), mp((text(REWARD.hex()), uint(0)))))
    )
    V["total collateral negative"] = tx(body((uint(17), nint(-1))))
    V["total collateral > Word64"] = tx(body((uint(17), bignum(1 << 64))))
    V["treasury value negative"] = tx(body((uint(21), nint(-1))))
    V["donation negative"] = tx(body((uint(22), nint(-1))))
    V["donation > Word64"] = tx(body((uint(22), bignum(1 << 64))))
    V["network_id 2"] = tx(body((uint(15), uint(2))))

    # --- body hashes ----------------------------------------------------------------
    V["required signers 27-byte hash"] = tx(body((uint(14), set258(bs(PKH[:27])))))
    V["required signers 29-byte hash"] = tx(body((uint(14), set258(bs(PKH + b"\0")))))
    V["required signers hash as text"] = tx(body((uint(14), set258(text(PKH.hex())))))
    V["aux data hash 31 bytes"] = tx(body((uint(7), bs(H32[:31]))))
    V["script data hash 31 bytes"] = tx(body((uint(11), bs(H32[:31]))))
    V["script data hash 33 bytes"] = tx(body((uint(11), bs(H32 + b"\0"))))
    V["mint policy id 27 bytes"] = tx(
        body((uint(9), mp((bs(POLICY[:27]), mp((bs(b"tok"), uint(1)))))))
    )
    V["mint asset name 33 bytes"] = tx(
        body((uint(9), mp((bs(POLICY), mp((bs(b"x" * 33), uint(1)))))))
    )

    # --- body map framing (kept from the audit) -------------------------------------
    V["body indefinite-length map"] = tx(
        indef_map(
            (uint(0), set258(txin())), (uint(1), arr(out())), (uint(2), uint(200_000))
        )
    )
    V["body keys out of order"] = tx(
        mp((uint(2), uint(200_000)), (uint(0), set258(txin())), (uint(1), arr(out())))
    )
    V["body duplicate fee key"] = tx(
        mp(
            (uint(0), set258(txin())),
            (uint(1), arr(out())),
            (uint(2), uint(1)),
            (uint(2), uint(200_000)),
        )
    )
    V["body unknown key 99"] = tx(body((uint(99), uint(0))))
    V["body missing fee"] = tx(mp((uint(0), set258(txin())), (uint(1), arr(out()))))
    V["outputs indefinite array"] = tx(body(outputs=b"\x9f" + out() + b"\xff"))

    # --- tx envelope ----------------------------------------------------------------
    V["is_valid as int 1"] = tx(valid=uint(1))
    V["trailing byte after tx"] = tx() + b"\x00"
    V["tx 5-element array"] = arr(body(), wits(), TRUE, NULL, NULL)
    V["tx 3-element array (no is_valid)"] = arr(body(), wits(), NULL)

    # --- redeemers ------------------------------------------------------------------
    V["redeemer ex units Word64 max"] = tx(
        w=wits(None, redeemers(arr(uint((1 << 64) - 1), uint((1 << 64) - 1))))
    )
    V["redeemer ex units mem negative"] = tx(
        w=wits(None, redeemers(arr(nint(-1), uint(1))))
    )
    V["redeemer ex units steps > Word64"] = tx(
        w=wits(None, redeemers(arr(uint(1), bignum(1 << 64))))
    )
    V["redeemer ex units as bignum"] = tx(
        w=wits(None, redeemers(arr(bignum(1), uint(1))))
    )
    V["redeemer ex units 3-element array"] = tx(
        w=wits(None, redeemers(arr(uint(1), uint(1), uint(1))))
    )

    # --- certificates ---------------------------------------------------------------
    V["pool reg metadata hash 20 bytes"] = tx(
        body(certs(pool_reg(meta=arr(text("a"), bs(bytes(20))))))
    )
    V["pool reg metadata hash 32 bytes"] = tx(
        body(certs(pool_reg(meta=arr(text("a"), bs(bytes(32))))))
    )
    V["pool reg relay port 65535"] = tx(
        body(certs(pool_reg(relays=arr(arr(uint(0), uint(65535), NULL, NULL)))))
    )
    V["pool reg relay port 70000"] = tx(
        body(certs(pool_reg(relays=arr(arr(uint(0), uint(70000), NULL, NULL)))))
    )
    V["pool reg relay port -1"] = tx(
        body(certs(pool_reg(relays=arr(arr(uint(0), nint(-1), NULL, NULL)))))
    )
    V["pool reg relay single host name port 70000"] = tx(
        body(certs(pool_reg(relays=arr(arr(uint(1), uint(70000), text("a.b"))))))
    )
    V["pool reg relay ipv4 3 bytes"] = tx(
        body(certs(pool_reg(relays=arr(arr(uint(0), NULL, bs(b"\1\2\3"), NULL)))))
    )
    V["pool reg relay 5-element single host addr"] = tx(
        body(certs(pool_reg(relays=arr(arr(uint(0), NULL, NULL, NULL, NULL)))))
    )
    V["pool reg margin 3/2 (> 1)"] = tx(
        body(certs(pool_reg(margin=tag(30, arr(uint(3), uint(2))))))
    )
    V["pool reg operator 27 bytes"] = tx(body(certs(pool_reg(operator=bs(PKH[:27])))))
    V["pool reg vrf key hash 31 bytes"] = tx(body(certs(pool_reg(vrf=bs(H32[:31])))))
    V["pool reg pledge negative"] = tx(body(certs(pool_reg(pledge=nint(-1)))))
    V["pool reg cost > Word64"] = tx(body(certs(pool_reg(cost=bignum(1 << 64)))))
    V["pool reg metadata 3-element array"] = tx(
        body(certs(pool_reg(meta=arr(text("a"), bs(bytes(32)), uint(0)))))
    )
    V["pool retirement epoch negative"] = tx(
        body(certs(arr(uint(4), bs(PKH), nint(-1))))
    )
    V["pool retirement 4-element array"] = tx(
        body(certs(arr(uint(4), bs(PKH), uint(1), uint(0))))
    )
    V["stake reg (tag 0) 3-element array"] = tx(
        body(certs(arr(uint(0), CRED, uint(0))))
    )
    V["stake deleg pool hash 27 bytes"] = tx(
        body(certs(arr(uint(2), CRED, bs(PKH[:27]))))
    )
    V["vote deleg DRep [2, hash] (extra field)"] = tx(
        body(certs(arr(uint(9), CRED, arr(uint(2), bs(PKH)))))
    )
    V["vote deleg DRep keyhash 27 bytes"] = tx(
        body(certs(arr(uint(9), CRED, arr(uint(0), bs(PKH[:27])))))
    )
    V["vote deleg DRep [0] (missing hash)"] = tx(
        body(certs(arr(uint(9), CRED, arr(uint(0)))))
    )
    V["reg cert credential 3-array"] = tx(
        body(certs(arr(uint(7), arr(uint(0), bs(PKH), uint(0)), uint(2_000_000))))
    )
    V["reg cert credential 1-array"] = tx(
        body(certs(arr(uint(7), arr(uint(0)), uint(2_000_000))))
    )
    V["reg cert credential hash 27 bytes"] = tx(
        body(certs(arr(uint(7), arr(uint(0), bs(PKH[:27])), uint(2_000_000))))
    )
    V["reg cert credential hash as text"] = tx(
        body(certs(arr(uint(7), arr(uint(0), text(PKH.hex())), uint(2_000_000))))
    )
    V["reg cert (tag 7) coin negative"] = tx(body(certs(arr(uint(7), CRED, nint(-1)))))
    V["reg cert (tag 7) coin > Word64"] = tx(
        body(certs(arr(uint(7), CRED, bignum(1 << 64))))
    )
    V["reg cert (tag 7) coin as bignum"] = tx(
        body(certs(arr(uint(7), CRED, bignum(2_000_000))))
    )
    V["unreg cert (tag 8) refund negative"] = tx(
        body(certs(arr(uint(8), CRED, nint(-1))))
    )
    V["reg drep (tag 16) deposit negative"] = tx(
        body(certs(arr(uint(16), CRED, nint(-1), NULL)))
    )
    V["reg drep (tag 16) anchor hash 31 bytes"] = tx(
        body(certs(arr(uint(16), CRED, uint(500), anchor(hsh=bs(H32[:31])))))
    )
    V["auth committee hot (tag 14) 4-element array"] = tx(
        body(certs(arr(uint(14), CRED, CRED, uint(0))))
    )
    V["certs duplicated in set"] = tx(
        body(
            certs(
                arr(uint(7), CRED, uint(2_000_000)), arr(uint(7), CRED, uint(2_000_000))
            )
        )
    )

    # --- governance -----------------------------------------------------------------
    V["proposal anchor url 128 bytes"] = tx(body(proposal(url=b"a" * 128)))
    V["proposal anchor url 129 bytes"] = tx(body(proposal(url=b"a" * 129)))
    V["proposal anchor hash 31 bytes"] = tx(
        body(
            (
                uint(20),
                set258(
                    arr(uint(100), bs(REWARD), arr(uint(6)), anchor(hsh=bs(H32[:31])))
                ),
            )
        )
    )
    V["proposal anchor 3-element array"] = tx(
        body(
            (
                uint(20),
                set258(
                    arr(
                        uint(100),
                        bs(REWARD),
                        arr(uint(6)),
                        arr(text("a"), bs(H32), uint(0)),
                    )
                ),
            )
        )
    )
    V["proposal 5-element array"] = tx(
        body(
            (
                uint(20),
                set258(arr(uint(100), bs(REWARD), arr(uint(6)), anchor(), uint(0))),
            )
        )
    )
    V["proposal deposit negative"] = tx(body(proposal(deposit=nint(-1))))
    V["proposal info action [6, 0] (extra field)"] = tx(
        body(proposal(action=arr(uint(6), uint(0))))
    )
    V["proposal HardFork to PV 11.0"] = tx(
        body(proposal(action=arr(uint(1), NULL, arr(uint(11), uint(0)))))
    )
    V["voting procedures empty map"] = tx(body((uint(19), mp())))
    V["vote gov action index 65535"] = tx(
        body(votes(gaid=gov_action_id(ix=uint(65535))))
    )
    V["vote gov action index 65536"] = tx(
        body(votes(gaid=gov_action_id(ix=uint(65536))))
    )
    V["vote gov action id 3-element array"] = tx(
        body(votes(gaid=arr(bs(TXID), uint(0), uint(0))))
    )
    V["vote gov action txid 31 bytes"] = tx(
        body(votes(gaid=gov_action_id(txid=bs(TXID[:31]))))
    )
    V["vote voter 3-element array"] = tx(
        body(votes(voter=arr(uint(4), bs(PKH), uint(0))))
    )
    V["vote voter pool hash 27 bytes"] = tx(
        body(votes(voter=arr(uint(4), bs(PKH[:27]))))
    )
    V["vote procedure 3-element array"] = tx(
        body(votes(proc=arr(uint(1), NULL, uint(0))))
    )
    V["vote procedure anchor hash 31 bytes"] = tx(
        body(votes(proc=arr(uint(1), anchor(hsh=bs(H32[:31])))))
    )
    return V


# --- stage 2: original bytes, collection rules, value rules, protocol versions -----
#
# Each vector names the era and the major protocol version it is decoded at. Conway
# decodes at 9 and later; Babbage, which decodes at 7 (its ``eraProtVerLow``), gives
# the rules before version 9 with a body decoder that has no Conway guards.

CONWAY, BABBAGE = ("conway", 10), ("babbage", 7)

# Plutus data and native scripts in a non-minimal encoding: the same values encode
# shorter, so a hash taken over a re-encoding differs from Haskell's.
DATUM_NONMIN = tag(121, arr(b"\x1a\x00\x00\x00\x01"))  # Constr 0 [1], int as 4 bytes
DATUM_INDEF = tag(
    121, b"\x9f" + uint(1) + uint(2) + b"\xff"
)  # Constr 0 [1, 2], indefinite
DATUM_INT = b"\x19\x00\x2a"  # 42 as a 2-byte uint
SCRIPT_NONMIN = arr(uint(4), b"\x1a\x00\x00\x00\x0a")  # InvalidBefore 10, 4-byte int
SCRIPT_SIG = arr(uint(0), bs(PKH))
PLUTUS_V2 = bs(b"\x01\x02\x03\x04")


def untagged_wits(*extra: tuple) -> bytes:
    return mp((uint(0), arr(arr(bs(VKEY), bs(SIG)))), *extra)


def stage2_vectors() -> dict:
    V = {}

    # Fix 1: original bytes of the body, witness set, datums, redeemers, scripts,
    # auxiliary data and outputs.
    V["s2 valid: witness datums non-minimal int and indefinite"] = (
        tx(w=wits(None, (uint(4), set258(DATUM_NONMIN, DATUM_INDEF)))),
        CONWAY,
    )
    V["s2 valid: witness datums untagged, length header non-minimal"] = (
        tx(w=wits(None, (uint(4), b"\x98\x02" + DATUM_NONMIN + DATUM_INT))),
        CONWAY,
    )
    V["s2 valid: witness datums untagged indefinite"] = (
        tx(w=wits(None, (uint(4), b"\x9f" + DATUM_INT + DATUM_NONMIN + b"\xff"))),
        CONWAY,
    )
    V["s2 valid: witness datums list, map, bytes and empty list"] = (
        tx(
            w=wits(
                None,
                (
                    uint(4),
                    set258(
                        b"\x98\x02\x01\x02",
                        b"\x80",
                        mp((uint(1), uint(2))),
                        bs(b"\x00\x01"),
                        b"\x9f\x01\xff",
                    ),
                ),
            )
        ),
        CONWAY,
    )
    V["s2 valid: redeemers map, ex units non-minimal"] = (
        tx(
            w=wits(
                None,
                (
                    uint(5),
                    mp(
                        (
                            arr(uint(0), uint(0)),
                            arr(DATUM_NONMIN, arr(b"\x1a\x00\x00\x00\x01", uint(1))),
                        )
                    ),
                ),
            )
        ),
        CONWAY,
    )
    V["s2 valid: redeemers list form, index non-minimal"] = (
        tx(
            w=wits(
                None,
                (
                    uint(5),
                    arr(arr(uint(0), b"\x19\x00\x00", uint(0), arr(uint(1), uint(1)))),
                ),
            )
        ),
        CONWAY,
    )
    V["s2 valid: native script witness non-minimal"] = (
        tx(w=wits(None, (uint(1), set258(SCRIPT_NONMIN, SCRIPT_SIG)))),
        CONWAY,
    )
    V["s2 valid: aux data metadata non-minimal"] = (
        tx(aux=mp((b"\x19\x02\xd1", mp((text("k"), b"\x1a\x00\x00\x00\x01"))))),
        CONWAY,
    )
    V["s2 valid: aux data alonzo form indefinite"] = (
        tx(aux=tag(259, b"\xbf" + uint(0) + mp((uint(1), uint(2))) + b"\xff")),
        CONWAY,
    )
    V["s2 valid: output inline datum non-minimal"] = (
        tx(
            body(
                outputs=arr(
                    mp(
                        (uint(0), bs(ADDR)),
                        (uint(1), uint(2_000_000)),
                        (uint(2), arr(uint(1), tag(24, bs(DATUM_NONMIN)))),
                    )
                )
            )
        ),
        CONWAY,
    )
    V["s2 valid: output script ref native non-minimal"] = (
        tx(
            body(
                outputs=arr(
                    mp(
                        (uint(0), bs(ADDR)),
                        (uint(1), uint(2_000_000)),
                        (uint(3), tag(24, bs(arr(uint(0), SCRIPT_NONMIN)))),
                    )
                )
            )
        ),
        CONWAY,
    )
    V["s2 valid: output map form keys out of order"] = (
        tx(body(outputs=arr(mp((uint(1), uint(2_000_000)), (uint(0), bs(ADDR)))))),
        CONWAY,
    )
    V["s2 valid: output legacy indefinite array"] = (
        tx(body(outputs=arr(b"\x9f" + bs(ADDR) + uint(2_000_000) + b"\xff"))),
        CONWAY,
    )
    V["s2 valid: output value with empty multiasset map"] = (
        tx(body(outputs=arr(out(val=arr(uint(2_000_000), mp()))))),
        CONWAY,
    )
    V["s2 valid: collateral return map form"] = (
        tx(body((uint(16), mp((uint(0), bs(ADDR)), (uint(1), uint(5)))))),
        CONWAY,
    )
    V["s2 tx as indefinite array"] = (
        b"\x9f" + body() + wits() + TRUE + NULL + b"\xff",
        CONWAY,
    )

    # Fix 7: sets, non-empty fields and required keys (Conway).
    dup_in = (txin(), txin())
    V["s2 inputs duplicated, untagged"] = (tx(body(inputs=arr(*dup_in))), CONWAY)
    V["s2 collateral duplicated"] = (tx(body((uint(13), set258(*dup_in)))), CONWAY)
    V["s2 reference inputs duplicated"] = (
        tx(body((uint(18), set258(*dup_in)))),
        CONWAY,
    )
    V["s2 required signers duplicated"] = (
        tx(body((uint(14), set258(bs(PKH), bs(PKH))))),
        CONWAY,
    )
    V["s2 collateral empty"] = (tx(body((uint(13), set258()))), CONWAY)
    V["s2 required signers empty"] = (tx(body((uint(14), arr()))), CONWAY)
    V["s2 reference inputs empty"] = (tx(body((uint(18), set258()))), CONWAY)
    V["s2 certs empty"] = (tx(body((uint(4), set258()))), CONWAY)
    V["s2 withdrawals empty"] = (tx(body((uint(5), mp()))), CONWAY)
    V["s2 mint empty map"] = (tx(body((uint(9), mp()))), CONWAY)
    V["s2 proposals empty"] = (tx(body((uint(20), set258()))), CONWAY)
    V["s2 donation zero"] = (tx(body((uint(22), uint(0)))), CONWAY)
    V["s2 voting procedures voter with no votes"] = (
        tx(body((uint(19), mp((arr(uint(4), bs(PKH)), mp()))))),
        CONWAY,
    )
    V["s2 body missing inputs"] = (
        tx(mp((uint(1), arr(out())), (uint(2), uint(200_000)))),
        CONWAY,
    )
    V["s2 body missing outputs"] = (
        tx(mp((uint(0), set258(txin())), (uint(2), uint(200_000)))),
        CONWAY,
    )
    V["s2 vkey witnesses empty"] = (tx(w=mp((uint(0), set258()))), CONWAY)
    V["s2 native scripts empty"] = (tx(w=wits(None, (uint(1), arr()))), CONWAY)
    V["s2 datums empty"] = (tx(w=wits(None, (uint(4), set258()))), CONWAY)
    V["s2 redeemers empty map"] = (tx(w=wits(None, (uint(5), mp()))), CONWAY)
    V["s2 redeemers empty list"] = (tx(w=wits(None, (uint(5), arr()))), CONWAY)
    V["s2 plutus v2 scripts duplicated"] = (
        tx(w=wits(None, (uint(6), set258(PLUTUS_V2, PLUTUS_V2)))),
        CONWAY,
    )
    V["s2 plutus v1 scripts empty"] = (tx(w=wits(None, (uint(3), arr()))), CONWAY)
    V["s2 valid: native scripts duplicated"] = (
        tx(w=wits(None, (uint(1), set258(SCRIPT_SIG, SCRIPT_SIG)))),
        CONWAY,
    )
    V["s2 valid: datums duplicated"] = (
        tx(w=wits(None, (uint(4), set258(DATUM_NONMIN, DATUM_NONMIN)))),
        CONWAY,
    )
    V["s2 redeemers map duplicate key"] = (
        tx(
            w=wits(
                None,
                (
                    uint(5),
                    mp(
                        (arr(uint(0), uint(0)), arr(uint(0), arr(uint(1), uint(1)))),
                        (arr(uint(0), uint(0)), arr(uint(1), arr(uint(1), uint(1)))),
                    ),
                ),
            )
        ),
        CONWAY,
    )
    V["s2 witness set key 8"] = (tx(w=wits(None, (uint(8), arr(PLUTUS_V2)))), CONWAY)

    # Fix 8: multi-asset values.
    def ma(name: bytes, qty: bytes) -> bytes:
        return mp((bs(POLICY), mp((bs(name), qty))))

    V["s2 mint zero quantity"] = (tx(body((uint(9), ma(b"a", uint(0))))), CONWAY)
    V["s2 mint empty inner map"] = (tx(body((uint(9), mp((bs(POLICY), mp()))))), CONWAY)
    V["s2 mint asset name 33 bytes"] = (
        tx(body((uint(9), ma(b"a" * 33, uint(1))))),
        CONWAY,
    )

    # Fix 13: the same rules before version 9 (Babbage at its eraProtVerLow, 7).
    bw = untagged_wits()
    bin_ = arr(txin())
    zero = arr(out(val=arr(uint(2_000_000), ma(b"a", uint(0)))))
    empty_inner = arr(out(val=arr(uint(2_000_000), mp((bs(POLICY), mp())))))
    V["s2 babbage baseline"] = (tx(body(inputs=bin_), bw), BABBAGE)
    V["s2 babbage inputs duplicated"] = (tx(body(inputs=arr(*dup_in)), bw), BABBAGE)
    V["s2 babbage inputs tagged set"] = (tx(body(), bw), BABBAGE)
    V["s2 babbage vkey witnesses tagged set"] = (tx(body(inputs=bin_), wits()), BABBAGE)
    V["s2 babbage multiasset zero quantity"] = (
        tx(body(inputs=bin_, outputs=zero), bw),
        BABBAGE,
    )
    V["s2 babbage multiasset empty inner map"] = (
        tx(body(inputs=bin_, outputs=empty_inner), bw),
        BABBAGE,
    )
    V["s2 babbage collateral empty"] = (
        tx(body((uint(13), arr()), inputs=bin_), bw),
        BABBAGE,
    )
    V["s2 babbage datums empty"] = (
        tx(body(inputs=bin_), untagged_wits((uint(4), arr()))),
        BABBAGE,
    )
    V["s2 babbage redeemers map form"] = (
        tx(body(inputs=bin_), untagged_wits(redeemers())),
        BABBAGE,
    )
    V["s2 babbage plutus scripts duplicated"] = (
        tx(body(inputs=bin_), untagged_wits((uint(6), arr(PLUTUS_V2, PLUTUS_V2)))),
        BABBAGE,
    )
    V["s2 babbage datums non-minimal"] = (
        tx(body(inputs=bin_), untagged_wits((uint(4), arr(DATUM_NONMIN, DATUM_INT)))),
        BABBAGE,
    )
    return V


# --- stage 3: governance actions, addresses, pool registration, bootstrap witnesses -

SCRIPT_REWARD = bytes([0xF0]) + PKH  # reward account, testnet, script credential
EURO = "\u20ac".encode()  # 3 UTF-8 bytes


def ratio(n: bytes, d: bytes) -> bytes:
    return tag(30, arr(n, d))


def pool_cert(
    reward: bytes = bs(REWARD),
    owners: bytes = set258(bs(PKH)),
    relays: bytes = arr(),
    meta: bytes = NULL,
    margin: bytes = ratio(uint(1), uint(2)),
    tagged: bool = True,
) -> tuple:
    # Before version 9 the certificates are a plain list (no set tag).
    return (certs if tagged else lambda c: (uint(4), arr(c)))(
        arr(
            uint(3),
            bs(PKH),
            bs(H32),
            uint(0),
            uint(340_000_000),
            margin,
            reward,
            owners,
            relays,
            meta,
        )
    )


def gov(action: bytes, reward: bytes = bs(REWARD), url: bytes = b"a") -> tuple:
    return (uint(20), set258(arr(uint(100), reward, action, anchor(url))))


def hard_fork(version: bytes) -> bytes:
    return arr(uint(1), NULL, version)


def param_change(update: bytes) -> bytes:
    return arr(uint(0), NULL, update, NULL)


def update_committee(
    remove: bytes = set258(), add: bytes = mp(), quorum: bytes = None
) -> bytes:
    return arr(uint(4), NULL, remove, add, quorum or ratio(uint(2), uint(3)))


def bootstrap_wits(*ws: bytes) -> bytes:
    return wits(None, (uint(2), set258(*ws)))


def bootstrap(
    vkey: bytes = bs(VKEY),
    sig: bytes = bs(SIG),
    chain_code: bytes = bs(bytes(32)),
    attributes: bytes = bs(b"\xa0"),
) -> bytes:
    return arr(vkey, sig, chain_code, attributes)


def stage3_vectors() -> dict:
    V = {}

    # Fix 3: governance actions.
    for major, minor in ((9, 0), (10, 0), (11, 0), (12, 0), (13, 0), (0, 0)):
        V[f"s3 HardFork to PV {major}.{minor}"] = (
            tx(body(gov(hard_fork(arr(uint(major), uint(minor)))))),
            CONWAY,
        )
    V["s3 HardFork minor 2^32 - 1"] = (
        tx(body(gov(hard_fork(arr(uint(11), uint((1 << 32) - 1)))))),
        CONWAY,
    )
    V["s3 HardFork minor 2^32"] = (
        tx(body(gov(hard_fork(arr(uint(11), uint(1 << 32)))))),
        CONWAY,
    )
    V["s3 HardFork version 3-element array"] = (
        tx(body(gov(hard_fork(arr(uint(11), uint(0), uint(0)))))),
        CONWAY,
    )
    V["s3 HardFork with previous action id"] = (
        tx(body(gov(arr(uint(1), gov_action_id(), arr(uint(11), uint(0)))))),
        CONWAY,
    )
    V["s3 NewConstitution with guardrails script"] = (
        tx(body(gov(arr(uint(5), NULL, arr(anchor(), bs(PKH)))))),
        CONWAY,
    )
    V["s3 NewConstitution 3-element constitution"] = (
        tx(body(gov(arr(uint(5), NULL, arr(anchor(), NULL, NULL))))),
        CONWAY,
    )
    V["s3 NewConstitution script hash 27 bytes"] = (
        tx(body(gov(arr(uint(5), NULL, arr(anchor(), bs(PKH[:27])))))),
        CONWAY,
    )
    V["s3 NewConstitution anchor url 129 bytes"] = (
        tx(body(gov(arr(uint(5), NULL, arr(anchor(b"a" * 129), NULL))))),
        CONWAY,
    )
    V["s3 ParameterChange cost models"] = (
        tx(
            body(
                gov(
                    param_change(
                        mp((uint(18), mp((uint(0), arr(uint(1), nint(-2), uint(3))))))
                    )
                )
            )
        ),
        CONWAY,
    )
    V["s3 ParameterChange cost models unknown language 5, indefinite list"] = (
        tx(body(gov(param_change(mp((uint(18), mp((uint(5), b"\x9f\x01\xff")))))))),
        CONWAY,
    )
    V["s3 ParameterChange cost models language 256"] = (
        tx(body(gov(param_change(mp((uint(18), mp((uint(256), arr(uint(1)))))))))),
        CONWAY,
    )
    V["s3 ParameterChange cost model parameter 2^63"] = (
        tx(body(gov(param_change(mp((uint(18), mp((uint(0), arr(uint(1 << 63)))))))))),
        CONWAY,
    )
    V["s3 ParameterChange cost model parameter as bignum"] = (
        tx(body(gov(param_change(mp((uint(18), mp((uint(0), arr(bignum(1)))))))))),
        CONWAY,
    )
    V["s3 ParameterChange empty update"] = (tx(body(gov(param_change(mp())))), CONWAY)
    V["s3 ParameterChange key 14 (protocol version)"] = (
        tx(body(gov(param_change(mp((uint(14), arr(uint(11), uint(0)))))))),
        CONWAY,
    )
    V["s3 ParameterChange max header size 65536"] = (
        tx(body(gov(param_change(mp((uint(4), uint(65536))))))),
        CONWAY,
    )
    V["s3 ParameterChange max tx size 2^32"] = (
        tx(body(gov(param_change(mp((uint(3), uint(1 << 32))))))),
        CONWAY,
    )
    V["s3 ParameterChange key deposit 2^64 - 1"] = (
        tx(body(gov(param_change(mp((uint(5), uint((1 << 64) - 1))))))),
        CONWAY,
    )
    V["s3 ParameterChange rho 3/2"] = (
        tx(body(gov(param_change(mp((uint(10), ratio(uint(3), uint(2)))))))),
        CONWAY,
    )
    V["s3 ParameterChange a0 3/2"] = (
        tx(body(gov(param_change(mp((uint(9), ratio(uint(3), uint(2)))))))),
        CONWAY,
    )
    V["s3 ParameterChange a0 negative"] = (
        tx(body(gov(param_change(mp((uint(9), ratio(nint(-1), uint(2)))))))),
        CONWAY,
    )
    V["s3 ParameterChange prices 2/1 and 1/3"] = (
        tx(
            body(
                gov(
                    param_change(
                        mp(
                            (
                                uint(19),
                                arr(ratio(uint(2), uint(1)), ratio(uint(1), uint(3))),
                            )
                        )
                    )
                )
            )
        ),
        CONWAY,
    )
    V["s3 ParameterChange pool threshold 3/2"] = (
        tx(
            body(
                gov(
                    param_change(
                        mp(
                            (
                                uint(25),
                                arr(
                                    *[ratio(uint(1), uint(2))] * 4,
                                    ratio(uint(3), uint(2)),
                                ),
                            )
                        )
                    )
                )
            )
        ),
        CONWAY,
    )
    V["s3 ParameterChange committee term limit 2^32"] = (
        tx(body(gov(param_change(mp((uint(28), uint(1 << 32))))))),
        CONWAY,
    )
    V["s3 UpdateCommittee"] = (
        tx(body(gov(update_committee(set258(CRED), mp((CRED, uint(500))))))),
        CONWAY,
    )
    V["s3 UpdateCommittee quorum 3/2"] = (
        tx(body(gov(update_committee(quorum=ratio(uint(3), uint(2)))))),
        CONWAY,
    )
    V["s3 UpdateCommittee expiry epoch 2^64"] = (
        tx(body(gov(update_committee(add=mp((CRED, bignum(1 << 64))))))),
        CONWAY,
    )
    V["s3 UpdateCommittee removal duplicated"] = (
        tx(body(gov(update_committee(remove=set258(CRED, CRED))))),
        CONWAY,
    )
    V["s3 TreasuryWithdrawals"] = (
        tx(body(gov(arr(uint(2), mp((bs(REWARD), uint(5))), NULL)))),
        CONWAY,
    )
    V["s3 TreasuryWithdrawals account 28 bytes"] = (
        tx(body(gov(arr(uint(2), mp((bs(REWARD[:28]), uint(5))), NULL)))),
        CONWAY,
    )
    V["s3 TreasuryWithdrawals amount negative"] = (
        tx(body(gov(arr(uint(2), mp((bs(REWARD), nint(-1))), NULL)))),
        CONWAY,
    )
    V["s3 proposal return account 28 bytes"] = (
        tx(body(gov(arr(uint(6)), reward=bs(REWARD[:28])))),
        CONWAY,
    )
    V["s3 proposal return account script, testnet"] = (
        tx(body(gov(arr(uint(6)), reward=bs(SCRIPT_REWARD)))),
        CONWAY,
    )
    V["s3 proposal return account enterprise header"] = (
        tx(body(gov(arr(uint(6)), reward=bs(ADDR)))),
        CONWAY,
    )
    V["s3 proposal unknown action 7"] = (tx(body(gov(arr(uint(7))))), CONWAY)

    # Fix 9: addresses.
    def ptr_out(vb: bytes) -> bytes:
        return arr(out(addr=bs(ptr_addr(vb))))

    for name, vb in (
        ("slot 2^32 - 1", varint((1 << 32) - 1) + varint(1) + varint(1)),
        ("slot 2^32", varint(1 << 32) + varint(1) + varint(1)),
        ("tx index 65535", varint(1) + varint(65535) + varint(1)),
        ("tx index 65536", varint(1) + varint(65536) + varint(1)),
        ("cert index 65536", varint(1) + varint(1) + varint(65536)),
        ("slot with leading zero group", b"\x80\x01" + varint(1) + varint(1)),
        ("slot 6 groups", b"\x80" * 5 + b"\x01" + varint(1) + varint(1)),
        ("trailing byte", varint(1) + varint(1) + varint(1) + b"\x00"),
        ("missing cert index", varint(1) + varint(1)),
    ):
        V[f"s3 pointer address {name}"] = (tx(body(outputs=ptr_out(vb))), CONWAY)
    for name, vb in (
        ("slot 2^40", varint(1 << 40) + varint(1) + varint(1)),
        ("tx index 65536", varint(1) + varint(65536) + varint(1)),
        ("slot 2^70 (Word64 wraps)", varint(1 << 70) + varint(1) + varint(1)),
        ("dangling varint", varint(1) + varint(1) + varint(1) + b"\x81"),
        ("trailing byte", varint(1) + varint(1) + varint(1) + b"\x00"),
    ):
        V[f"s3 babbage pointer address {name}"] = (
            tx(body(outputs=ptr_out(vb), inputs=arr(txin())), untagged_wits()),
            BABBAGE,
        )
    V["s3 output reward address"] = (
        tx(body(outputs=arr(out(addr=bs(REWARD))))),
        CONWAY,
    )
    V["s3 output address network 2"] = (
        tx(body(outputs=arr(out(addr=bs(bytes([0x62]) + PKH))))),
        CONWAY,
    )
    V["s3 output base address script/script"] = (
        tx(body(outputs=arr(out(addr=bs(bytes([0x31]) + PKH + PKH))))),
        CONWAY,
    )
    V["s3 output base address 1 byte short"] = (
        tx(body(outputs=arr(out(addr=bs(bytes([0x01]) + PKH + PKH[:27]))))),
        CONWAY,
    )
    V["s3 withdrawal account script, testnet"] = (
        tx(body((uint(5), mp((bs(SCRIPT_REWARD), uint(1)))))),
        CONWAY,
    )
    V["s3 withdrawal account network 2"] = (
        tx(body((uint(5), mp((bs(bytes([0xE2]) + PKH), uint(1)))))),
        CONWAY,
    )
    V["s3 withdrawal account 30 bytes"] = (
        tx(body((uint(5), mp((bs(REWARD + b"\x00"), uint(1)))))),
        CONWAY,
    )
    V["s3 withdrawal enterprise address"] = (
        tx(body((uint(5), mp((bs(ADDR), uint(1)))))),
        CONWAY,
    )

    # Fix 10: pool registration and URL bounds.
    V["s3 pool reg baseline"] = (tx(body(pool_cert())), CONWAY)
    V["s3 pool reg reward account enterprise header"] = (
        tx(body(pool_cert(reward=bs(ADDR)))),
        CONWAY,
    )
    V["s3 pool reg reward account 28 bytes"] = (
        tx(body(pool_cert(reward=bs(REWARD[:28])))),
        CONWAY,
    )
    for name, margin in (
        ("0/1", ratio(uint(0), uint(1))),
        ("1/1", ratio(uint(1), uint(1))),
        ("2/4 (not reduced)", ratio(uint(2), uint(4))),
        ("-1/-2", ratio(nint(-1), nint(-2))),
        ("2^64/2^65 as bignums", ratio(bignum(1 << 64), bignum(1 << 65))),
        ("(2^64)/(2^64 + 1)", ratio(bignum(1 << 64), bignum((1 << 64) + 1))),
        ("-1/2", ratio(nint(-1), uint(2))),
        ("1/0", ratio(uint(1), uint(0))),
        ("untagged [1, 2]", arr(uint(1), uint(2))),
        ("indefinite [1, 2]", tag(30, b"\x9f\x01\x02\xff")),
    ):
        V[f"s3 pool reg margin {name}"] = (tx(body(pool_cert(margin=margin))), CONWAY)
    V["s3 pool reg owners duplicated"] = (
        tx(body(pool_cert(owners=set258(bs(PKH), bs(PKH))))),
        CONWAY,
    )
    V["s3 pool reg owners untagged, empty"] = (
        tx(body(pool_cert(owners=arr()))),
        CONWAY,
    )
    V["s3 pool reg relays null"] = (tx(body(pool_cert(relays=NULL))), CONWAY)
    V["s3 pool reg relays tagged set"] = (
        tx(body(pool_cert(relays=set258(arr(uint(2), text("a.b")))))),
        CONWAY,
    )
    V["s3 pool reg metadata url 128 bytes"] = (
        tx(body(pool_cert(meta=arr(text("a" * 128), bs(bytes(32)))))),
        CONWAY,
    )
    V["s3 pool reg metadata url 129 bytes"] = (
        tx(body(pool_cert(meta=arr(text("a" * 129), bs(bytes(32)))))),
        CONWAY,
    )
    V["s3 pool reg metadata url as bytes"] = (
        tx(body(pool_cert(meta=arr(bs(b"a"), bs(bytes(32)))))),
        CONWAY,
    )
    V["s3 pool reg metadata hash 33 bytes"] = (
        tx(body(pool_cert(meta=arr(text("a"), bs(bytes(33)))))),
        CONWAY,
    )
    for name, dns in (
        ("single host name dns 128 bytes", arr(uint(1), NULL, text("a" * 128))),
        ("single host name dns 129 bytes", arr(uint(1), NULL, text("a" * 129))),
        ("single host name dns null", arr(uint(1), uint(1), NULL)),
        ("multi host name dns 129 bytes", arr(uint(2), text("a" * 129))),
        ("multi host name dns as bytes", arr(uint(2), bs(b"a"))),
        ("ipv6 15 bytes", arr(uint(0), NULL, NULL, bs(bytes(15)))),
        ("ipv4 5 bytes", arr(uint(0), NULL, bs(bytes(5)), NULL)),
    ):
        V[f"s3 pool reg relay {name}"] = (
            tx(body(pool_cert(relays=arr(dns)))),
            CONWAY,
        )
    V["s3 pool reg nested parameters"] = (
        tx(
            body(
                certs(
                    arr(
                        uint(3),
                        arr(
                            bs(PKH),
                            bs(H32),
                            uint(0),
                            uint(340_000_000),
                            ratio(uint(1), uint(2)),
                            bs(REWARD),
                            set258(bs(PKH)),
                            arr(),
                            NULL,
                        ),
                    )
                )
            )
        ),
        CONWAY,
    )
    V["s3 pool reg 10-element parameters"] = (
        tx(
            body(
                certs(
                    arr(
                        uint(3),
                        bs(PKH),
                        bs(H32),
                        uint(0),
                        uint(340_000_000),
                        ratio(uint(1), uint(2)),
                        bs(REWARD),
                        set258(bs(PKH)),
                        arr(),
                        NULL,
                        text("pool1"),
                    )
                )
            )
        ),
        CONWAY,
    )
    V["s3 proposal anchor url 128 bytes of 3-byte characters and 2 ascii"] = (
        tx(body(gov(arr(uint(6)), url=EURO * 42 + b"aa"))),
        CONWAY,
    )
    V["s3 proposal anchor url 43 3-byte characters (129 bytes)"] = (
        tx(body(gov(arr(uint(6)), url=EURO * 43))),
        CONWAY,
    )
    V["s3 drep reg anchor url 129 bytes"] = (
        tx(body(certs(arr(uint(16), CRED, uint(500), anchor(b"a" * 129))))),
        CONWAY,
    )
    V["s3 vote anchor url 129 bytes"] = (
        tx(body(votes(proc=arr(uint(1), anchor(b"a" * 129))))),
        CONWAY,
    )
    bin_ = arr(txin())
    bw = untagged_wits()
    V["s3 babbage pool reg metadata url 64 bytes"] = (
        tx(
            body(
                pool_cert(
                    tagged=False,
                    owners=arr(bs(PKH)),
                    meta=arr(text("a" * 64), bs(bytes(32))),
                ),
                inputs=bin_,
            ),
            bw,
        ),
        BABBAGE,
    )
    V["s3 babbage pool reg metadata url 65 bytes"] = (
        tx(
            body(
                pool_cert(
                    tagged=False,
                    owners=arr(bs(PKH)),
                    meta=arr(text("a" * 65), bs(bytes(32))),
                ),
                inputs=bin_,
            ),
            bw,
        ),
        BABBAGE,
    )
    V["s3 babbage pool reg relay dns 65 bytes"] = (
        tx(
            body(
                pool_cert(
                    tagged=False,
                    owners=arr(bs(PKH)),
                    relays=arr(arr(uint(2), text("a" * 65))),
                ),
                inputs=bin_,
            ),
            bw,
        ),
        BABBAGE,
    )
    V["s3 babbage pool reg owners duplicated"] = (
        tx(
            body(pool_cert(tagged=False, owners=arr(bs(PKH), bs(PKH))), inputs=bin_), bw
        ),
        BABBAGE,
    )

    # Fix 11: bootstrap witnesses.
    V["s3 bootstrap witness"] = (tx(w=bootstrap_wits(bootstrap())), CONWAY)
    V["s3 bootstrap witness chain code 31 bytes"] = (
        tx(w=bootstrap_wits(bootstrap(chain_code=bs(bytes(31))))),
        CONWAY,
    )
    V["s3 bootstrap witness attributes empty"] = (
        tx(w=bootstrap_wits(bootstrap(attributes=bs(b"")))),
        CONWAY,
    )
    V["s3 bootstrap witness signature 63 bytes"] = (
        tx(w=bootstrap_wits(bootstrap(sig=bs(SIG[:63])))),
        CONWAY,
    )
    V["s3 bootstrap witness vkey 33 bytes"] = (
        tx(w=bootstrap_wits(bootstrap(vkey=bs(VKEY + b"\x00")))),
        CONWAY,
    )
    V["s3 bootstrap witness 3-element array"] = (
        tx(w=bootstrap_wits(arr(bs(VKEY), bs(SIG), bs(bytes(32))))),
        CONWAY,
    )
    V["s3 bootstrap witness attributes as text"] = (
        tx(w=bootstrap_wits(bootstrap(attributes=text("a")))),
        CONWAY,
    )
    V["s3 bootstrap witnesses empty set"] = (tx(w=bootstrap_wits()), CONWAY)
    V["s3 bootstrap witnesses same key, two signatures"] = (
        tx(w=bootstrap_wits(bootstrap(), bootstrap(sig=bs(bytes([8]) * 64)))),
        CONWAY,
    )
    return V


# --- Stage 4: review fixes --------------------------------------------------------
#
# Repeated map keys decided per decoder (Plutus data and metadatum maps keep every
# pair, the redeemer map keeps the last entry, ``decodeMap`` fields refuse them from
# version 9 and keep the last entry before), the transaction array with and without
# the is-valid flag, Word32 redeemer indexes, the update field outside Conway, and
# the Plutus data and metadata bounds.

SHELLEY, ALLEGRA, MARY = ("shelley", 2), ("allegra", 3), ("mary", 4)


def datum_wits(*datums: bytes) -> bytes:
    return wits(None, (uint(4), set258(*datums)))


def redeemer_list(data: bytes, index: bytes = uint(0), rtag: bytes = uint(0)):
    return (uint(5), arr(arr(rtag, index, data, arr(uint(1), uint(1)))))


def redeemer_map(data: bytes, index: bytes = uint(0), rtag: bytes = uint(0)):
    return (uint(5), mp((arr(rtag, index), arr(data, arr(uint(1), uint(1))))))


def inline_datum(datum: bytes) -> bytes:
    return arr(
        mp(
            (uint(0), bs(ADDR)),
            (uint(1), uint(2_000_000)),
            (uint(2), arr(uint(1), tag(24, bs(datum)))),
        )
    )


def shelley_body(*extra: tuple) -> bytes:
    return mp(
        (uint(0), arr(txin())),
        (uint(1), arr(out())),
        (uint(2), uint(200_000)),
        (uint(3), uint(1_000)),
        *extra,
    )


def indef_bytes(*chunks: bytes) -> bytes:
    return b"\x5f" + b"".join(bs(c) for c in chunks) + b"\xff"


def indef_text(*chunks: str) -> bytes:
    return b"\x7f" + b"".join(text(c) for c in chunks) + b"\xff"


def stage4_vectors() -> dict:
    V = {}
    dup_map = mp((uint(0), uint(1)), (uint(0), uint(2)))

    # Repeated keys in Plutus data: Data's map is a list of pairs (plutus-core
    # ``PlutusCore/Data.hs`` decodeMap), so every pair is kept.
    V["s4 datum map repeated key"] = (tx(w=datum_wits(dup_map)), CONWAY)
    V["s4 datum constr holding map with repeated key"] = (
        tx(w=datum_wits(tag(121, arr(dup_map)))),
        CONWAY,
    )
    V["s4 datum indefinite map repeated key"] = (
        tx(w=datum_wits(indef_map((uint(0), uint(1)), (uint(0), uint(2))))),
        CONWAY,
    )
    V["s4 datum map repeated key interleaved"] = (
        tx(
            w=datum_wits(mp((uint(0), uint(1)), (uint(1), uint(5)), (uint(0), uint(2))))
        ),
        CONWAY,
    )
    V["s4 datum nested map repeated key"] = (
        tx(w=datum_wits(mp((uint(0), dup_map), (uint(1), arr(dup_map))))),
        CONWAY,
    )
    V["s4 datum map key that repeats inside"] = (
        tx(w=datum_wits(mp((dup_map, uint(1)), (dup_map, uint(2))))),
        CONWAY,
    )
    V["s4 inline datum map repeated key"] = (
        tx(body(outputs=inline_datum(dup_map))),
        CONWAY,
    )
    V["s4 redeemer data map repeated key"] = (
        tx(w=wits(None, redeemer_map(dup_map))),
        CONWAY,
    )
    V["s4 babbage datum map repeated key"] = (
        tx(body(inputs=arr(txin())), untagged_wits((uint(4), arr(dup_map)))),
        BABBAGE,
    )
    V["s4 redeemers map repeated key, different data"] = (
        tx(
            w=wits(
                None,
                (
                    uint(5),
                    mp(
                        (arr(uint(0), uint(0)), arr(uint(7), arr(uint(1), uint(1)))),
                        (arr(uint(1), uint(0)), arr(uint(8), arr(uint(1), uint(1)))),
                        (arr(uint(0), uint(0)), arr(uint(9), arr(uint(2), uint(2)))),
                    ),
                ),
            )
        ),
        CONWAY,
    )

    # Repeated keys in metadata: a metadatum map is a list of pairs
    # (cardano-ledger-core ``Metadata.hs`` decodeMapN); the label map is decodeMap.
    V["s4 metadata nested map repeated key"] = (
        tx(aux=mp((uint(1), mp((text("a"), uint(1)), (text("a"), uint(2)))))),
        CONWAY,
    )
    V["s4 metadata map in list repeated key"] = (
        tx(aux=mp((uint(1), arr(dup_map)))),
        CONWAY,
    )
    V["s4 metadata alonzo form nested map repeated key"] = (
        tx(aux=tag(259, mp((uint(0), mp((uint(1), dup_map)))))),
        CONWAY,
    )
    V["s4 metadata label repeated"] = (
        tx(aux=mp((uint(1), uint(1)), (uint(1), uint(2)))),
        CONWAY,
    )
    V["s4 babbage metadata label repeated"] = (
        tx(
            body(inputs=arr(txin())),
            untagged_wits(),
            aux=mp((uint(1), uint(1)), (uint(1), uint(2))),
        ),
        BABBAGE,
    )

    # Repeated keys in decodeMap fields: refused from version 9, the last entry kept
    # before (cardano-ledger-binary ``Decoder.hs`` decodeMapByKey).
    wdr = (uint(5), mp((bs(REWARD), uint(1)), (bs(REWARD), uint(2))))
    mint = (
        uint(9),
        mp(
            (bs(POLICY), mp((bs(b"a"), uint(1)))), (bs(POLICY), mp((bs(b"b"), uint(2))))
        ),
    )
    mint_inner = (
        uint(9),
        mp((bs(POLICY), mp((bs(b"a"), uint(1)), (bs(b"a"), uint(2))))),
    )
    out_ma = arr(
        out(
            val=arr(
                uint(2_000_000),
                mp(
                    (bs(POLICY), mp((bs(b"a"), uint(1)))),
                    (bs(POLICY), mp((bs(b"a"), uint(2)))),
                ),
            )
        )
    )
    V["s4 withdrawals repeated account"] = (tx(body(wdr)), CONWAY)
    V["s4 mint repeated policy"] = (tx(body(mint)), CONWAY)
    V["s4 mint repeated asset name"] = (tx(body(mint_inner)), CONWAY)
    V["s4 output multiasset repeated policy"] = (tx(body(outputs=out_ma)), CONWAY)
    bin_ = arr(txin())
    bw = untagged_wits()
    V["s4 babbage withdrawals repeated account"] = (
        tx(body(wdr, inputs=bin_), bw),
        BABBAGE,
    )
    V["s4 babbage mint repeated policy"] = (tx(body(mint, inputs=bin_), bw), BABBAGE)
    V["s4 babbage mint repeated asset name"] = (
        tx(body(mint_inner, inputs=bin_), bw),
        BABBAGE,
    )
    V["s4 babbage output multiasset repeated policy"] = (
        tx(body(inputs=bin_, outputs=out_ma), bw),
        BABBAGE,
    )
    V["s4 voting procedures repeated voter"] = (
        tx(
            body(
                (
                    uint(19),
                    mp(
                        (
                            arr(uint(4), bs(PKH)),
                            mp((gov_action_id(), arr(uint(1), NULL))),
                        ),
                        (
                            arr(uint(4), bs(PKH)),
                            mp((gov_action_id(), arr(uint(0), NULL))),
                        ),
                    ),
                )
            )
        ),
        CONWAY,
    )
    # Records (decodeSparse / SparseKeyed) refuse a repeated field at every version.
    V["s4 babbage body fee key repeated"] = (
        tx(body((uint(2), uint(300_000)), inputs=bin_), bw),
        BABBAGE,
    )
    V["s4 babbage output map form key repeated"] = (
        tx(
            body(
                inputs=bin_,
                outputs=arr(
                    mp((uint(0), bs(ADDR)), (uint(1), uint(5)), (uint(1), uint(6)))
                ),
            ),
            bw,
        ),
        BABBAGE,
    )
    V["s4 witness set key repeated"] = (
        tx(
            w=mp(
                (uint(0), set258(arr(bs(VKEY), bs(SIG)))),
                (uint(0), set258(arr(bs(VKEY), bs(SIG)))),
            )
        ),
        CONWAY,
    )

    # The transaction array (cardano-ledger-alonzo ``Tx.hs`` decCBOR): the is-valid
    # flag only when the third element is a bool; Shelley to Mary have no flag.
    md = mp((uint(1), uint(1)))
    V["s4 tx 3 elements with aux data"] = (arr(body(), wits(), md), CONWAY)
    V["s4 tx 3 elements with null aux data"] = (arr(body(), wits(), NULL), CONWAY)
    V["s4 tx 3 elements ending in false"] = (arr(body(), wits(), FALSE), CONWAY)
    V["s4 tx 3 elements ending in true"] = (arr(body(), wits(), TRUE), CONWAY)
    V["s4 tx indefinite 3 elements with aux data"] = (
        b"\x9f" + body() + wits() + md + b"\xff",
        CONWAY,
    )
    V["s4 tx 4 elements, aux data then bool"] = (arr(body(), wits(), md, TRUE), CONWAY)
    V["s4 tx 5 elements"] = (arr(body(), wits(), TRUE, NULL, NULL), CONWAY)
    V["s4 babbage tx 3 elements with aux data"] = (
        arr(body(inputs=bin_), bw, md),
        BABBAGE,
    )
    V["s4 shelley tx with metadata"] = (arr(shelley_body(), bw, md), SHELLEY)
    V["s4 shelley tx without aux data"] = (arr(shelley_body(), bw, NULL), SHELLEY)
    V["s4 shelley tx with is-valid flag"] = (
        arr(shelley_body(), bw, TRUE, NULL),
        SHELLEY,
    )
    V["s4 shelley metadata text 65 bytes"] = (
        arr(shelley_body(), bw, mp((uint(1), text("a" * 65)))),
        SHELLEY,
    )
    V["s4 allegra metadata text 65 bytes"] = (
        arr(shelley_body(), bw, mp((uint(1), text("a" * 65)))),
        ALLEGRA,
    )
    V["s4 mary tx with metadata"] = (arr(shelley_body(), bw, md), MARY)

    # Redeemer indexes are Word32, tags Word8 (``decCBORGroup`` of ``PlutusPurpose
    # AsIx``).
    big = 1 << 32
    V["s4 redeemer map index 2^32 - 1"] = (
        tx(w=wits(None, redeemer_map(uint(0), uint(big - 1)))),
        CONWAY,
    )
    V["s4 redeemer map index 2^32"] = (
        tx(w=wits(None, redeemer_map(uint(0), uint(big)))),
        CONWAY,
    )
    V["s4 redeemer list index 2^32"] = (
        tx(w=wits(None, redeemer_list(uint(0), uint(big)))),
        CONWAY,
    )
    V["s4 redeemer map index as bignum"] = (
        tx(w=wits(None, redeemer_map(uint(0), bignum(1)))),
        CONWAY,
    )
    V["s4 redeemer map tag 6"] = (
        tx(w=wits(None, redeemer_map(uint(0), rtag=uint(6)))),
        CONWAY,
    )
    V["s4 redeemer map tag 5"] = (
        tx(w=wits(None, redeemer_map(uint(0), rtag=uint(5)))),
        CONWAY,
    )
    V["s4 babbage redeemer tag 3"] = (
        tx(body(inputs=bin_), untagged_wits(redeemer_list(uint(0), rtag=uint(3)))),
        BABBAGE,
    )
    V["s4 babbage redeemer tag 4"] = (
        tx(body(inputs=bin_), untagged_wits(redeemer_list(uint(0), rtag=uint(4)))),
        BABBAGE,
    )
    V["s4 babbage redeemer index 2^32"] = (
        tx(body(inputs=bin_), untagged_wits(redeemer_list(uint(0), uint(big)))),
        BABBAGE,
    )
    V["s4 redeemer map tag as bool"] = (
        tx(w=wits(None, redeemer_map(uint(0), rtag=TRUE))),
        CONWAY,
    )

    # The update field (body key 6) exists up to Babbage, not in Conway.
    update = arr(mp((bs(bytes(28)), mp((uint(0), uint(44))))), uint(0))
    V["s4 body update field"] = (tx(body((uint(6), update))), CONWAY)
    V["s4 babbage body update field"] = (
        tx(body((uint(6), update), inputs=bin_), bw),
        BABBAGE,
    )

    # Plutus data bounds (plutus-core ``PlutusCore/Data.hs`` decodeData).
    V["s4 datum bytes 64"] = (tx(w=datum_wits(bs(bytes(64)))), CONWAY)
    V["s4 datum bytes 65"] = (tx(w=datum_wits(bs(bytes(65)))), CONWAY)
    V["s4 datum indefinite bytes chunks 64 and 64"] = (
        tx(w=datum_wits(indef_bytes(bytes(64), bytes(64)))),
        CONWAY,
    )
    V["s4 datum indefinite bytes chunk 65"] = (
        tx(w=datum_wits(indef_bytes(bytes(65)))),
        CONWAY,
    )
    V["s4 datum bytes 65 inside constr"] = (
        tx(w=datum_wits(tag(121, arr(bs(bytes(65)))))),
        CONWAY,
    )
    V["s4 inline datum bytes 65"] = (
        tx(body(outputs=inline_datum(bs(bytes(65))))),
        CONWAY,
    )
    V["s4 inline datum tag 200"] = (
        tx(body(outputs=inline_datum(tag(200, arr())))),
        CONWAY,
    )
    V["s4 redeemer data bytes 65"] = (
        tx(w=wits(None, redeemer_map(bs(bytes(65))))),
        CONWAY,
    )
    V["s4 redeemer list data tag 200"] = (
        tx(w=wits(None, redeemer_list(tag(200, arr())))),
        CONWAY,
    )
    V["s4 datum tag 200"] = (tx(w=datum_wits(tag(200, arr()))), CONWAY)
    V["s4 datum tag 128"] = (tx(w=datum_wits(tag(128, arr()))), CONWAY)
    V["s4 datum tag 127"] = (tx(w=datum_wits(tag(127, arr()))), CONWAY)
    V["s4 datum tag 1280"] = (tx(w=datum_wits(tag(1280, arr()))), CONWAY)
    V["s4 datum tag 1400"] = (tx(w=datum_wits(tag(1400, arr()))), CONWAY)
    V["s4 datum tag 1401"] = (tx(w=datum_wits(tag(1401, arr()))), CONWAY)
    V["s4 datum tag 121 non-minimal head"] = (
        tx(w=datum_wits(b"\xd9\x00\x79" + arr())),
        CONWAY,
    )
    V["s4 datum tag 121 holding a map"] = (
        tx(w=datum_wits(tag(121, mp((uint(0), uint(1)))))),
        CONWAY,
    )
    V["s4 datum tag 121 holding an int"] = (tx(w=datum_wits(tag(121, uint(0)))), CONWAY)
    V["s4 datum tag 102"] = (tx(w=datum_wits(tag(102, arr(uint(5), arr())))), CONWAY)
    V["s4 datum tag 102 indefinite"] = (
        tx(w=datum_wits(tag(102, b"\x9f" + uint(5) + arr(uint(1)) + b"\xff"))),
        CONWAY,
    )
    V["s4 datum tag 102 three elements"] = (
        tx(w=datum_wits(tag(102, arr(uint(5), arr(), uint(0))))),
        CONWAY,
    )
    V["s4 datum tag 102 one element"] = (
        tx(w=datum_wits(tag(102, arr(uint(5))))),
        CONWAY,
    )
    V["s4 datum tag 102 constructor 2^64"] = (
        tx(w=datum_wits(tag(102, arr(bignum(1 << 64), arr())))),
        CONWAY,
    )
    V["s4 datum tag 102 constructor as bignum"] = (
        tx(w=datum_wits(tag(102, arr(bignum(5), arr())))),
        CONWAY,
    )
    V["s4 datum tag 102 constructor negative"] = (
        tx(w=datum_wits(tag(102, arr(nint(-1), arr())))),
        CONWAY,
    )
    V["s4 datum tag 102 fields not a list"] = (
        tx(w=datum_wits(tag(102, arr(uint(5), uint(0))))),
        CONWAY,
    )
    V["s4 datum tag 102 holding a map"] = (
        tx(w=datum_wits(tag(102, mp((uint(5), arr()))))),
        CONWAY,
    )
    V["s4 datum bignum 64 bytes"] = (
        tx(w=datum_wits(tag(2, bs(b"\x01" * 64)))),
        CONWAY,
    )
    V["s4 datum bignum 65 bytes"] = (
        tx(w=datum_wits(tag(2, bs(b"\x01" * 65)))),
        CONWAY,
    )
    V["s4 datum negative bignum"] = (tx(w=datum_wits(tag(3, bs(b"\x01" * 9)))), CONWAY)
    V["s4 datum bignum indefinite bytes"] = (
        tx(w=datum_wits(tag(2, indef_bytes(b"\x01" * 64, b"\x01")))),
        CONWAY,
    )
    V["s4 datum bignum tag non-minimal head"] = (
        tx(w=datum_wits(b"\xd8\x02" + bs(b"\x01"))),
        CONWAY,
    )
    V["s4 datum bignum holding an int"] = (tx(w=datum_wits(tag(2, uint(1)))), CONWAY)
    V["s4 datum text"] = (tx(w=datum_wits(text("a"))), CONWAY)
    V["s4 datum true"] = (tx(w=datum_wits(TRUE)), CONWAY)
    V["s4 datum null"] = (tx(w=datum_wits(NULL)), CONWAY)
    V["s4 datum float"] = (tx(w=datum_wits(b"\xf9\x3c\x00")), CONWAY)
    V["s4 datum tag 258"] = (tx(w=datum_wits(tag(258, arr()))), CONWAY)
    V["s4 datum self-described"] = (tx(w=datum_wits(tag(55799, uint(1)))), CONWAY)
    V["s4 datum tag 24"] = (tx(w=datum_wits(tag(24, bs(uint(1))))), CONWAY)
    V["s4 datum uint 8-byte head"] = (
        tx(w=datum_wits(b"\x1b" + (1).to_bytes(8, "big"))),
        CONWAY,
    )

    # Metadata bounds (cardano-ledger-core ``Metadata.hs`` decodeMetadatum): text and
    # bytes at most 64 bytes from version 3, integers only as major types 0 and 1,
    # labels Word64.
    def meta(v: bytes) -> bytes:
        return mp((uint(1), v))

    V["s4 metadata text 64 bytes"] = (tx(aux=meta(text("a" * 64))), CONWAY)
    V["s4 metadata text 65 bytes"] = (tx(aux=meta(text("a" * 65))), CONWAY)
    V["s4 metadata text 65 UTF-8 bytes"] = (
        tx(aux=meta(text("a" * 62 + "\u20ac"))),
        CONWAY,
    )
    V["s4 metadata indefinite text 65 bytes"] = (
        tx(aux=meta(indef_text("a" * 40, "a" * 25))),
        CONWAY,
    )
    V["s4 metadata bytes 64"] = (tx(aux=meta(bs(bytes(64)))), CONWAY)
    V["s4 metadata bytes 65"] = (tx(aux=meta(bs(bytes(65)))), CONWAY)
    V["s4 metadata indefinite bytes 64"] = (
        tx(aux=meta(indef_bytes(bytes(40), bytes(24)))),
        CONWAY,
    )
    V["s4 metadata indefinite bytes 65"] = (
        tx(aux=meta(indef_bytes(bytes(40), bytes(25)))),
        CONWAY,
    )
    V["s4 metadata nested text 65 bytes"] = (
        tx(aux=meta(arr(mp((text("k"), text("a" * 65)))))),
        CONWAY,
    )
    V["s4 metadata map key text 65 bytes"] = (
        tx(aux=meta(mp((text("a" * 65), uint(1))))),
        CONWAY,
    )
    V["s4 metadata bignum 1"] = (tx(aux=meta(bignum(1))), CONWAY)
    V["s4 metadata integer 2^64 - 1"] = (tx(aux=meta(uint((1 << 64) - 1))), CONWAY)
    V["s4 metadata integer -2^64"] = (tx(aux=meta(nint(-(1 << 64)))), CONWAY)
    V["s4 metadata label bignum"] = (tx(aux=mp((bignum(1), uint(1)))), CONWAY)
    V["s4 metadata label 2^64 - 1"] = (
        tx(aux=mp((uint((1 << 64) - 1), uint(1)))),
        CONWAY,
    )
    V["s4 metadata label negative"] = (tx(aux=mp((nint(-1), uint(1)))), CONWAY)
    V["s4 metadata label text"] = (tx(aux=mp((text("a"), uint(1)))), CONWAY)
    V["s4 metadata tag"] = (tx(aux=meta(tag(121, arr()))), CONWAY)
    V["s4 metadata true"] = (tx(aux=meta(TRUE)), CONWAY)
    V["s4 metadata null"] = (tx(aux=meta(NULL)), CONWAY)
    V["s4 metadata float"] = (tx(aux=meta(b"\xf9\x3c\x00")), CONWAY)
    V["s4 metadata self-described"] = (tx(aux=meta(tag(55799, uint(1)))), CONWAY)
    V["s4 metadata alonzo form text 65 bytes"] = (
        tx(aux=tag(259, mp((uint(0), meta(text("a" * 65)))))),
        CONWAY,
    )
    V["s4 metadata array form text 65 bytes"] = (
        tx(aux=arr(meta(text("a" * 65)), arr())),
        CONWAY,
    )
    V["s4 babbage metadata bytes 65"] = (
        tx(body(inputs=bin_), bw, aux=meta(bs(bytes(65)))),
        BABBAGE,
    )
    return V


# --- stage 5: address error texts ---------------------------------------------------
#
# Every malformed address below is rejected by Haskell with a text the fork
# reproduces exactly (test_address_error_text.py): the Shelley header shown as
# ``Show Header`` shows it (``Address.hs:543-544``), the Byron decoder that the
# header 0x82 selects (``Address.hs:655-675, 695-703``) with cborg's and
# cardano-ledger-binary's texts, and the account address texts
# (``Address.hs:933-948``). The accepted rows pin what the Byron decoder lets
# through (non-minimal heads, unknown attributes).


def byron_addr(
    payload: bytes, crc: bytes = None, tag_head: bytes = b"\xd8\x18"
) -> bytes:
    """``[tag 24 (bytes payload), crc]`` with the CRC32 of the payload by default."""
    import zlib

    return b"\x82" + tag_head + bs(payload) + (crc or uint(zlib.crc32(payload)))


def byron_payload(root: bytes = None, attrs: bytes = None, typ: bytes = None) -> bytes:
    """``[root, attributes, address type]``, a valid key address by default."""
    return arr(
        root if root is not None else bs(PKH),
        attrs if attrs is not None else mp(),
        typ if typ is not None else uint(0),
    )


def stage5_vectors() -> dict:
    import zlib

    V = {}
    good = byron_payload()

    def out_addr(name, addr, era=CONWAY):
        if era == CONWAY:
            raw = tx(body(outputs=arr(out(addr=bs(addr)))))
        elif era == BABBAGE:
            raw = tx(
                body(outputs=arr(out(addr=bs(addr))), inputs=arr(txin())),
                untagged_wits(),
            )
        else:
            raw = arr(
                mp(
                    (uint(0), arr(txin())),
                    (uint(1), arr(out(addr=bs(addr)))),
                    (uint(2), uint(200_000)),
                    (uint(3), uint(1_000)),
                ),
                untagged_wits(),
                NULL,
            )
        V[f"s5 {name}"] = (raw, era)

    def payload(name, p):
        out_addr(f"byron payload {name}", byron_addr(p))

    def attrs(name, a):
        payload(f"attributes {name}", byron_payload(attrs=a))

    # Shelley headers below 0x80 show without leading zeros.
    for h_ in (0x02, 0x0E, 0x80, 0x83):
        out_addr(f"shelley header {h_:#04x}", bytes([h_]) + PKH + PKH)
    out_addr("shelley header 0x02 at babbage", bytes([0x02]) + PKH + PKH, BABBAGE)
    out_addr("shelley header 0x02 at mary", bytes([0x02]) + PKH + PKH, MARY)

    # The header 0x82 selects the Byron decoder, whatever follows it.
    out_addr("byron lone header", b"\x82")
    out_addr("byron lone header at babbage", b"\x82", BABBAGE)
    out_addr("byron lone header at mary", b"\x82", MARY)
    out_addr("byron header then uint", b"\x82\x00")
    out_addr("byron header then break", b"\x82\xff")
    out_addr("byron header then reserved head", b"\x82\x1c")
    out_addr("byron header then cut uint16", b"\x82\x19")
    out_addr("byron header then cut tag", b"\x82\xd8")
    out_addr("byron tag only", b"\x82\xd8\x18")
    out_addr("byron bytes head cut", b"\x82\xd8\x18\x58")
    out_addr("byron bytes payload cut", b"\x82\xd8\x18\x58\x21" + good[:10])
    out_addr("byron bytes reserved head", b"\x82\xd8\x18\x5c" + good)
    out_addr("byron untagged payload", b"\x82" + bs(good) + uint(zlib.crc32(good)))
    out_addr("byron tag 25", byron_addr(good, tag_head=b"\xd8\x19"))
    out_addr("byron tag 0", b"\x82\xc0\x00")
    out_addr("byron tag 24 on uint", b"\x82\xd8\x18\x05\x00")
    out_addr("byron tag 24 on text", b"\x82\xd8\x18" + text("ab") + uint(0))
    out_addr(
        "byron tag 24 on indefinite bytes",
        b"\x82\xd8\x18\x5f" + bs(good) + b"\xff" + uint(zlib.crc32(good)),
    )
    out_addr("byron crc missing", b"\x82\xd8\x18" + bs(good))
    out_addr("byron crc cut", b"\x82\xd8\x18" + bs(good) + b"\x1a\x00")
    out_addr("byron crc text", byron_addr(good, text("a")))
    out_addr("byron crc 2^32", byron_addr(good, uint(1 << 32)))
    out_addr("byron crc negative", byron_addr(good, nint(-1)))
    out_addr("byron crc reserved head", byron_addr(good, b"\x1c"))
    out_addr("byron crc wrong", byron_addr(good, uint(1)))
    out_addr(
        "byron crc wrong and bad payload",
        byron_addr(byron_payload(typ=uint(7)), uint(5)),
    )
    out_addr("byron crc wrong and trailing byte", byron_addr(good, uint(5)) + b"\x00")
    for name, tail in (
        ("NUL", b"\x00"),
        ("SOH DEL", b"\x01\x7f"),
        ("high, quote, backslash, newline", b"\x80\xff\x22\x5c\x0a\x41"),
        ("SOH then digit", b"\x01\x32"),
        ("SO then H", b"\x0e\x48"),
        ("high then digit", b"\xc8\x35"),
        ("DEL then digit", b"\x7f\x31"),
        ("every control character", bytes(range(33))),
    ):
        out_addr(f"byron trailing bytes {name}", byron_addr(good) + tail)
    out_addr("byron trailing byte at mary", byron_addr(good) + b"\x00", MARY)
    payload("not a list", uint(1))
    payload("list of 4", arr(bs(PKH), mp(), uint(0), uint(0)))
    payload("indefinite list", b"\x9f" + bs(PKH) + mp() + uint(0) + b"\xff")
    payload("reserved list head", b"\x9c" + bs(PKH) + mp() + uint(0))
    payload("empty", b"")
    payload("cut", good[:-1])
    payload("trailing byte", good + b"\x00")
    payload("root text", byron_payload(root=text("a" * 28)))
    payload("root uint", byron_payload(root=uint(5)))
    payload("root 29 bytes", byron_payload(root=bs(PKH + b"\x00")))
    payload("root 0 bytes", byron_payload(root=bs(b"")))
    payload("root indefinite", byron_payload(root=b"\x5f" + bs(PKH) + b"\xff"))
    payload("root bytes cut", b"\x83\x58\x1c" + PKH[:3])
    for name, t in (
        ("text", text("a")),
        ("256", uint(256)),
        ("negative", nint(-1)),
        ("null", b"\xf6"),
        ("1", uint(1)),
        ("3", uint(3)),
        ("7", uint(7)),
        ("24", uint(24)),
        ("0 in one extra byte", b"\x18\x00"),
        ("2 in two extra bytes", b"\x19\x00\x02"),
        ("2 in eight extra bytes", b"\x1b" + (2).to_bytes(8, "big")),
        ("300 in eight extra bytes", b"\x1b" + (300).to_bytes(8, "big")),
    ):
        payload(f"type {name}", byron_payload(typ=t))
    payload("type 7 and trailing byte", byron_payload(typ=uint(7)) + b"\x00")
    attrs("as a list", arr())
    attrs("indefinite map", b"\xbf\xff")
    attrs("key text", mp((text("a"), bs(b""))))
    attrs("key 300", mp((uint(300), bs(b""))))
    attrs("value uint", mp((uint(5), uint(0))))
    attrs("value indefinite bytes", mp((uint(5), b"\x5f\x41\x00\xff")))
    attrs("repeated key", mp((uint(5), bs(b"")), (uint(5), bs(b""))))
    attrs("keys descending", mp((uint(6), bs(b"")), (uint(5), bs(b""))))
    attrs(
        "repeated key then bad value",
        mp((uint(5), bs(b"")), (uint(5), bs(b"")), (uint(6), uint(1))),
    )
    attrs("map cut", b"\xa2" + uint(5) + bs(b""))
    for name, v in (
        ("trailing byte", b"\x00\x00"),
        ("text", text("a")),
        ("empty", b""),
        ("2^33", uint(1 << 33)),
        ("negative", nint(-1)),
        ("1 in four extra bytes", b"\x1a\x00\x00\x00\x01"),
        ("1 in two extra bytes", b"\x19\x00\x01"),
        ("5 in one extra byte", b"\x18\x05"),
        ("5 in eight extra bytes", b"\x1b" + (5).to_bytes(8, "big")),
    ):
        attrs(f"network magic {name}", mp((uint(2), bs(v))))
    for name, v in (
        ("uint", uint(3)),
        ("trailing byte", bs(b"a") + b"\x00"),
        ("indefinite bytes", b"\x5f\x41\x00\xff"),
        ("empty", b""),
        ("non-minimal length", b"\x58\x01\x00"),
    ):
        attrs(f"derivation path {name}", mp((uint(1), bs(v))))
    attrs(
        "derivation path and network magic both bad",
        mp((uint(1), bs(uint(3))), (uint(2), bs(b""))),
    )
    attrs(
        "bad derivation path, bad key 5 value",
        mp((uint(1), bs(uint(3))), (uint(5), uint(0))),
    )
    payload(
        "bad derivation path and type 7",
        byron_payload(attrs=mp((uint(1), bs(uint(3)))), typ=uint(7)),
    )
    # Accepted: the Byron decoder does not ask for minimal heads outside the
    # canonical decoders, and keeps unknown attributes.
    out_addr("valid byron", byron_addr(good))
    out_addr("valid byron at mary", byron_addr(good), MARY)
    payload("valid redeem type", byron_payload(typ=uint(2)))
    attrs("valid unknown key 5", mp((uint(5), bs(b"\x00"))))
    attrs("valid network magic", mp((uint(2), bs(uint(1097911063)))))
    attrs("valid derivation path", mp((uint(1), bs(bs(b"xyz")))))
    attrs("valid key 5 in two extra bytes", mp((b"\x19\x00\x05", bs(b""))))
    attrs("valid value length non-minimal", mp((uint(5), b"\x58\x01\x00")))
    attrs("valid map head non-minimal", b"\xb8\x00")
    payload("valid list head non-minimal", b"\x98\x03" + bs(PKH) + mp() + uint(0))
    payload("valid root length non-minimal", byron_payload(root=b"\x59\x00\x1c" + PKH))
    out_addr(
        "valid byron crc non-minimal",
        byron_addr(good, b"\x1b" + zlib.crc32(good).to_bytes(8, "big")),
    )
    out_addr(
        "valid byron tag in eight extra bytes",
        byron_addr(good, tag_head=b"\xdb" + (24).to_bytes(8, "big")),
    )
    out_addr(
        "valid byron payload length non-minimal",
        b"\x82\xd8\x18\x59\x00" + bytes([len(good)]) + good + uint(zlib.crc32(good)),
    )

    def account(name, a):
        V[f"s5 withdrawal account {name}"] = (
            tx(body((uint(5), mp((bs(a), uint(1)))))),
            CONWAY,
        )

    account("empty", b"")
    account("header only", b"\xe1")
    account("header 0x82", b"\x82")
    account("header 0x02", bytes([0x02]) + PKH)
    account("27-byte hash", b"\xe1" + PKH[:27])
    account("trailing byte", b"\xe1" + PKH + b"\x00")
    account("network 2", b"\xe2" + PKH)

    # An address or account address is ``decCBOR @ShortByteString``, cborg's
    # ``decodeByteArray``: anything but a definite-length byte string fails with
    # "expected string", an indefinite-length byte string included.
    def item(name, raw, era=CONWAY):
        V[f"s5 address item {name}"] = (raw, era)

    def chunks(b):
        return b"\x5f" + bs(b[:5]) + bs(b[5:]) + b"\xff"

    for name, x in (
        ("uint", uint(5)),
        ("null", NULL),
        ("array", arr()),
        ("map", mp()),
        ("tag 24", tag(24, bs(ADDR))),
        ("indefinite bytes", chunks(ADDR)),
        ("indefinite bytes, one chunk", b"\x5f" + bs(ADDR) + b"\xff"),
    ):
        item(f"output {name}", tx(body(outputs=arr(arr(x, uint(2_000_000))))))
    out_map = mp((uint(0), chunks(ADDR)), (uint(1), uint(2_000_000)))
    item("map output indefinite bytes", tx(body(outputs=arr(out_map))))
    item(
        "collateral return indefinite bytes",
        tx(body((uint(16), arr(chunks(ADDR), uint(2_000_000))))),
    )
    item(
        "output indefinite bytes at mary",
        arr(
            mp(
                (uint(0), arr(txin())),
                (uint(1), arr(arr(chunks(ADDR), uint(5)))),
                (uint(2), uint(200_000)),
                (uint(3), uint(1_000)),
            ),
            untagged_wits(),
            NULL,
        ),
        MARY,
    )
    item(
        "withdrawal account indefinite bytes",
        tx(body((uint(5), mp((chunks(REWARD), uint(1)))))),
    )
    item(
        "pool reward account indefinite bytes",
        tx(
            body(
                certs(
                    arr(
                        uint(3),
                        bs(PKH),
                        bs(H32),
                        uint(0),
                        uint(340_000_000),
                        tag(30, arr(uint(1), uint(2))),
                        chunks(REWARD),
                        set258(bs(PKH)),
                        arr(),
                        NULL,
                    )
                )
            )
        ),
    )
    item(
        "proposal return account indefinite bytes",
        tx(
            body(
                (
                    uint(20),
                    set258(arr(uint(100), chunks(REWARD), arr(uint(6)), anchor())),
                )
            )
        ),
    )
    item(
        "treasury withdrawal account indefinite bytes",
        tx(
            body(
                (
                    uint(20),
                    set258(
                        arr(
                            uint(100),
                            bs(REWARD),
                            arr(uint(2), mp((chunks(REWARD), uint(1))), NULL),
                            anchor(),
                        )
                    ),
                )
            )
        ),
    )

    # cborg refuses a string, list or map length above ``maxBound :: Int`` as a token
    # of the wrong kind; 2^63 - 1 itself is a length (and the input ends).
    for name, big in (
        ("2^63 - 1", b"\x1b" + ((1 << 63) - 1).to_bytes(8, "big")),
        ("2^63", b"\x1b" + (1 << 63).to_bytes(8, "big")),
        ("2^64 - 1", b"\x1b" + b"\xff" * 8),
    ):
        payload(
            f"list length {name}",
            bytes([0x80 | big[0]]) + big[1:] + bs(PKH) + mp() + uint(0),
        )
        attrs(
            f"map length {name}", bytes([0xA0 | big[0]]) + big[1:] + uint(1) + bs(b"")
        )
        payload(
            f"root length {name}",
            byron_payload(root=bytes([0x40 | big[0]]) + big[1:] + PKH),
        )
        attrs(
            f"value length {name}",
            mp((uint(5), bytes([0x40 | big[0]]) + big[1:] + b"\x00")),
        )
        attrs(
            f"derivation path length {name}",
            mp((uint(1), bs(bytes([0x40 | big[0]]) + big[1:]))),
        )
        out_addr(
            f"byron bytes length {name}",
            b"\x82\xd8\x18" + bytes([0x40 | big[0]]) + big[1:] + good + uint(0),
        )
    return V


# --- stage 6: records decoded definite or indefinite (M7.1.4c) -----------------------
#
# Haskell reads every record with one of three decoders (cardano-ledger-binary
# ``Decoding/Decoder.hs:644-699`` and ``Decoding/Coders.hs:479-482``), and which one
# decides whether an indefinite-length array is accepted:
#
# * ``decodeRecordSum`` (``Summands`` in Coders): credentials, DRep, Voter, every
#   certificate, governance actions, pool relays, native scripts, datum options and
#   scripts. Definite or indefinite; the size is checked after the fields.
# * ``decodeRecordNamed`` with a field decoder: TxIn, WitVKey, BootstrapWitness,
#   PoolMetadata, ProtVer (``CBORGroup``), the voting thresholds, the list-form
#   redeemer and the redeemer key. Definite or indefinite, as above.
# * ``decode (RecD ..)``, below protocol version 12: Anchor, GovActionId,
#   VotingProcedure, ProposalProcedure, Constitution, ExUnits, Prices, the Mary
#   Value and the Shelley-MA auxiliary data. The size is checked before the fields
#   and an indefinite array is always refused.
#
# Each site below is one record in a transaction, encoded definite, indefinite, and
# malformed: an extra element (definite and indefinite), a missing element, a bad
# tag. The rows also cover the same value in both encodings inside a set or a map
# key, a whole transaction of indefinite records, Shelley's MultiSig, and Byron
# addresses in more positions and eras than stage 5.


def indef(*xs: bytes) -> bytes:
    return b"\x9f" + b"".join(xs) + b"\xff"


S6_POOL = [
    bs(PKH),
    bs(H32),
    uint(0),
    uint(340_000_000),
    ratio(uint(1), uint(2)),
    bs(REWARD),
    set258(bs(PKH)),
    arr(),
    NULL,
]
S6_RATIO = ratio(uint(1), uint(2))
S6_GAID = [bs(TXID), uint(0)]


def stage6_vectors() -> dict:
    import zlib

    V = {}

    def forms(xs, bad_tag=None):
        xs = list(xs)
        out = {
            "def": arr(*xs),
            "indef": indef(*xs),
            "indef extra": indef(*xs, uint(0)),
            "def extra": arr(*xs, uint(0)),
        }
        if len(xs) > 1:
            out["indef short"] = indef(*xs[:-1])
        if bad_tag is not None:
            out["indef bad tag"] = indef(uint(bad_tag), *xs[1:])
        return out

    def site(prefix, xs, build, era=CONWAY, bad_tag=None, only=None):
        for form, rec in forms(xs, bad_tag).items():
            if only is None or form in only:
                V[f"s6 {prefix} {form}"] = (build(rec), era)

    def with_certs(*cs, era=CONWAY):
        if era == CONWAY:
            return tx(body(certs(*cs)))
        return tx(body((uint(4), arr(*cs)), inputs=arr(txin())), untagged_wits())

    def pool(babbage=False, **kw):
        p = list(S6_POOL)
        if babbage:
            p[6] = arr(bs(PKH))  # no set tag before version 9
        for k, v in kw.items():
            p[{"relays": 7, "meta": 8}[k]] = v
        return arr(uint(3), *p)

    drep_key = [uint(0), bs(PKH)]

    # Credentials (``Summands "Credential"``).
    site("cred key", drep_key, lambda r: with_certs(arr(uint(0), r)), bad_tag=2)
    site("cred script", [uint(1), bs(PKH)], lambda r: with_certs(arr(uint(0), r)))
    site(
        "cred at babbage",
        drep_key,
        lambda r: with_certs(arr(uint(0), r), era=BABBAGE),
        era=BABBAGE,
        only=("def", "indef", "indef extra"),
    )
    site("cold cred", drep_key, lambda r: with_certs(arr(uint(14), r, CRED)))
    site("hot cred", [uint(1), bs(PKH)], lambda r: with_certs(arr(uint(14), CRED, r)))
    site(
        "drep cred",
        drep_key,
        lambda r: with_certs(arr(uint(16), r, uint(0), NULL)),
        bad_tag=2,
    )

    # DRep (``Summands "DRep"``).
    site("drep key", drep_key, lambda r: with_certs(arr(uint(9), CRED, r)), bad_tag=4)
    site("drep script", [uint(1), bs(PKH)], lambda r: with_certs(arr(uint(9), CRED, r)))
    site("drep abstain", [uint(2)], lambda r: with_certs(arr(uint(9), CRED, r)))
    site("drep no confidence", [uint(3)], lambda r: with_certs(arr(uint(9), CRED, r)))
    V["s6 drep abstain with a hash indef"] = (
        with_certs(arr(uint(9), CRED, indef(uint(2), bs(PKH)))),
        CONWAY,
    )
    V["s6 drep empty indef"] = (with_certs(arr(uint(9), CRED, indef())), CONWAY)

    # Certificates (``decodeRecordSum "ConwayTxCert"`` / ``"ShelleyTxCert"``).
    cert_fields = {
        0: [CRED],
        1: [CRED],
        2: [CRED, bs(PKH)],
        3: S6_POOL,
        4: [bs(PKH), uint(300)],
        7: [CRED, uint(0)],
        8: [CRED, uint(0)],
        9: [CRED, arr(*drep_key)],
        10: [CRED, bs(PKH), arr(*drep_key)],
        11: [CRED, bs(PKH), uint(0)],
        12: [CRED, arr(*drep_key), uint(0)],
        13: [CRED, bs(PKH), arr(*drep_key), uint(0)],
        14: [CRED, CRED],
        15: [CRED, NULL],
        16: [CRED, uint(0), NULL],
        17: [CRED, uint(0)],
        18: [CRED, NULL],
    }
    for code, fields in cert_fields.items():
        site(f"cert {code}", [uint(code)] + fields, with_certs)
    for code in (0, 1, 2, 3, 4):
        fields = list(cert_fields[code])
        if code == 3:
            fields[6] = arr(bs(PKH))
        site(
            f"cert {code} at babbage",
            [uint(code)] + fields,
            lambda r: with_certs(r, era=BABBAGE),
            era=BABBAGE,
            only=("def", "indef", "indef extra", "indef short"),
        )
    for code in (7, 9, 14, 16):
        # Conway's certificates are unknown keys before version 9.
        site(
            f"conway cert {code} at babbage",
            [uint(code)] + cert_fields[code],
            lambda r: with_certs(r, era=BABBAGE),
            era=BABBAGE,
            only=("def", "indef"),
        )
    V["s6 cert tag 19 indef"] = (with_certs(indef(uint(19), CRED)), CONWAY)
    V["s6 cert empty indef"] = (with_certs(indef()), CONWAY)
    # Genesis delegation and MIR certificates, accepted by Haskell before version 9.
    for name, xs in (
        ("genesis delegation", [uint(5), bs(PKH), bs(PKH), bs(H32)]),
        ("mir to the other pot", [uint(6), arr(uint(0), uint(1))]),
        ("mir to accounts", [uint(6), arr(uint(0), mp((CRED, uint(1))))]),
    ):
        site(
            f"{name} at babbage",
            xs,
            lambda r: with_certs(r, era=BABBAGE),
            era=BABBAGE,
            only=("def", "indef"),
        )

    # Pool registration parts.
    site(
        "relay single host addr",
        [uint(0), NULL, bs(bytes([1, 2, 3, 4])), NULL],
        lambda r: with_certs(pool(relays=arr(r))),
        bad_tag=3,
    )
    site(
        "relay single host name",
        [uint(1), NULL, text("a.example")],
        lambda r: with_certs(pool(relays=arr(r))),
    )
    site(
        "relay multi host name",
        [uint(2), text("a.example")],
        lambda r: with_certs(pool(relays=arr(r))),
    )
    site(
        "relay at babbage",
        [uint(0), NULL, bs(bytes([1, 2, 3, 4])), NULL],
        lambda r: with_certs(pool(babbage=True, relays=arr(r)), era=BABBAGE),
        era=BABBAGE,
        only=("def", "indef"),
    )
    site(
        "pool metadata",
        [text("https://a"), bs(H32)],
        lambda r: with_certs(pool(meta=r)),
    )
    V["s6 pool margin rational indef"] = (
        with_certs(
            arr(uint(3), *S6_POOL[:4], tag(30, indef(uint(1), uint(2))), *S6_POOL[5:])
        ),
        CONWAY,
    )

    # Anchors (``RecD Anchor``).
    site(
        "anchor in resign",
        [text("a"), bs(H32)],
        lambda r: with_certs(arr(uint(15), CRED, r)),
    )
    site(
        "anchor in drep registration",
        [text("a"), bs(H32)],
        lambda r: with_certs(arr(uint(16), CRED, uint(0), r)),
    )

    # Votes.
    def vote_tx(
        voter=arr(uint(4), bs(PKH)), gaid=arr(*S6_GAID), proc=arr(uint(1), NULL)
    ):
        return tx(body((uint(19), mp((voter, mp((gaid, proc)))))))

    site("voter pool", [uint(4), bs(PKH)], lambda r: vote_tx(voter=r), bad_tag=6)
    site("voter committee key", [uint(0), bs(PKH)], lambda r: vote_tx(voter=r))
    site("voter drep script", [uint(3), bs(PKH)], lambda r: vote_tx(voter=r))
    V["s6 voter pool script indef"] = (vote_tx(voter=indef(uint(5), bs(PKH))), CONWAY)
    site("gov action id as vote key", S6_GAID, lambda r: vote_tx(gaid=r))
    site("voting procedure", [uint(1), NULL], lambda r: vote_tx(proc=r))
    site(
        "anchor in voting procedure",
        [text("a"), bs(H32)],
        lambda r: vote_tx(proc=arr(uint(1), r)),
    )

    # Proposals.
    def prop_tx(action=arr(uint(6)), anc=None, proc=None):
        p = proc or arr(uint(100), bs(REWARD), action, anc or anchor())
        return tx(body((uint(20), set258(p))))

    site(
        "proposal procedure",
        [uint(100), bs(REWARD), arr(uint(6)), anchor()],
        lambda r: prop_tx(proc=r),
    )
    site("anchor in proposal", [text("a"), bs(H32)], lambda r: prop_tx(anc=r))
    actions = {
        0: [NULL, mp((uint(0), uint(1))), NULL],
        1: [NULL, arr(uint(10), uint(1))],
        2: [mp((bs(REWARD), uint(1))), NULL],
        3: [NULL],
        4: [NULL, set258(), mp(), ratio(uint(2), uint(3))],
        5: [NULL, arr(anchor(), NULL)],
        6: [],
    }
    for code, fields in actions.items():
        site(f"gov action {code}", [uint(code)] + fields, lambda r: prop_tx(action=r))
    V["s6 gov action tag 7 indef"] = (prop_tx(action=indef(uint(7))), CONWAY)
    site("previous gov action id", S6_GAID, lambda r: prop_tx(action=arr(uint(3), r)))
    site(
        "constitution",
        [anchor(), NULL],
        lambda r: prop_tx(action=arr(uint(5), NULL, r)),
    )
    site(
        "anchor in constitution",
        [text("a"), bs(H32)],
        lambda r: prop_tx(action=arr(uint(5), NULL, arr(r, NULL))),
    )
    site(
        "protocol version in hard fork",
        [uint(10), uint(1)],
        lambda r: prop_tx(action=arr(uint(1), NULL, r)),
    )

    def update(key, value):
        return prop_tx(action=arr(uint(0), NULL, mp((uint(key), value)), NULL))

    site("prices", [S6_RATIO, S6_RATIO], lambda r: update(19, r))
    site("max tx ex units", [uint(1), uint(1)], lambda r: update(20, r))
    site("pool voting thresholds", [S6_RATIO] * 5, lambda r: update(25, r))
    site("drep voting thresholds", [S6_RATIO] * 10, lambda r: update(26, r))
    site(
        "cred in committee removal",
        drep_key,
        lambda r: prop_tx(action=arr(uint(4), NULL, set258(r), mp(), S6_RATIO)),
    )
    site(
        "cred in committee addition",
        drep_key,
        lambda r: prop_tx(
            action=arr(uint(4), NULL, set258(), mp((r, uint(500))), S6_RATIO)
        ),
    )
    V["s6 committee quorum rational indef"] = (
        prop_tx(
            action=arr(uint(4), NULL, set258(), mp(), tag(30, indef(uint(2), uint(3))))
        ),
        CONWAY,
    )

    # Witnesses.
    def script_wits(*scripts):
        return wits(None, (uint(1), set258(*scripts)))

    site("vkey witness", [bs(VKEY), bs(SIG)], lambda r: tx(w=wits(set258(r))))
    site(
        "bootstrap witness",
        [bs(VKEY), bs(SIG), bs(bytes(32)), bs(b"\xa0")],
        lambda r: tx(w=bootstrap_wits(r)),
    )
    site("native sig", [uint(0), bs(PKH)], lambda r: tx(w=script_wits(r)), bad_tag=6)
    site(
        "native all of",
        [uint(1), arr(arr(uint(0), bs(PKH)))],
        lambda r: tx(w=script_wits(r)),
    )
    site(
        "native nested sig",
        [uint(0), bs(PKH)],
        lambda r: tx(w=script_wits(arr(uint(1), arr(r)))),
    )
    site(
        "native m of n",
        [uint(3), uint(1), arr(arr(uint(0), bs(PKH)))],
        lambda r: tx(w=script_wits(r)),
    )
    site("native after", [uint(4), uint(10)], lambda r: tx(w=script_wits(r)))
    site(
        "redeemer list entry",
        [uint(0), uint(0), uint(0), arr(uint(1), uint(1))],
        lambda r: tx(w=wits(None, (uint(5), arr(r)))),
    )
    site(
        "redeemer key",
        [uint(0), uint(0)],
        lambda r: tx(
            w=wits(None, (uint(5), mp((r, arr(uint(0), arr(uint(1), uint(1)))))))
        ),
    )
    site(
        "redeemer value",
        [uint(0), arr(uint(1), uint(1))],
        lambda r: tx(w=wits(None, (uint(5), mp((arr(uint(0), uint(0)), r))))),
    )
    site(
        "ex units in redeemer",
        [uint(1), uint(1)],
        lambda r: tx(
            w=wits(None, (uint(5), mp((arr(uint(0), uint(0)), arr(uint(0), r)))))
        ),
    )

    def early_tx(era, scripts):
        return (
            arr(
                shelley_body(),
                mp((uint(0), arr(arr(bs(VKEY), bs(SIG)))), (uint(1), arr(*scripts))),
                NULL,
            ),
            era,
        )

    for form, rec in forms([uint(0), bs(PKH)]).items():
        V[f"s6 multisig at shelley {form}"] = early_tx(SHELLEY, [rec])
        V[f"s6 timelock at mary {form}"] = early_tx(MARY, [rec])
    V["s6 multisig time lock at shelley"] = early_tx(SHELLEY, [arr(uint(4), uint(1))])
    V["s6 multisig time lock at shelley indef"] = early_tx(
        SHELLEY, [indef(uint(5), uint(1))]
    )

    # Inputs and outputs.
    site("txin", [bs(TXID), uint(0)], lambda r: tx(body(inputs=set258(r))))
    site(
        "collateral txin",
        [bs(TXID), uint(1)],
        lambda r: tx(body((uint(13), set258(r)))),
    )
    site(
        "legacy output", [bs(ADDR), uint(2_000_000)], lambda r: tx(body(outputs=arr(r)))
    )

    def map_out(*kv):
        return tx(
            body(outputs=arr(mp((uint(0), bs(ADDR)), (uint(1), uint(2_000_000)), *kv)))
        )

    site("datum hash", [uint(0), bs(H32)], lambda r: map_out((uint(2), r)), bad_tag=2)
    site(
        "inline datum", [uint(1), tag(24, bs(uint(5)))], lambda r: map_out((uint(2), r))
    )
    site(
        "script ref native",
        [uint(0), arr(uint(0), bs(PKH))],
        lambda r: map_out((uint(3), tag(24, bs(r)))),
    )
    site(
        "script ref plutus v2",
        [uint(2), bs(b"\x01\x02\x03\x04")],
        lambda r: map_out((uint(3), tag(24, bs(r)))),
    )
    assets = mp((bs(POLICY), mp((bs(b"a"), uint(1)))))
    site(
        "value in map output",
        [uint(2_000_000), assets],
        lambda r: tx(body(outputs=arr(mp((uint(0), bs(ADDR)), (uint(1), r))))),
    )
    site(
        "value in legacy output",
        [uint(2_000_000), assets],
        lambda r: tx(body(outputs=arr(arr(bs(ADDR), r)))),
    )
    site(
        "value at mary",
        [uint(2_000_000), assets],
        lambda r: arr(
            mp(
                (uint(0), arr(txin())),
                (uint(1), arr(arr(bs(ADDR), r))),
                (uint(2), uint(200_000)),
                (uint(3), uint(1_000)),
            ),
            untagged_wits(),
            NULL,
        ),
        era=MARY,
    )

    # Auxiliary data in the Shelley-MA form (``RecD AllegraTxAuxDataRaw``).
    site("shelley-ma aux data", [mp((uint(1), uint(1))), arr()], lambda r: tx(aux=r))
    site(
        "shelley-ma aux data at mary",
        [mp((uint(1), uint(1))), arr()],
        lambda r: arr(shelley_body(), untagged_wits(), r),
        era=MARY,
    )

    # The same value in both encodings, inside a set or as a map key: Haskell
    # compares the decoded values (a native script by its bytes, ``Timelock`` is
    # ``MemoBytes``).
    cert0 = [uint(0), CRED]
    wit = [bs(VKEY), bs(SIG)]
    sig = [uint(0), bs(PKH)]
    voter = [uint(4), bs(PKH)]
    V["s6 same cert definite and indefinite"] = (
        with_certs(arr(*cert0), indef(*cert0)),
        CONWAY,
    )
    V["s6 same cert definite and indefinite at babbage"] = (
        with_certs(arr(*cert0), indef(*cert0), era=BABBAGE),
        BABBAGE,
    )
    V["s6 same vkey witness definite and indefinite"] = (
        tx(w=wits(set258(arr(*wit), indef(*wit)))),
        CONWAY,
    )
    V["s6 same native script definite and indefinite"] = (
        tx(w=script_wits(arr(*sig), indef(*sig))),
        CONWAY,
    )
    datum = [uint(1)]
    V["s6 same datum definite and indefinite"] = (
        tx(w=datum_wits(tag(121, arr(*datum)), tag(121, indef(*datum)))),
        CONWAY,
    )
    V["s6 same voter definite and indefinite"] = (
        tx(
            body(
                (
                    uint(19),
                    mp(
                        (arr(*voter), mp((arr(*S6_GAID), arr(uint(1), NULL)))),
                        (indef(*voter), mp((arr(*S6_GAID), arr(uint(0), NULL)))),
                    ),
                )
            )
        ),
        CONWAY,
    )
    V["s6 same committee member definite and indefinite"] = (
        prop_tx(
            action=arr(
                uint(4),
                NULL,
                set258(),
                mp((arr(*drep_key), uint(500)), (indef(*drep_key), uint(501))),
                S6_RATIO,
            )
        ),
        CONWAY,
    )
    V["s6 same redeemer key definite and indefinite"] = (
        tx(
            w=wits(
                None,
                (
                    uint(5),
                    mp(
                        (arr(uint(0), uint(0)), arr(uint(0), arr(uint(1), uint(1)))),
                        (indef(uint(0), uint(0)), arr(uint(1), arr(uint(1), uint(1)))),
                    ),
                ),
            )
        ),
        CONWAY,
    )

    # One whole transaction whose certificates, votes, proposals, inputs and
    # witnesses are indefinite-length records.
    cred_a = indef(uint(0), bs(PKH))
    certificates = set258(
        indef(uint(7), cred_a, uint(2_000_000)),
        indef(uint(9), cred_a, indef(uint(0), bs(PKH))),
        indef(
            uint(10), indef(uint(1), bs(bytes([0xEE]) * 28)), bs(PKH), indef(uint(2))
        ),
        indef(
            uint(14),
            indef(uint(0), bs(bytes([0x11]) * 28)),
            indef(uint(1), bs(bytes([0x22]) * 28)),
        ),
        indef(
            uint(16), indef(uint(0), bs(bytes([0x33]) * 28)), uint(500_000_000), NULL
        ),
        indef(
            uint(3),
            *S6_POOL[:7],
            arr(
                indef(uint(0), NULL, bs(bytes([1, 2, 3, 4])), NULL),
                indef(uint(2), text("a.example")),
            ),
            arr(text("https://a"), bs(H32)),
        ),
    )
    votes_ = mp(
        (
            indef(uint(2), bs(bytes([0x33]) * 28)),
            mp((arr(*S6_GAID), arr(uint(1), NULL))),
        ),
        (indef(uint(4), bs(PKH)), mp((arr(bs(TXID), uint(1)), arr(uint(0), anchor())))),
    )
    proposals = set258(
        arr(
            uint(100),
            bs(REWARD),
            indef(uint(1), NULL, indef(uint(10), uint(1))),
            anchor(),
        ),
        arr(
            uint(100),
            bs(REWARD),
            indef(
                uint(4),
                NULL,
                set258(indef(uint(0), bs(bytes([0x44]) * 28))),
                mp((indef(uint(1), bs(bytes([0x55]) * 28)), uint(500))),
                S6_RATIO,
            ),
            anchor(),
        ),
        arr(
            uint(100),
            bs(REWARD),
            indef(uint(0), NULL, mp((uint(25), indef(*([S6_RATIO] * 5)))), NULL),
            anchor(),
        ),
    )
    V["s6 whole tx of indefinite records"] = (
        tx(
            body(
                (uint(4), certificates),
                (uint(19), votes_),
                (uint(20), proposals),
                inputs=set258(indef(bs(TXID), uint(0))),
            ),
            wits(
                set258(indef(bs(VKEY), bs(SIG))),
                (
                    uint(1),
                    set258(
                        indef(
                            uint(1),
                            arr(indef(uint(0), bs(PKH)), indef(uint(4), uint(5))),
                        )
                    ),
                ),
            ),
        ),
        CONWAY,
    )

    # Byron addresses: attributes checked as Haskell checks them (stage 5), here
    # in a collateral return, a Babbage output and the Shelley and Mary outputs.
    def byron(attrs: bytes = mp(), crc_delta: int = 0) -> bytes:
        payload = arr(bs(PKH), attrs, uint(0))
        crc = (zlib.crc32(payload) + crc_delta) & 0xFFFFFFFF
        return b"\x82\xd8\x18" + bs(payload) + uint(crc)

    byron_attrs = {
        "valid": mp(),
        "valid network magic": mp((uint(2), bs(uint(1)))),
        "valid unknown key": mp((uint(7), bs(b"\x00"))),
        "network magic non-canonical": mp((uint(2), bs(b"\x18\x01"))),
        "derivation path not bytes": mp((uint(1), bs(uint(1)))),
        "keys descending": mp((uint(2), bs(uint(1))), (uint(1), bs(bs(b"")))),
        "value not bytes": mp((uint(5), uint(1))),
    }
    early_body = lambda addr: mp(  # noqa: E731
        (uint(0), arr(txin())),
        (uint(1), arr(arr(bs(addr), uint(2_000_000)))),
        (uint(2), uint(200_000)),
        (uint(3), uint(1_000)),
    )
    for name, attrs in byron_attrs.items():
        addr = byron(attrs)
        V[f"s6 byron {name} in collateral return"] = (
            tx(body((uint(16), out(addr=bs(addr))))),
            CONWAY,
        )
        V[f"s6 byron {name} at babbage"] = (
            tx(
                body(
                    outputs=arr(mp((uint(0), bs(addr)), (uint(1), uint(2_000_000)))),
                    inputs=arr(txin()),
                ),
                untagged_wits(),
            ),
            BABBAGE,
        )
        V[f"s6 byron {name} at shelley"] = (
            arr(early_body(addr), untagged_wits(), NULL),
            SHELLEY,
        )
        V[f"s6 byron {name} at mary"] = (
            arr(early_body(addr), untagged_wits(), NULL),
            MARY,
        )
    V["s6 byron bad crc in collateral return"] = (
        tx(body((uint(16), out(addr=bs(byron(crc_delta=1)))))),
        CONWAY,
    )
    V.update(_byron_fuzz_vectors(300))
    V.update(_stage6_review_vectors())
    return V


ALONZO = ("alonzo", 6)


def _stage6_review_vectors() -> dict:
    """Rows from the adversarial review of stage 6: legacy outputs at every era
    (``ShelleyTxOut`` is a record of exactly two below version 5; the Alonzo and
    Babbage decoders take two or three, and the datum hash is never null), a null
    ``ExUnits``, the Shelley ``Update`` record (``RecD``), and maps with a repeated
    key whose dropped entry does not decode (Haskell decodes every pair before
    ``Map.fromList``)."""
    V = {}
    bad_int64 = b"\x1b\x80\x00\x00\x00\x00\x00\x00\x00"  # 2^63
    legacy = {
        "def 1": arr(bs(ADDR)),
        "def 3 hash": arr(bs(ADDR), uint(2_000_000), bs(H32)),
        "def 3 null": arr(bs(ADDR), uint(2_000_000), NULL),
        "def 4": arr(bs(ADDR), uint(2_000_000), bs(H32), bs(H32)),
        "indef 2": indef(bs(ADDR), uint(2_000_000)),
        "indef 3 hash": indef(bs(ADDR), uint(2_000_000), bs(H32)),
        "indef 3 null": indef(bs(ADDR), uint(2_000_000), NULL),
        "indef 4": indef(bs(ADDR), uint(2_000_000), bs(H32), bs(H32)),
    }
    for form, o in legacy.items():
        V[f"s6 review legacy output {form}"] = (tx(body(outputs=arr(o))), CONWAY)
        for era in (ALONZO, BABBAGE):
            V[f"s6 review legacy output {form} at {era[0]}"] = (
                tx(body(outputs=arr(o), inputs=arr(txin())), untagged_wits()),
                era,
            )
        for era in (SHELLEY, MARY):
            V[f"s6 review legacy output {form} at {era[0]}"] = (
                arr(
                    mp(
                        (uint(0), arr(txin())),
                        (uint(1), arr(o)),
                        (uint(2), uint(200_000)),
                        (uint(3), uint(1_000)),
                    ),
                    untagged_wits(),
                    NULL,
                ),
                era,
            )

    # The map form of an output exists from Babbage.
    map_output = mp((uint(0), bs(ADDR)), (uint(1), uint(2_000_000)))
    for era in (SHELLEY, MARY, ALONZO):
        if era[1] < 5:
            raw = arr(
                mp(
                    (uint(0), arr(txin())),
                    (uint(1), arr(map_output)),
                    (uint(2), uint(200_000)),
                    (uint(3), uint(1_000)),
                ),
                untagged_wits(),
                NULL,
            )
        else:
            raw = tx(body(outputs=arr(map_output), inputs=arr(txin())), untagged_wits())
        V[f"s6 review map output at {era[0]}"] = (raw, era)

    # ``ExUnits`` is a record, never null; the map form's value is a pair.
    V["s6 review redeemer list ex units null"] = (
        tx(w=wits(None, (uint(5), arr(arr(uint(0), uint(0), uint(0), NULL))))),
        CONWAY,
    )
    V["s6 review redeemer map ex units null"] = (
        tx(w=wits(None, (uint(5), mp((arr(uint(0), uint(0)), arr(uint(0), NULL)))))),
        CONWAY,
    )

    # A repeated key: the dropped entry decodes too.
    rkey = arr(uint(0), uint(0))
    good = arr(uint(0), arr(uint(1), uint(1)))
    for name, first in (
        ("short value", arr(uint(0))),
        ("indefinite value", indef(uint(0), arr(uint(1), uint(1)))),
        ("ex units null", arr(uint(0), NULL)),
        ("good value", good),
    ):
        V[f"s6 review redeemer map repeated key, first {name}"] = (
            tx(w=wits(None, (uint(5), mp((rkey, first), (rkey, good))))),
            CONWAY,
        )
    pol = bs(POLICY)
    mint_bad = mp((pol, mp((bs(b"a"), bad_int64))), (pol, mp((bs(b"a"), uint(1)))))
    asset_bad = mp((pol, mp((bs(b"a"), bad_int64), (bs(b"a"), uint(1)))))
    out_bad = mp((pol, mp((bs(b"a"), nint(-1)))), (pol, mp((bs(b"a"), uint(1)))))
    for era in (MARY, BABBAGE):
        early = era == MARY

        def with_body(*extra, outputs=None, _early=early):
            if _early:
                return arr(
                    mp(
                        (uint(0), arr(txin())),
                        (uint(1), outputs or arr(out())),
                        (uint(2), uint(200_000)),
                        (uint(3), uint(1_000)),
                        *extra,
                    ),
                    untagged_wits(),
                    NULL,
                )
            return tx(
                body(*extra, inputs=arr(txin()), outputs=outputs), untagged_wits()
            )

        V[f"s6 review mint repeated policy, first quantity 2^63 at {era[0]}"] = (
            with_body((uint(9), mint_bad)),
            era,
        )
        V[f"s6 review mint repeated asset, first quantity 2^63 at {era[0]}"] = (
            with_body((uint(9), asset_bad)),
            era,
        )
        V[f"s6 review output repeated policy, first quantity -1 at {era[0]}"] = (
            with_body(outputs=arr(arr(bs(ADDR), arr(uint(2_000_000), out_bad)))),
            era,
        )

    # The Shelley to Babbage ``Update`` (``decode (RecD Update <! From <! From)``).
    proposed = mp((bs(bytes(28)), mp((uint(0), uint(44)))))
    for form, update in (
        ("def", arr(proposed, uint(0))),
        ("indef", indef(proposed, uint(0))),
        ("short", arr(proposed)),
        ("extra", arr(proposed, uint(0), uint(0))),
        ("epoch null", arr(proposed, NULL)),
        ("not an array", proposed),
    ):
        V[f"s6 review babbage update {form}"] = (
            tx(body((uint(6), update), inputs=arr(txin())), untagged_wits()),
            BABBAGE,
        )
    return V


def _byron_fuzz_vectors(count: int) -> dict:
    """Byron addresses with random (seeded) attributes, roots and types, nearly all
    with a valid CRC, so that the attribute checks decide (``Byron.decodeAddress``,
    cardano-ledger-core ``Address.hs``; stage 5 has the hand-picked cases)."""
    import random
    import zlib

    rnd = random.Random(674)

    def non_minimal(v: int) -> bytes:
        for ai, n in ((24, 1), (25, 2), (26, 4), (27, 8)):
            if v < (1 << (8 * n)) and h(0, v)[0] & 0x1F != ai:
                return bytes([ai]) + v.to_bytes(n, "big")
        return h(0, v)

    def value(key: int) -> bytes:
        plain = rnd.random() < 0.85
        if key == 1:
            inner = rnd.choice(
                [
                    bs(bytes(rnd.randrange(0, 40))),
                    b"\x58\x05" + bytes(5),
                    bs(bytes(3)) + b"\x00",
                    uint(7),
                    text("x"),
                    b"\x5f\x41\x00\xff",
                    b"",
                    b"\x9f\xff",
                ]
            )
        elif key == 2:
            inner = rnd.choice(
                [
                    uint(rnd.choice([0, 1, 23, 24, 764824073, 2**32 - 1])),
                    non_minimal(rnd.choice([0, 1, 5, 300])),
                    uint(2**32),
                    nint(-1),
                    text("m"),
                    uint(5) + b"\x00",
                    b"",
                    bs(b"\x01"),
                ]
            )
        else:
            inner = rnd.choice([uint(1), bs(b"abc"), b"\xff", b"", arr(), text("t")])
        if plain:
            return bs(inner)
        return rnd.choice(
            [uint(1), text("v"), b"\x5f" + bs(inner) + b"\xff", arr(bs(inner))]
        )

    def attributes() -> bytes:
        r = rnd.random()
        keys = sorted(rnd.sample([0, 1, 2, 3, 5, 255], rnd.randrange(0, 4)))
        if rnd.random() < 0.1:
            keys = list(reversed(keys))
        if rnd.random() < 0.05 and keys:
            keys = keys + [keys[-1]]
        entries = b"".join(
            (uint(k) if rnd.random() > 0.03 else h(0, 256)) + value(k) for k in keys
        )
        if r < 0.08:
            return b"\xbf" + entries + b"\xff"
        if r < 0.14:
            return bytes([0xB8, len(keys)]) + entries
        return h(5, len(keys)) + entries

    def payload() -> bytes:
        root = bs(bytes([0xAB]) * rnd.choice([28] * 8 + [27, 29]))
        kind = rnd.choice(
            [uint(0)] * 6 + [uint(2), uint(1), uint(3), b"\x18\x00", b"\x18\x02"]
        )
        if rnd.random() < 0.04:
            return b"\x9f" + root + attributes() + kind + b"\xff"
        return h(4, 3) + root + attributes() + kind

    V = {}
    for i in range(count):
        p = payload()
        crc = zlib.crc32(p)
        if rnd.random() < 0.03:
            crc = (crc + 1) & 0xFFFFFFFF
        addr = b"\x82\xd8\x18" + bs(p) + uint(crc)
        V[f"s6 byron fuzz {i}"] = (tx(body(outputs=arr(out(addr=bs(addr))))), CONWAY)
    return V


# --- stage 7: pre-Conway certificates and the update proposal (M7.1.4e) ------------
#
# Genesis delegation (tag 5) and MIR (tag 6) certificates, and the protocol parameter
# update inside the ``Update`` field (body key 6), at every pre-Conway era and the
# protocol versions it decodes at, plus Conway's refusal of tags 5 and 6. Haskell:
# ``DecCBOR (ShelleyTxCert era)``, ``GenesisDelegCert``, ``MIRCert``, ``MIRPot`` and
# ``MIRTarget`` (cardano-ledger-shelley ``TxCert.hs``), ``Update`` and
# ``ProposedPPUpdates`` (``Shelley/PParams.hs``), ``DecCBOR (PParamsUpdate era)``
# (cardano-ledger-core ``Core/PParams.hs``, ``decode (SparseKeyed ..)``) over each
# era's ``eraPParams`` (Shelley, Alonzo and Babbage ``PParams.hs``). The ``s7 golden``
# rows are the first transaction of each of ouroboros-consensus's golden blocks
# (``consensus_golden_txs.json``), which carry a genesis delegation, three MIR
# certificates and an update proposal.

PRE_CONWAY = (
    ("shelley", 2),
    ("allegra", 3),
    ("mary", 4),
    ("alonzo", 5),
    ("alonzo", 6),
    ("babbage", 7),
    ("babbage", 8),
)
GOLDEN_TXS = Path(__file__).with_name("consensus_golden_txs.json")
GENESIS = bytes([0x47]) * 28
GENESIS_2 = bytes([0x48]) * 28
VRF = bytes([0x56]) * 32
BIG_2_64 = bignum(1 << 64)


def pre_tx(era: tuple, *extra: tuple) -> bytes:
    """A transaction of ``era``: three elements before Alonzo, four from it."""
    b = shelley_body(*extra)
    if era[1] < 5:
        return arr(b, untagged_wits(), NULL)
    return arr(b, untagged_wits(), TRUE, NULL)


def pre_certs(era: tuple, *cs: bytes) -> bytes:
    return pre_tx(era, (uint(4), arr(*cs)))


def pp_proposal(ppu: bytes, epoch: bytes = uint(0), key: bytes = bs(GENESIS)) -> bytes:
    return arr(mp((key, ppu)), epoch)


def pre_update(era: tuple, update: bytes) -> bytes:
    return pre_tx(era, (uint(6), update))


def _short_era(era: tuple) -> str:
    return f"{era[0]} {era[1]}"


def cost_model(n: int, value: bytes = uint(0)) -> bytes:
    return arr(*([value] * n))


# Every field of each era's ``PParamsUpdate``, with a valid value.
_PPU_FIELDS = {
    0: uint(44),
    1: uint(155_381),
    2: uint(65_536),
    3: uint(16_384),
    4: uint(1_100),
    5: uint(2_000_000),
    6: uint(500_000_000),
    7: uint(18),
    8: uint(500),
    9: ratio(uint(3), uint(10)),
    10: ratio(uint(3), uint(1000)),
    11: ratio(uint(1), uint(5)),
    12: ratio(uint(1), uint(2)),
    13: arr(uint(1), bs(H32)),
    14: arr(uint(2), uint(0)),
    15: uint(1_000_000),
    16: uint(340_000_000),
    17: uint(34_482),
    18: mp((uint(0), cost_model(166))),
    19: arr(ratio(uint(577), uint(10_000)), ratio(uint(721), uint(10_000_000))),
    20: arr(uint(10_000_000_000), uint(14_000_000)),
    21: arr(uint(50_000_000_000), uint(40_000_000)),
    22: uint(5_000),
    23: uint(150),
    24: uint(3),
}
_ERA_PPU_KEYS = {
    "shelley": list(range(0, 17)),
    "allegra": list(range(0, 17)),
    "mary": list(range(0, 17)),
    "alonzo": [k for k in range(0, 25) if k != 15],
    "babbage": [k for k in range(0, 25) if k not in (12, 13, 15)],
}


def stage7_vectors() -> dict:
    V = {}

    # The golden transactions, at each version their era decodes at.
    golden = json.loads(GOLDEN_TXS.read_text())["transactions"]
    for era in PRE_CONWAY:
        raw = bytes.fromhex(golden[era[0].capitalize()])
        V[f"s7 golden {_short_era(era)}"] = (raw, era)

    # Genesis delegation: [5, genesis key hash, delegate key hash, VRF key hash].
    gd = [uint(5), bs(GENESIS), bs(PKH), bs(VRF)]
    gd_cases = {
        "def": arr(*gd),
        "indef": indef(*gd),
        "short": arr(*gd[:3]),
        "indef short": indef(*gd[:3]),
        "extra": arr(*gd, uint(0)),
        "indef extra": indef(*gd, uint(0)),
        "genesis hash 27 bytes": arr(uint(5), bs(GENESIS[:27]), bs(PKH), bs(VRF)),
        "delegate hash 29 bytes": arr(uint(5), bs(GENESIS), bs(PKH + b"\x00"), bs(VRF)),
        "vrf hash 28 bytes": arr(uint(5), bs(GENESIS), bs(PKH), bs(VRF[:28])),
        "vrf hash 33 bytes": arr(uint(5), bs(GENESIS), bs(PKH), bs(VRF + b"\x00")),
        "genesis hash as text": arr(uint(5), text("g"), bs(PKH), bs(VRF)),
        "vrf hash indefinite bytes": arr(
            uint(5), bs(GENESIS), bs(PKH), indef_bytes(VRF[:16], VRF[16:])
        ),
    }
    accounts = mp((CRED, uint(1)))
    mir_cases = {
        "reserves to accounts": arr(uint(0), accounts),
        "treasury to accounts": arr(uint(1), accounts),
        "reserves to treasury": arr(uint(0), uint(1)),
        "treasury to reserves": arr(uint(1), uint(1)),
        "pot 2": arr(uint(2), accounts),
        "pot 2^32": arr(uint(1 << 32), accounts),
        "pot as bool": arr(FALSE, accounts),
        "pot negative": arr(nint(-1), accounts),
        "record indef": indef(uint(0), accounts),
        "record short": arr(uint(0)),
        "record indef short": indef(uint(0)),
        "record extra": arr(uint(0), accounts, uint(0)),
        "record indef extra": indef(uint(0), accounts, uint(0)),
        "record empty": arr(),
        "record not an array": uint(0),
        "coin 0": arr(uint(0), uint(0)),
        "coin 2^64 - 1": arr(uint(0), uint((1 << 64) - 1)),
        "coin 2^64": arr(uint(0), BIG_2_64),
        "coin negative": arr(uint(0), nint(-1)),
        "coin as text": arr(uint(0), text("1")),
        "coin as array": arr(uint(0), arr(uint(1))),
        "accounts empty": arr(uint(0), mp()),
        "accounts indef": arr(uint(0), indef_map((CRED, uint(1)))),
        "delta negative": arr(uint(0), mp((CRED, nint(-5)))),
        "delta 2^64": arr(uint(0), mp((CRED, BIG_2_64))),
        "delta 2^70": arr(uint(0), mp((CRED, bignum(1 << 70)))),
        "delta -2^64 - 1": arr(uint(0), mp((CRED, tag(3, bs(b"\x01" + bytes(8)))))),
        "delta as text": arr(uint(0), mp((CRED, text("1")))),
        # ``decodeInteger`` takes a bignum only with the one-byte tag head (0xc2,
        # 0xc3) around a definite byte string; the length head may be any width.
        "delta bignum small": arr(uint(0), mp((CRED, tag(2, bs(b"\x05"))))),
        "delta bignum length head 0x58": arr(uint(0), mp((CRED, b"\xc2\x58\x01\x05"))),
        "delta bignum tag head 0xd8": arr(
            uint(0), mp((CRED, b"\xd8\x02" + bs(b"\x05")))
        ),
        "delta bignum tag head 0xd9": arr(
            uint(0), mp((CRED, b"\xd9\x00\x02" + bs(b"\x01" + bytes(8))))
        ),
        "delta negative bignum tag head 0xd8": arr(
            uint(0), mp((CRED, b"\xd8\x03" + bs(b"\x05")))
        ),
        "delta bignum indefinite bytes": arr(
            uint(0), mp((CRED, tag(2, indef_bytes(b"\x01", bytes(8)))))
        ),
        "delta negative bignum indefinite bytes": arr(
            uint(0), mp((CRED, tag(3, indef_bytes(b"\x05"))))
        ),
        "script credential": arr(uint(1), mp((arr(uint(1), bs(PKH)), uint(7)))),
        "two accounts": arr(
            uint(0),
            mp((arr(uint(1), bs(PKH)), uint(1)), (CRED, uint(2))),
        ),
        "two accounts unsorted": arr(
            uint(0),
            mp((CRED, uint(2)), (arr(uint(1), bs(PKH)), uint(1))),
        ),
        "account repeated": arr(uint(0), mp((CRED, uint(1)), (CRED, uint(2)))),
        "account repeated, first delta bad": arr(
            uint(0), mp((CRED, text("x")), (CRED, uint(2)))
        ),
        "credential tag 2": arr(uint(0), mp((arr(uint(2), bs(PKH)), uint(1)))),
        "credential hash 27 bytes": arr(
            uint(0), mp((arr(uint(0), bs(PKH[:27])), uint(1)))
        ),
        "credential as bytes": arr(uint(0), mp((bs(PKH), uint(1)))),
    }
    for era in (SHELLEY, ("alonzo", 6), BABBAGE):
        e = _short_era(era)
        for name, c in gd_cases.items():
            V[f"s7 genesis delegation {name} at {e}"] = (pre_certs(era, c), era)
        for name, inner in mir_cases.items():
            V[f"s7 mir {name} at {e}"] = (pre_certs(era, arr(uint(6), inner)), era)
        V[f"s7 mir cert extra at {e}"] = (
            pre_certs(era, arr(uint(6), mir_cases["reserves to treasury"], uint(0))),
            era,
        )
        V[f"s7 mir cert short at {e}"] = (pre_certs(era, arr(uint(6))), era)
        V[f"s7 mir cert indef at {e}"] = (
            pre_certs(era, indef(uint(6), mir_cases["reserves to treasury"])),
            era,
        )
        V[f"s7 mir cert indef extra at {e}"] = (
            pre_certs(era, indef(uint(6), mir_cases["reserves to treasury"], uint(0))),
            era,
        )
        V[f"s7 genesis delegation and mirs together at {e}"] = (
            pre_certs(
                era,
                arr(*gd),
                arr(uint(6), mir_cases["reserves to accounts"]),
                arr(uint(6), mir_cases["treasury to reserves"]),
            ),
            era,
        )
    for era in PRE_CONWAY:
        if era in (SHELLEY, ("alonzo", 6), BABBAGE):
            continue
        e = _short_era(era)
        V[f"s7 genesis delegation def at {e}"] = (pre_certs(era, arr(*gd)), era)
        V[f"s7 mir reserves to accounts at {e}"] = (
            pre_certs(era, arr(uint(6), mir_cases["reserves to accounts"])),
            era,
        )
        V[f"s7 mir treasury to reserves at {e}"] = (
            pre_certs(era, arr(uint(6), mir_cases["treasury to reserves"])),
            era,
        )
    # Conway refuses both tags with its own texts (``conwayTxCertDelegDecoder``'s
    # neighbours in ``DecCBOR (ConwayTxCert era)``, cardano-ledger-conway
    # ``TxCert.hs``), at 9 and at 10.
    for pv in (9, 10):
        era = ("conway", pv)
        V[f"s7 conway genesis delegation at {pv}"] = (
            tx(body(certs(arr(*gd)))),
            era,
        )
        V[f"s7 conway mir at {pv}"] = (
            tx(body(certs(arr(uint(6), mir_cases["reserves to treasury"])))),
            era,
        )
        V[f"s7 conway genesis delegation short at {pv}"] = (
            tx(body(certs(arr(*gd[:2])))),
            era,
        )

    # The update proposal. Every field of the era's ``PParamsUpdate`` at once, each
    # field alone, and the keys that belong to other eras.
    for era in PRE_CONWAY:
        e = _short_era(era)
        keys = _ERA_PPU_KEYS[era[0]]

        def field_value(k, era=era):
            if k == 14:
                return arr(uint(era[1]), uint(0))
            return _PPU_FIELDS[k]

        V[f"s7 update all fields at {e}"] = (
            pre_update(
                era, pp_proposal(mp(*((uint(k), field_value(k)) for k in keys)))
            ),
            era,
        )
        V[f"s7 update all fields indef at {e}"] = (
            pre_update(
                era, pp_proposal(indef_map(*((uint(k), field_value(k)) for k in keys)))
            ),
            era,
        )
        for k in range(0, 26):
            if k in keys:
                if era not in (SHELLEY, ("alonzo", 5), BABBAGE):
                    continue
                name = f"s7 update key {k} at {e}"
                V[name] = (
                    pre_update(era, pp_proposal(mp((uint(k), field_value(k))))),
                    era,
                )
            else:
                value = _PPU_FIELDS.get(k, uint(0))
                name = f"s7 update unknown key {k} at {e}"
                V[name] = (pre_update(era, pp_proposal(mp((uint(k), value)))), era)
        V[f"s7 update empty proposal at {e}"] = (
            pre_update(era, pp_proposal(mp())),
            era,
        )
        V[f"s7 update no proposals at {e}"] = (pre_update(era, arr(mp(), uint(5))), era)
        V[f"s7 update repeated key at {e}"] = (
            pre_update(era, pp_proposal(mp((uint(0), uint(1)), (uint(0), uint(2))))),
            era,
        )
        V[f"s7 update repeated key indef at {e}"] = (
            pre_update(
                era, pp_proposal(indef_map((uint(1), uint(1)), (uint(1), uint(2))))
            ),
            era,
        )

    # Field domains and record shapes, at the eras where the field exists.
    word64_max = uint((1 << 64) - 1)
    bad = {
        "min fee a 2^64": (0, BIG_2_64),
        "min fee a 2^64 - 1": (0, word64_max),
        "min fee a negative": (0, nint(-1)),
        "min fee b as text": (1, text("1")),
        "max block body size 2^32": (2, uint(1 << 32)),
        "max tx size 2^32 - 1": (3, uint((1 << 32) - 1)),
        "max header size 65536": (4, uint(65_536)),
        "key deposit 2^64": (5, BIG_2_64),
        "e max 2^32": (7, uint(1 << 32)),
        "n opt 65536": (8, uint(65_536)),
        "a0 3/2": (9, ratio(uint(3), uint(2))),
        "a0 negative": (9, ratio(nint(-1), uint(2))),
        "a0 zero denominator": (9, ratio(uint(1), uint(0))),
        "a0 as uint": (9, uint(1)),
        "a0 untagged": (9, arr(uint(1), uint(2))),
        "rho 3/2": (10, ratio(uint(3), uint(2))),
        "rho 1/1": (10, ratio(uint(1), uint(1))),
        "tau 0/1": (11, ratio(uint(0), uint(1))),
        "rho indef": (10, tag(30, indef(uint(1), uint(2)))),
        "rho three elements": (10, tag(30, arr(uint(1), uint(2), uint(3)))),
        "rho bignum small": (10, tag(30, arr(tag(2, bs(b"\x01")), uint(2)))),
        "rho bignum tag head 0xd8": (
            10,
            tag(30, arr(b"\xd8\x02" + bs(b"\x01"), uint(2))),
        ),
        "a0 bignum indefinite bytes": (
            9,
            tag(30, arr(uint(1), tag(2, indef_bytes(b"\x02")))),
        ),
        "min pool cost 2^64": (16, BIG_2_64),
        "protocol version minor 2^32": (14, arr(uint(2), uint(1 << 32))),
        "protocol version indef": (14, indef(uint(2), uint(0))),
        "protocol version short": (14, arr(uint(2))),
        "protocol version extra": (14, arr(uint(2), uint(0), uint(0))),
        "protocol version not an array": (14, uint(2)),
        "protocol version major 2^32": (14, arr(uint(1 << 32), uint(0))),
        "protocol version major 20": (14, arr(uint(20), uint(0))),
        "protocol version major 0": (14, arr(uint(0), uint(0))),
    }
    for era in (SHELLEY, ("mary", 4), ("alonzo", 6), BABBAGE):
        e = _short_era(era)
        for name, (k, value) in bad.items():
            V[f"s7 update {name} at {e}"] = (
                pre_update(era, pp_proposal(mp((uint(k), value)))),
                era,
            )
        # ``decodeProtVer``: the major version may be at most one above the era's
        # highest (``succVersion (ProtVerHigh era)``).
        high = {"shelley": 2, "allegra": 3, "mary": 4, "alonzo": 6, "babbage": 8}
        top = high[era[0]] + 1
        for major in (top, top + 1, 11):
            V[f"s7 update protocol version {major}.0 at {e}"] = (
                pre_update(era, pp_proposal(mp((uint(14), arr(uint(major), uint(0)))))),
                era,
            )
    for era in (SHELLEY, ("alonzo", 6)):
        e = _short_era(era)
        nonces = {
            "neutral": arr(uint(0)),
            "hash": arr(uint(1), bs(H32)),
            "neutral indef": indef(uint(0)),
            "hash indef": indef(uint(1), bs(H32)),
            "neutral extra": arr(uint(0), bs(H32)),
            "hash short": arr(uint(1)),
            "hash extra": arr(uint(1), bs(H32), uint(0)),
            "tag 2": arr(uint(2), bs(H32)),
            "hash 31 bytes": arr(uint(1), bs(H32[:31])),
            "empty": arr(),
            "not an array": uint(0),
        }
        for name, n in nonces.items():
            V[f"s7 update extra entropy {name} at {e}"] = (
                pre_update(era, pp_proposal(mp((uint(13), n)))),
                era,
            )
        V[f"s7 update decentralization 3/2 at {e}"] = (
            pre_update(era, pp_proposal(mp((uint(12), ratio(uint(3), uint(2)))))),
            era,
        )
    for era in (SHELLEY, ("mary", 4)):
        e = _short_era(era)
        V[f"s7 update min utxo value 2^64 at {e}"] = (
            pre_update(era, pp_proposal(mp((uint(15), BIG_2_64)))),
            era,
        )
    bad_int64 = b"\x1b\x80\x00\x00\x00\x00\x00\x00\x00"  # 2^63
    alonzo_bad = {
        "coins per utxo 2^64": (17, BIG_2_64),
        "cost models empty": (18, mp()),
        "cost models v1 165": (18, mp((uint(0), cost_model(165)))),
        "cost models v1 167": (18, mp((uint(0), cost_model(167)))),
        "cost models v1 indef": (18, mp((uint(0), indef(*([uint(0)] * 166))))),
        "cost models v1 negative": (18, mp((uint(0), cost_model(166, nint(-7))))),
        "cost models v1 2^63": (18, mp((uint(0), cost_model(166, bad_int64)))),
        "cost models v1 -2^63": (
            18,
            mp((uint(0), cost_model(166, b"\x3b" + b"\x7f" + b"\xff" * 7))),
        ),
        "cost models v2 175": (18, mp((uint(1), cost_model(175)))),
        "cost models v2 174": (18, mp((uint(1), cost_model(174)))),
        "cost models v1 and v2": (
            18,
            mp((uint(0), cost_model(166)), (uint(1), cost_model(175))),
        ),
        "cost models v3 251": (18, mp((uint(2), cost_model(251)))),
        "cost models language 4": (18, mp((uint(4), cost_model(166)))),
        "cost models language 256": (18, mp((uint(256), cost_model(166)))),
        "cost models language repeated": (
            18,
            mp((uint(0), cost_model(166)), (uint(0), cost_model(166, uint(1)))),
        ),
        "cost models language repeated, first short": (
            18,
            mp((uint(0), cost_model(10)), (uint(0), cost_model(166))),
        ),
        "cost models indef map": (18, indef_map((uint(0), cost_model(166)))),
        "cost models not a map": (18, arr(cost_model(166))),
        "cost models params not a list": (18, mp((uint(0), uint(0)))),
        "prices indef": (19, indef(S6_RATIO, S6_RATIO)),
        "prices short": (19, arr(S6_RATIO)),
        "prices extra": (19, arr(S6_RATIO, S6_RATIO, S6_RATIO)),
        "prices 3/2 and 2/1": (
            19,
            arr(ratio(uint(3), uint(2)), ratio(uint(2), uint(1))),
        ),
        "prices negative": (19, arr(ratio(nint(-1), uint(2)), S6_RATIO)),
        "prices bignum tag head 0xd8": (
            19,
            arr(S6_RATIO, tag(30, arr(uint(1), b"\xd8\x02" + bs(b"\x02")))),
        ),
        "max tx ex units indef": (20, indef(uint(1), uint(1))),
        "max tx ex units short": (20, arr(uint(1))),
        "max tx ex units 2^64": (20, arr(BIG_2_64, uint(1))),
        "max tx ex units 2^64 - 1": (20, arr(word64_max, uint(1))),
        "max tx ex units negative": (20, arr(nint(-1), uint(1))),
        "max block ex units null": (21, NULL),
        "max value size 2^32": (22, uint(1 << 32)),
        "collateral percentage 65536": (23, uint(65_536)),
        "max collateral inputs 65536": (24, uint(65_536)),
    }
    for era in (("alonzo", 5), ("alonzo", 6), BABBAGE, ("babbage", 8)):
        e = _short_era(era)
        for name, (k, value) in alonzo_bad.items():
            V[f"s7 update {name} at {e}"] = (
                pre_update(era, pp_proposal(mp((uint(k), value)))),
                era,
            )

    # The ``Update`` record and the proposals map.
    for era in (SHELLEY, ("alonzo", 6), BABBAGE):
        e = _short_era(era)
        ppu = mp((uint(0), uint(44)))
        shapes = {
            "two genesis keys": arr(
                mp((bs(GENESIS), ppu), (bs(GENESIS_2), mp((uint(1), uint(2))))), uint(3)
            ),
            "two genesis keys unsorted": arr(
                mp((bs(GENESIS_2), ppu), (bs(GENESIS), mp((uint(1), uint(2))))), uint(3)
            ),
            "genesis key repeated": arr(
                mp((bs(GENESIS), ppu), (bs(GENESIS), mp((uint(1), uint(2))))), uint(3)
            ),
            "genesis key repeated, first proposal bad": arr(
                mp((bs(GENESIS), mp((uint(99), uint(0)))), (bs(GENESIS), ppu)), uint(3)
            ),
            "genesis key 27 bytes": pp_proposal(ppu, key=bs(GENESIS[:27])),
            "genesis key 29 bytes": pp_proposal(ppu, key=bs(GENESIS + b"\x00")),
            "genesis key as text": pp_proposal(ppu, key=text("g")),
            "genesis key indefinite bytes": pp_proposal(
                ppu, key=indef_bytes(GENESIS[:14], GENESIS[14:])
            ),
            "proposals indef map": arr(indef_map((bs(GENESIS), ppu)), uint(3)),
            "proposals not a map": arr(arr(bs(GENESIS), ppu), uint(3)),
            "proposal not a map": pp_proposal(arr(uint(0), uint(44))),
            "proposal key as text": pp_proposal(mp((text("a"), uint(1)))),
            "proposal key negative": pp_proposal(mp((nint(-1), uint(1)))),
            "proposal key 2^64": pp_proposal(mp((BIG_2_64, uint(1)))),
            "epoch 2^64 - 1": pp_proposal(ppu, epoch=word64_max),
            "epoch 2^64": pp_proposal(ppu, epoch=BIG_2_64),
            "epoch negative": pp_proposal(ppu, epoch=nint(-1)),
        }
        for name, update in shapes.items():
            V[f"s7 update {name} at {e}"] = (pre_update(era, update), era)
    V.update(_stage7_fuzz_vectors(300))
    return V


def _stage7_fuzz_vectors(count: int, seed: int = 4517) -> dict:
    """Pre-Conway certificates and update proposals built from random (seeded)
    choices. Each choice is valid most of the time and broken now and then, so that
    about half the rows are accepted and the others reach each decoder's checks."""
    import random

    rnd = random.Random(seed)
    noise = 0.06

    def pick(*xs):
        return rnd.choice(xs)

    def either(good, *bad):
        """``good`` most of the time, else one of ``bad``."""
        return rnd.choice(bad) if bad and rnd.random() < noise else good

    def integer(v):
        return uint(v) if v < 1 << 64 else bignum(v)

    def hash_bytes(size):
        b = bytes(rnd.randrange(256) for _ in range(size))
        return either(
            bs(b),
            bs(b[:-1]),
            bs(b + b"\x00"),
            text("x"),
            indef_bytes(b[:3], b[3:]),
        )

    def shape(*xs):
        xs = list(xs)
        form = either("def", "indef", "short", "extra", "indef extra", "def", "indef")
        if form == "def" and rnd.random() < 0.15:
            form = "indef"
        return {
            "def": lambda: arr(*xs),
            "indef": lambda: indef(*xs),
            "short": lambda: arr(*xs[:-1]),
            "extra": lambda: arr(*xs, uint(0)),
            "indef extra": lambda: indef(*xs, uint(0)),
        }[form]()

    def word(bits):
        good = uint(pick(0, 1, rnd.randrange(1 << bits), (1 << bits) - 1))
        return either(
            good,
            integer(1 << bits),
            nint(-1),
            text("1"),
            TRUE,
            NULL,
            bignum(5),
        )

    def credential():
        return shape(uint(either(pick(0, 1), 2)), hash_bytes(28))

    def delta():
        return either(
            pick(
                uint(rnd.randrange(1 << 40)),
                nint(-rnd.randrange(1, 1 << 40)),
                bignum(1 << rnd.randrange(64, 80)),
                tag(3, bs(b"\x01" + bytes(8))),
            ),
            text("1"),
            arr(),
        )

    def mir():
        pot = either(pick(uint(0), uint(1)), uint(2), FALSE, nint(-1))
        if rnd.random() < 0.6:
            pairs = [(credential(), delta()) for _ in range(rnd.randrange(4))]
            if pairs and rnd.random() < 0.2:
                pairs.append((pairs[0][0], delta()))
            target = (indef_map if rnd.random() < 0.2 else mp)(*pairs)
        else:
            target = word(64)
        return shape(uint(6), shape(pot, target))

    def genesis_delegation():
        return shape(uint(5), hash_bytes(28), hash_bytes(28), hash_bytes(32))

    def ratio_value(unit):
        d = pick(1, 2, 3, 10, 1000, (1 << 64) - 1)
        n = rnd.randrange(d + 1) if unit else pick(0, 1, 3, 7, d * 3)
        return either(
            pick(ratio(integer(n), integer(d)), tag(30, indef(integer(n), integer(d)))),
            ratio(integer(d + 1), integer(d)),
            ratio(nint(-1), uint(2)),
            ratio(integer(1 << 64), uint(1)),
            arr(integer(n), integer(d)),
            uint(1),
        )

    def field_value(k, era):
        if k in (0, 1, 5, 6, 15, 16, 17):
            return word(64)
        if k in (2, 3, 7, 22):
            return word(32)
        if k in (4, 8, 23, 24):
            return word(16)
        if k in (9,):
            return ratio_value(False)
        if k in (10, 11, 12):
            return ratio_value(True)
        if k == 13:
            return either(
                pick(arr(uint(0)), shape(uint(1), hash_bytes(32))),
                arr(uint(2), bs(H32)),
                arr(),
                uint(0),
            )
        if k == 14:
            high = {2: 2, 3: 3, 4: 4, 5: 6, 6: 6, 7: 8, 8: 8}[era[1]]
            major = either(rnd.randrange(high + 2), high + 2, 13, 14, 1 << 32)
            return shape(integer(major), word(32))
        if k == 18:
            pairs = []
            for _ in range(rnd.randrange(1, 3)):
                lang = either(pick(0, 1), 2, 3, 4)
                n = {0: 166, 1: 175}.get(lang, 251) + either(0, -1, 1)
                v = either(
                    pick(uint(0), nint(-5), uint(rnd.randrange(1 << 32))),
                    b"\x1b\x80\x00\x00\x00\x00\x00\x00\x00",
                    text("1"),
                )
                params = (indef if rnd.random() < 0.2 else arr)(*([v] * n))
                pairs.append((uint(lang), params))
            return (indef_map if rnd.random() < 0.2 else mp)(*pairs)
        if k == 19:
            return either(
                arr(ratio_value(False), ratio_value(False)),
                indef(S6_RATIO, S6_RATIO),
                arr(S6_RATIO),
                arr(S6_RATIO, S6_RATIO, S6_RATIO),
            )
        if k in (20, 21):
            return either(
                arr(word(63), word(63)),
                indef(uint(1), uint(1)),
                arr(uint(1)),
                arr(uint((1 << 64) - 1), uint(1)),
                NULL,
            )
        return word(64)

    def ppu(era):
        valid = {
            2: list(range(17)),
            3: list(range(17)),
            4: list(range(17)),
            5: [k for k in range(25) if k != 15],
            6: [k for k in range(25) if k != 15],
            7: [k for k in range(25) if k not in (12, 13, 15)],
            8: [k for k in range(25) if k not in (12, 13, 15)],
        }[era[1]]
        keys = rnd.sample(valid, rnd.randrange(4))
        if rnd.random() < noise:
            keys.append(rnd.randrange(27))
        if keys and rnd.random() < noise:
            keys.append(keys[0])
        pairs = [(uint(k), field_value(k, era)) for k in keys]
        if rnd.random() < noise:
            pairs.append((text("a"), uint(0)))
        return (indef_map if rnd.random() < 0.2 else mp)(*pairs)

    def update(era):
        pairs = [(hash_bytes(28), ppu(era)) for _ in range(rnd.randrange(1, 4))]
        if rnd.random() < 0.1:
            pairs.append((pairs[0][0], ppu(era)))
        proposals = (indef_map if rnd.random() < 0.1 else mp)(*pairs)
        epoch = word(64)
        if rnd.random() < noise:
            return shape(proposals, epoch)
        return arr(proposals, epoch)

    V = {}
    for i in range(count):
        era = rnd.choice(PRE_CONWAY)
        kind = rnd.randrange(3)
        if kind < 2 and rnd.random() < 0.05:
            # Conway refuses both tags, whatever follows them.
            era = pick(("conway", 9), ("conway", 10))
            cert = mir() if kind == 0 else genesis_delegation()
            raw = tx(body(certs(cert)))
        elif kind == 0:
            raw = pre_certs(era, *[mir() for _ in range(rnd.randrange(1, 3))])
        elif kind == 1:
            raw = pre_certs(era, genesis_delegation())
        else:
            raw = pre_update(era, update(era))
        V[f"s7 fuzz {i}"] = (raw, era)
    return V


# --- independent CBOR item boundaries (for the expected hashes) --------------------


def _head(b: bytes, i: int):
    ib = b[i]
    major, info = ib >> 5, ib & 31
    i += 1
    if info < 24:
        return major, info, i
    if info == 31:
        return major, None, i
    n = 1 << (info - 24)
    return major, int.from_bytes(b[i : i + n], "big"), i + n


def _end(b: bytes, i: int) -> int:
    major, arg, i = _head(b, i)
    if major in (0, 1, 7):
        return i
    if major in (2, 3):
        if arg is None:
            while b[i] != 0xFF:
                i = _end(b, i)
            return i + 1
        return i + arg
    if major == 6:
        return _end(b, i)
    n = arg if major == 4 or arg is None else 2 * arg
    if arg is None:
        while b[i] != 0xFF:
            i = _end(b, i)
        return i + 1
    for _ in range(n):
        i = _end(b, i)
    return i


def _items(b: bytes, i: int) -> list:
    """Spans of the elements of the array at ``i`` (tags skipped)."""
    major, arg, i = _head(b, i)
    while major == 6:
        major, arg, i = _head(b, i)
    assert major == 4
    out = []
    while (arg is None and b[i] != 0xFF) or (arg is not None and len(out) < arg):
        j = _end(b, i)
        out.append((i, j))
        i = j
    return out


def _entries(b: bytes, i: int) -> dict:
    """uint key -> value span of the map at ``i``."""
    major, arg, i = _head(b, i)
    assert major == 5
    out = {}
    n = 0
    while (arg is None and b[i] != 0xFF) or (arg is not None and n < arg):
        km, kv, _ = _head(b, i)
        k_end = _end(b, i)
        v_end = _end(b, k_end)
        out[kv if km == 0 else None] = (k_end, v_end)
        i = v_end
        n += 1
    return out


def expected_hashes(raw: bytes) -> dict:
    """Hashes Haskell takes over original bytes, computed from the vector's bytes:
    ``hashData`` of each witness datum (blake2b-256 of its bytes,
    cardano-ledger-core ``Plutus/Data.hs:259-260``) and ``hashScript`` of each
    native script witness (blake2b-224 of 0x00 and its bytes, ``Core.hs:615``)."""
    from hashlib import blake2b

    tx_items = _items(raw, 0)
    wits = _entries(raw, tx_items[1][0])
    out = {}
    if 4 in wits:
        out["datum_hashes"] = [
            blake2b(raw[s:e], digest_size=32).hexdigest()
            for s, e in _items(raw, wits[4][0])
        ]
        out["datums_cbor"] = raw[wits[4][0] : wits[4][1]].hex()
    if 1 in wits:
        out["native_script_hashes"] = [
            blake2b(b"\x00" + raw[s:e], digest_size=28).hexdigest()
            for s, e in _items(raw, wits[1][0])
        ]
    if 5 in wits:
        out["redeemers_cbor"] = raw[wits[5][0] : wits[5][1]].hex()
    out["witnesses_cbor"] = raw[tx_items[1][0] : tx_items[1][1]].hex()
    # The auxiliary data is the last element: the fourth after an is-valid flag, the
    # third without one (an accepted 3-element transaction has no flag).
    aux = tx_items[-1] if len(tx_items) in (3, 4) else None
    if aux is not None and raw[aux[0]] not in (0xF4, 0xF5, 0xF6):
        out["auxdata_cbor"] = raw[aux[0] : aux[1]].hex()
    return out


# --- Stage 7: what Haskell refuses (M7.1.4d) ----------------------------------------
#
# Indefinite-length byte strings. Below version 12 every ledger byte string is read
# with ``decodeBytes`` or ``decodeByteArray`` (cardano-ledger-binary
# ``Decoding/Decoder.hs:353-363, 1376-1385``), which take a definite string only and
# refuse anything else with cborg's "expected bytes" or "expected string". Plutus data
# and metadata take indefinite strings at every version. Stage 7 rewrites, one at a
# time, every definite byte string of every accepted stage-2 to stage-6 vector, and
# every byte string inside a tag-24 item (inline datums, script references), as an
# indefinite-length string of two chunks (one when it is shorter than two bytes): one
# row per era and position (the first vector that has it), so every byte field of
# every era the earlier stages build is covered, refused or accepted as Haskell says.
# Fixed rows add the places Haskell accepts them: Plutus data in witness datums,
# redeemers and inline datums (a bignum's bytes too), and metadata.
#
# Tag-30 rationals. ``BoundedRatio`` reads tag 30 with ``decodeRationalWithTag``
# (``Plain.hs:159-168``): a definite or indefinite array of integers read with
# ``decodeInteger``, exactly two, the denominator not zero; then ``boundRational``.
# Each malformed (and some valid) content goes into a pool margin (``UnitInterval``),
# the pool pledge influence of a parameter update (``NonNegativeInterval``) and a
# committee quorum (``UnitInterval``).

_S7_BODY_KEYS = {
    0: "inputs",
    1: "outputs",
    2: "fee",
    3: "ttl",
    4: "certs",
    5: "withdrawals",
    6: "update",
    7: "aux hash",
    8: "validity start",
    9: "mint",
    11: "script data hash",
    13: "collateral",
    14: "required signers",
    15: "network id",
    16: "collateral return",
    17: "total collateral",
    18: "reference inputs",
    19: "votes",
    20: "proposals",
    21: "treasury",
    22: "donation",
}
_S7_WITNESS_KEYS = {
    0: "vkey witnesses",
    1: "native scripts",
    2: "bootstrap witnesses",
    3: "plutus v1",
    4: "datums",
    5: "redeemers",
    6: "plutus v2",
    7: "plutus v3",
}


def _s7_byte_strings(raw: bytes, string_major: int = 2):
    """``(start, end, label)`` of every definite byte string (``string_major`` 2) or
    text string (3) in a transaction, with a readable path; map keys show as ``kN``
    (uint keys) or ``key``/``value``."""
    out = []

    def go(i: int, path: tuple) -> None:
        major, arg, j = _head(raw, i)
        if major == string_major and arg is not None:
            out.append((i, _end(raw, i), path))
        elif major == 6:
            go(j, path + (f"#{arg}",))
        elif major == 4:
            k = 0
            while (arg is None and raw[j] != 0xFF) or (arg is not None and k < arg):
                go(j, path + (str(k),))
                j = _end(raw, j)
                k += 1
        elif major == 5:
            k = 0
            while (arg is None and raw[j] != 0xFF) or (arg is not None and k < arg):
                km, kv, _ = _head(raw, j)
                name = f"k{kv}" if km == 0 else "key"
                go(j, path + ((name + " key") if km == 0 else "key",))
                j = _end(raw, j)
                go(j, path + (name if km == 0 else "value",))
                j = _end(raw, j)
                k += 1

    go(0, ())
    return out


def _s7_label(path: tuple) -> str:
    parts = list(path)
    if not parts:
        return "tx"
    top = {"0": "body", "1": "witnesses"}.get(parts[0], "aux data")
    rest = parts[1:]
    keys = {"body": _S7_BODY_KEYS, "witnesses": _S7_WITNESS_KEYS}.get(top, {})
    if rest and rest[0].startswith("k") and rest[0][1:].isdigit():
        rest[0] = keys.get(int(rest[0][1:]), rest[0])
    return f"{top} {'/'.join(rest)}" if rest else top


def _s7_indefinite(payload: bytes) -> bytes:
    if len(payload) >= 2:
        return b"\x5f" + bs(payload[:1]) + bs(payload[1:]) + b"\xff"
    return b"\x5f" + bs(payload) + b"\xff"


def stage7_bytes_vectors(accepted: list) -> dict:
    """``accepted`` lists ``(name, raw, (era, pv))`` of the vectors Haskell accepts."""
    V = {}
    seen = set()
    for name, raw, (era, pv) in accepted:
        # Text strings too (review of M7.1.4d): ``decodeString`` has the same gate
        # (``Decoding/Decoder.hs:1555-1561``), so the ``Url`` and ``DnsName`` fields
        # refuse an indefinite one with "expected string" below version 12; metadata
        # text takes it. One chunk, so no chunk splits a UTF-8 character.
        for start, end, path in _s7_byte_strings(raw, 3):
            label = _s7_label(path)
            if ("text", era, label) in seen:
                continue
            seen.add(("text", era, label))
            chunk = raw[start:end]
            mutant = raw[:start] + b"\x7f" + chunk + b"\xff" + raw[end:]
            V[f"s7 indefinite text at {era} {label}"] = (mutant, (era, pv))
        for start, end, path in _s7_byte_strings(raw):
            _, _, body_start = _head(raw, start)
            payload = raw[body_start:end]
            label = _s7_label(path)
            key = (era, label)
            if key not in seen:
                seen.add(key)
                mutant = raw[:start] + _s7_indefinite(payload) + raw[end:]
                V[f"s7 indefinite bytes at {era} {label}"] = (mutant, (era, pv))
            if not (path and path[-1] == "#24" and payload):
                continue
            try:
                if _end(payload, 0) != len(payload):
                    continue
            except IndexError:
                continue
            for s2, e2, p2 in _s7_byte_strings(payload):
                _, _, b2 = _head(payload, s2)
                inner = payload[:s2] + _s7_indefinite(payload[b2:e2]) + payload[e2:]
                label2 = f"{label} inside/{'/'.join(p2)}"
                if (era, label2) in seen:
                    continue
                seen.add((era, label2))
                # ``raw[start:end]`` is the content of the tag 24, its head before it.
                mutant = raw[:start] + bs(inner) + raw[end:]
                V[f"s7 indefinite bytes at {era} {label2}"] = (mutant, (era, pv))
    return V


def _s7_rational_contents() -> dict:
    """Name -> the content of a tag 30."""
    u, n, NULL_ = uint, nint, NULL
    ib = indef_bytes
    return {
        "[1, null]": arr(u(1), NULL_),
        "[null, 2]": arr(NULL_, u(2)),
        "[1, undefined]": arr(u(1), b"\xf7"),
        "[1, true]": arr(u(1), TRUE),
        "[false, 1]": arr(FALSE, u(1)),
        "[half 1.0, null]": arr(b"\xf9\x3c\x00", NULL_),
        "[1, half 2.0]": arr(u(1), b"\xf9\x40\x00"),
        "[double 0.5, 2]": arr(b"\xfb\x3f\xe0\x00\x00\x00\x00\x00\x00", u(2)),
        "[1, bytes]": arr(u(1), bs(b"\x02")),
        '["1/2", null]': arr(text("1/2"), NULL_),
        "[[1], 2]": arr(arr(u(1)), u(2)),
        "[30([1, 2]), 1]": arr(tag(30, arr(u(1), u(2))), u(1)),
        "[1, 2, 3]": arr(u(1), u(2), u(3)),
        "[1, 2, null]": arr(u(1), u(2), NULL_),
        "[1]": arr(u(1)),
        "[]": arr(),
        "[_ 1]": b"\x9f" + u(1) + b"\xff",
        "[_ 1, 2]": b"\x9f" + u(1) + u(2) + b"\xff",
        "[_ 1, null]": b"\x9f" + u(1) + NULL_ + b"\xff",
        "[1, 0]": arr(u(1), u(0)),
        "[0, 0]": arr(u(0), u(0)),
        "[1, bignum 0]": arr(u(1), tag(2, bs(b""))),
        "[1, -2]": arr(u(1), n(-2)),
        "[-1, -2]": arr(n(-1), n(-2)),
        "[0, -1]": arr(u(0), n(-1)),
        "[bignum 1, bignum 2]": arr(bignum(1), bignum(2)),
        "[bignum(indefinite bytes) 1, 2]": arr(tag(2, ib(b"\x01")), u(2)),
        "[1, bignum(indefinite bytes) 2]": arr(u(1), tag(2, ib(b"\x02"))),
        "[1, tag 4 decimal]": arr(u(1), tag(4, arr(n(-1), u(5)))),
        "[tag 99 1, 2]": arr(tag(99, u(1)), u(2)),
        "uint 1": u(1),
        "null": NULL_,
        "bytes": bs(b"\x01\x02"),
        "30([1, 2])": tag(30, arr(u(1), u(2))),
    }


def stage7_fixed_vectors() -> dict:
    V = {}
    two = indef_bytes(b"\x01", b"\x02")
    V["s7 plutus data bytes indefinite in a redeemer (map form)"] = (
        tx(w=wits(None, redeemer_map(two))),
        CONWAY,
    )
    V["s7 plutus data bytes indefinite in a redeemer (list form)"] = (
        tx(w=wits(None, redeemer_list(two))),
        CONWAY,
    )
    V["s7 plutus data bytes indefinite in an inline datum"] = (
        tx(body(outputs=inline_datum(two))),
        CONWAY,
    )
    V["s7 plutus data bytes indefinite in a constructor field"] = (
        tx(w=datum_wits(tag(121, arr(indef_bytes(b"ab", b"cd"))))),
        CONWAY,
    )
    V["s7 plutus data bytes of 100 in chunks of 64 and 36"] = (
        tx(w=datum_wits(indef_bytes(bytes(64), bytes(36)))),
        CONWAY,
    )
    V["s7 plutus data bignum with indefinite bytes"] = (
        tx(w=datum_wits(tag(2, indef_bytes(b"\x01", b"\x00")))),
        CONWAY,
    )
    for key, version in ((3, "v1"), (6, "v2"), (7, "v3")):
        V[f"s7 plutus {version} witness script indefinite"] = (
            tx(
                w=wits(None, (uint(key), set258(indef_bytes(b"\x01\x02", b"\x03\x04"))))
            ),
            CONWAY,
        )
    V["s7 metadata bytes indefinite in a list"] = (
        tx(aux=mp((uint(1), arr(two)))),
        CONWAY,
    )
    for name, content in _s7_rational_contents().items():
        t30 = tag(30, content)
        V[f"s7 rational {name} as pool margin"] = (
            tx(body(pool_cert(margin=t30))),
            CONWAY,
        )
        V[f"s7 rational {name} as pledge influence"] = (
            tx(body(gov(param_change(mp((uint(9), t30)))))),
            CONWAY,
        )
        V[f"s7 rational {name} as committee quorum"] = (
            tx(body(gov(update_committee(quorum=t30)))),
            CONWAY,
        )
    # Another tag where tag 30 is due, and no tag at all (``assertTag 30``).
    V["s7 rational tag 31 as pool margin"] = (
        tx(body(pool_cert(margin=tag(31, arr(uint(1), uint(2)))))),
        CONWAY,
    )
    V["s7 rational bignum as pool margin"] = (
        tx(body(pool_cert(margin=bignum(1)))),
        CONWAY,
    )
    # The self-describe tag 55799 (review of M7.1.4d). cborg never skips it, so every
    # ledger decoder sees an unexpected tag: ``assertTag 30`` "Expecteg tag 30 but got
    # tag 55799", ``decodeInteger`` "expected integer", ``decodeListLenOrIndef``
    # "expected list len or indef", ``decodeWord64`` "expected word",
    # ``decodeBytes`` "expected bytes".
    sd = lambda x: tag(55799, x)  # noqa: E731
    ratio12 = arr(uint(1), uint(2))
    V["s7 self-describe around a rational element"] = (
        tx(body(pool_cert(margin=tag(30, arr(sd(uint(1)), uint(2)))))),
        CONWAY,
    )
    V["s7 self-describe around a rational"] = (
        tx(body(pool_cert(margin=sd(tag(30, ratio12))))),
        CONWAY,
    )
    V["s7 self-describe around a rational's array"] = (
        tx(body(pool_cert(margin=tag(30, sd(ratio12))))),
        CONWAY,
    )
    V["s7 self-describe around the fee"] = (tx(body(fee=sd(uint(200_000)))), CONWAY)
    V["s7 self-describe around a tx id"] = (
        tx(body(inputs=set258(arr(sd(bs(TXID)), uint(0))))),
        CONWAY,
    )
    V["s7 self-describe around the outputs"] = (
        tx(body(outputs=sd(arr(out())))),
        CONWAY,
    )
    V["s7 self-describe around the transaction"] = (sd(tx()), CONWAY)
    return V


def ask_oracle(requests: list) -> list:
    """``requests`` are ``(kind, era, protocol version, bytes)``."""
    reqs = [
        json.dumps(
            {
                "id": i,
                "op": "decode",
                "kind": kind,
                "era": era,
                "protocol_version": [pv, 0],
                "cbor": r.hex(),
            }
        )
        for i, (kind, era, pv, r) in enumerate(requests)
    ]
    p = subprocess.run(
        ["docker", "run", "--rm", "-i", ORACLE_IMAGE, "serve"],
        input="\n".join(reqs) + "\n",
        capture_output=True,
        text=True,
        timeout=600,
        check=True,
    )
    answers = {a["id"]: a for a in map(json.loads, p.stdout.splitlines())}
    out = []
    for i in range(len(requests)):
        a = answers[i]
        if "hash_from_original_bytes" not in a:
            # The oracle could not answer (not a verdict): fail closed.
            raise RuntimeError(f"oracle error on request {i}: {a.get('error_text')}")
        out.append(a)
    return out


def oracle_version() -> dict:
    p = subprocess.run(
        ["docker", "run", "--rm", ORACLE_IMAGE, "--version"],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    return p.stdout.strip()


def build() -> dict:
    V = {
        name: (raw, ("conway", PROTOCOL_VERSION[0])) for name, raw in vectors().items()
    }
    V.update(stage2_vectors())
    V.update(stage3_vectors())
    V.update(stage4_vectors())
    V.update(stage5_vectors())
    V.update(stage6_vectors())
    pre_conway = stage7_vectors()
    V.update(pre_conway)
    V.update(stage7_fixed_vectors())
    answers = ask_oracle([("tx", era, pv, raw) for raw, (era, pv) in V.values()])
    # Stage 7 byte-string rows derive from the vectors Haskell accepts, the
    # pre-Conway certificate and update vectors (``stage7_vectors``) aside.
    S7 = stage7_bytes_vectors(
        [
            (name, raw, ep)
            for (name, (raw, ep)), a in zip(V.items(), answers)
            if a["ok"] and name not in pre_conway
        ]
    )
    answers += ask_oracle([("tx", era, pv, raw) for raw, (era, pv) in S7.values()])
    V.update(S7)
    vectors_out = []
    part_requests = []
    for (name, (raw, (era, pv))), a in zip(V.items(), answers):
        entry = {
            "name": name,
            "cbor": raw.hex(),
            "haskell_ok": a["ok"],
            "haskell_txid": a["hash_from_original_bytes"],
            "haskell_error": a.get("error_text"),
        }
        if (era, pv) != ("conway", PROTOCOL_VERSION[0]):
            entry["era"] = era
            entry["protocol_version"] = pv
        if a["ok"] and a["canonical_reencode"] != raw.hex():
            # Haskell re-encodes the transaction array: a definite array, with the
            # is-valid flag even when it was sent without.
            entry["haskell_reencode"] = a["canonical_reencode"]
        if a["ok"] and name.startswith(("s2 ", "s3 ", "s4 ", "s5 ", "s6 ", "s7 ")):
            hashes = expected_hashes(raw)
            for kind in ("witnesses", "auxdata"):
                if f"{kind}_cbor" in hashes:
                    part = bytes.fromhex(hashes.pop(f"{kind}_cbor"))
                    part_requests.append((entry, kind, (kind, era, pv, part)))
            entry.update(hashes)
        vectors_out.append(entry)
    if part_requests:
        part_answers = ask_oracle([r for _, _, r in part_requests])
        for (entry, kind, _), a in zip(part_requests, part_answers):
            if not a["ok"]:
                raise RuntimeError(f"{entry['name']}: Haskell rejects the {kind}")
            entry[f"haskell_{kind}_hash"] = a["hash_from_original_bytes"]
    return {
        "oracle": {
            "description": (
                "vibe-node ledger oracle (infra/ledger-oracle), linked against the "
                "cardano-node 11.2.4 library set; op decode, kind tx (decodeFullAnnotator "
                "of Tx TopTx era), and kinds witnesses and auxdata for the parts of the "
                "stage-2 vectors; era conway unless a vector names another"
            ),
            "protocol_version": PROTOCOL_VERSION,
            "version": oracle_version(),
        },
        "vectors": vectors_out,
    }


def main(argv: list) -> int:
    data = build()
    if "--check" in argv:
        old = json.loads(OUT.read_text())
        if old["vectors"] != data["vectors"]:
            print("oracle answers differ from", OUT.name)
            return 1
        print("oracle answers match", OUT.name)
        return 0
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {len(data['vectors'])} vectors to {OUT.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
