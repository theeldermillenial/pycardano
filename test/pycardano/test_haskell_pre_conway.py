"""Pre-Conway certificates and update proposals decoded as Haskell decodes them.

The stage-7 rows of ``conway_tx_decode.json`` (see ``gen_conway_tx_vectors.py``)
carry the Haskell ledger's verdict, tx id and error text for genesis delegation
(tag 5) and MIR (tag 6) certificates and for the ``Update`` field (body key 6) at
protocol versions 2 to 8, and for Conway's refusal of tags 5 and 6 at 9 and 10.
``test_haskell_oracle_conway.py`` checks the verdicts, tx ids and re-encodings of
every row; this module checks the error texts, the decoded values and Haskell's
encodings.

Haskell (cardano-ledger, as linked by cardano-node 11.2.4):

* ``DecCBOR (ShelleyTxCert era)``, ``GenesisDelegCert``, ``MIRCert``, ``MIRPot`` and
  ``MIRTarget`` (cardano-ledger-shelley ``TxCert.hs:294-537``);
* ``Update`` and ``ProposedPPUpdates`` (cardano-ledger-shelley ``PParams.hs:250-312``);
* ``DecCBOR (PParamsUpdate era)`` (cardano-ledger-core ``Core/PParams.hs:264-300``)
  over each era's ``eraPParams`` (cardano-ledger-shelley, -alonzo and -babbage
  ``PParams.hs``).
"""

import json
import pathlib
from fractions import Fraction
from test.pycardano.test_address_error_text import read_haskell_string

import pytest

from pycardano import (
    AlonzoProtocolParamUpdate,
    BabbageProtocolParamUpdate,
    GenesisKeyDelegation,
    MIRPot,
    MoveInstantaneousRewards,
    MoveInstantaneousRewardsCert,
    Nonce,
    ShelleyProtocolParamUpdate,
    StakeCredential,
    Transaction,
    Update,
    VerificationKeyHash,
    VrfKeyHash,
)
from pycardano.exception import DeserializeException

RESOURCES = pathlib.Path(__file__).parent.parent / "resources" / "haskell"
VECTORS_FILE = RESOURCES / "ledger_oracle" / "conway_tx_decode.json"
# The stage-7 rows of M7.1.4e. The other ``s7`` rows (indefinite byte and text
# strings, Plutus data, metadata, rationals and tag 55799, M7.1.4d) and their texts
# are checked in test_refuse_like_haskell.py.
PRE_CONWAY_FAMILIES = (
    "s7 golden ",
    "s7 genesis ",
    "s7 mir ",
    "s7 conway ",
    "s7 update ",
    "s7 fuzz ",
)
ROWS = {
    v["name"]: v
    for v in json.loads(VECTORS_FILE.read_text())["vectors"]
    if v["name"].startswith(PRE_CONWAY_FAMILIES)
}

_PREFIX = 'DecoderErrorDeserialiseFailure "Tx" (DeserialiseFailure '


def _decode(v):
    return Transaction.from_cbor(
        bytes.fromhex(v["cbor"]), protocol_version=v.get("protocol_version", 10)
    )


def _haskell_text(v) -> str:
    err = v["haskell_error"]
    assert err.startswith(_PREFIX) and err.endswith(")"), err
    offset, _, literal = err[len(_PREFIX) : -1].partition(" ")
    assert offset.isdigit(), err
    return read_haskell_string(literal)


# Rows whose Haskell text pycardano does not write, by a fragment of the name.
TEXT_NOT_MATCHED = {
    # Haskell reads a missing field from the item after the array; its text names
    # that item.
    "genesis delegation short": "the text names the item after the array",
    "genesis delegation indef short": "the text names the item after the array",
    "mir cert short": "the text names the item after the array",
    "mir record short": "the text names the item after the array",
    "mir record indef short": "the text names the item after the array",
    "mir record empty": "the text names the item after the array",
    # The credential decoder's own texts: the unknown key names the credential's
    # role, and a wrong hash size is ``decodeHash``'s text; the credential class is
    # shared and keeps its texts.
    "mir credential": "the credential class's texts",
    # cbor2 decodes tag 30 and writes its own text for a malformed rational.
    "zero denominator": "cbor2's rational text",
    "rho three elements": "cbor2's rational text",
}


def _text_rows():
    out = []
    for name, v in ROWS.items():
        if v["haskell_ok"] or name.startswith("s7 fuzz "):
            continue
        if any(fragment in name for fragment in TEXT_NOT_MATCHED):
            continue
        out.append(pytest.param(v, id=name))
    return out


TEXT_ROWS = _text_rows()


def test_text_rows_cover_every_decoder():
    texts = {_haskell_text(p.values[0]) for p in TEXT_ROWS}
    for fragment in (
        # Certificates.
        "Size mismatch when decoding Sum ShelleyTxCert.\nExpected 4, but found 5.",
        "Size mismatch when decoding Sum ShelleyTxCert.\nExpected 2, but found 3.",
        "An error occured while decoding ShelleyTxCert.\nError: Excess terms in array",
        "Number of bytes mismatch. Expected 28 number of bytes, but got 27",
        "Number of bytes mismatch. Expected 32 number of bytes, but got 28",
        "An error occured while decoding MIRPot not a valid key:.\nError: 2",
        "Size mismatch when decoding Record MIRCert.\nExpected 3, but found 2.",
        "An error occured while decoding MIRCert.\nError: Excess terms in array",
        "expected integer",
        "Genesis delegation certificates are no longer supported",
        "MIR certificates are no longer supported",
        # The update proposal.
        "An error occured while decoding (Int,Void) not a valid key:.\nError: 15",
        "Duplicate key:.\nError: 0 while decoding type PParamsUpdate ShelleyEra",
        "Duplicate key:.\nError: 0 while decoding type PParamsUpdate AllegraEra",
        "Duplicate key:.\nError: 0 while decoding type PParamsUpdate MaryEra",
        "Duplicate key:.\nError: 0 while decoding type PParamsUpdate AlonzoEra",
        "Duplicate key:.\nError: 0 while decoding type PParamsUpdate BabbageEra",
        "expected word",
        "expected word32",
        "expected word16",
        "expected int",
        "expected bytes",
        "expected list len or indef",
        "expected map len or indef",
        "Expected tag",
        "An error occured while decoding BoundedRatio.\nError: 3 % 2",
        "An error occured while decoding BoundedRatio.\nError: (-1) % 2",
        "Size mismatch when decoding Record CBORGroup.\nExpected 3, but found 2.",
        "Unsupported version value: 20. Expected value in bounds: [0, 13]",
        "Protocol version Version 4 exceeds the maximum expected version of Version 3",
        "Protocol version Version 10 exceeds the maximum expected version of Version 9",
        "Size mismatch when decoding Sum Nonce.\nExpected 1, but found 2.",
        "An error occured while decoding (Int,Nonce) not a valid key:.\nError: 2",
        "Expected array with 166 entries, but encoded array has 165 entries.",
        "Legacy CostModel decoding is not supported for PlutusV3 language version",
        "Failed to decode an Enum: 4 for TypeRep: Language",
        "An error occured while decoding RecD.\nError: Excess terms in array",
        "Size mismatch when decoding Record RecD.\nExpected 1, but found 2.",
        "An error occured while decoding ExUnits field.\n"
        "Error: values must not exceed maxBound :: Int64",
    ):
        assert any(fragment in t for t in texts), fragment


@pytest.mark.parametrize("vector", TEXT_ROWS)
def test_error_text_is_haskells(vector):
    with pytest.raises(DeserializeException) as info:
        _decode(vector)
    assert str(info.value) == _haskell_text(vector)


# --- the golden transactions of ouroboros-consensus --------------------------------


def _golden(era: str, pv: int):
    v = ROWS[f"s7 golden {era} {pv}"]
    assert v["haskell_ok"]
    return _decode(v)


@pytest.mark.parametrize(
    "era, pv",
    [
        ("shelley", 2),
        ("allegra", 3),
        ("mary", 4),
        ("alonzo", 5),
        ("alonzo", 6),
        ("babbage", 7),
        ("babbage", 8),
    ],
)
def test_golden_certificates_and_update(era, pv):
    tx = _golden(era, pv)
    body = tx.transaction_body
    certs = list(body.certificates)
    assert [type(c).__name__ for c in certs[2:6]] == [
        "GenesisKeyDelegation",
        "MoveInstantaneousRewardsCert",
        "MoveInstantaneousRewardsCert",
        "MoveInstantaneousRewardsCert",
    ]
    # Haskell encoded these certificates; each encodes back to its own bytes, so
    # the encoder is Haskell's too (``encodeGenesisDelegCert``, ``EncCBOR MIRCert``).
    encoded = b"".join(c.to_cbor() for c in certs)
    assert bytes([0x80 | len(certs)]) + encoded in body.original_cbor
    reserves, treasury, transfer = (c.move_instantaneous_rewards for c in certs[3:6])
    assert reserves.pot is MIRPot.RESERVES and isinstance(reserves.rewards, dict)
    assert treasury.pot is MIRPot.TREASURY and isinstance(treasury.rewards, dict)
    assert transfer.pot is MIRPot.RESERVES and transfer.rewards == 1
    assert all(isinstance(k, StakeCredential) for k in reserves.rewards)
    gd = certs[2]
    assert len(gd.genesis_hash) == 28 and len(gd.genesis_delegate_hash) == 28
    assert isinstance(gd.vrf_keyhash, VrfKeyHash)

    update = body.update
    assert isinstance(update, Update)
    assert update.epoch == 10
    (proposal,) = update.proposed_updates.values()
    expected_class = {
        2: ShelleyProtocolParamUpdate,
        3: ShelleyProtocolParamUpdate,
        4: ShelleyProtocolParamUpdate,
        5: AlonzoProtocolParamUpdate,
        6: AlonzoProtocolParamUpdate,
        7: BabbageProtocolParamUpdate,
        8: BabbageProtocolParamUpdate,
    }[pv]
    assert type(proposal) is expected_class
    assert proposal.max_block_header_size == 4000
    assert update.to_cbor() in body.original_cbor


# --- values, Python construction and Haskell's encodings ----------------------------


def _row(name):
    return _decode(ROWS[name])


def test_mir_deltas_are_integers_of_any_size():
    # ``DeltaCoin`` is an ``Integer`` (``decodeInteger``).
    for name, delta in (
        ("s7 mir delta negative at babbage 7", -5),
        ("s7 mir delta 2^64 at babbage 7", 1 << 64),
        ("s7 mir delta 2^70 at babbage 7", 1 << 70),
        ("s7 mir delta -2^64 - 1 at babbage 7", -(1 << 64) - 1),
    ):
        (cert,) = _row(name).transaction_body.certificates
        assert list(cert.move_instantaneous_rewards.rewards.values()) == [delta]


def test_bignums_are_read_as_decode_integer_reads_them():
    # cborg's ``decodeInteger`` (a ``DeltaCoin``, and each side of a rational) takes
    # a bignum only with the one-byte tag head around a definite byte string. The
    # decoded value hides both, so the body checks its original bytes.
    names = [n for n in ROWS if " bignum " in n and not n.startswith("s7 fuzz ")]
    assert len(names) == 37
    for name in names:
        v = ROWS[name]
        if v["haskell_ok"]:
            _decode(v)
            continue
        assert _haskell_text(v) == "expected integer", name
        with pytest.raises(DeserializeException, match="^expected integer$"):
            _decode(v)


def test_repeated_mir_credential_keeps_the_last_delta():
    # ``decodeMap`` below version 9: ``Map.fromList`` keeps the last entry.
    (cert,) = _row("s7 mir account repeated at shelley 2").transaction_body.certificates
    assert list(cert.move_instantaneous_rewards.rewards.values()) == [2]


def test_mir_rewards_encode_in_haskells_map_order():
    # ``Map (Credential Staking) DeltaCoin`` encodes in key order: a script
    # credential before a key credential. The unsorted row re-encodes sorted.
    sorted_tx = _row("s7 mir two accounts at babbage 7")
    unsorted_tx = _row("s7 mir two accounts unsorted at babbage 7")
    (a,) = sorted_tx.transaction_body.certificates
    (b,) = unsorted_tx.transaction_body.certificates
    assert a.to_cbor() == b.to_cbor()
    assert a.to_cbor() in sorted_tx.transaction_body.original_cbor


def test_update_fields_decode_per_era():
    tx = _row("s7 update all fields at shelley 2")
    (ppu,) = tx.transaction_body.update.proposed_updates.values()
    assert ppu.extra_entropy == Nonce(bytes([0xCD]) * 32)
    assert ppu.protocol_version == (2, 0)
    assert ppu.decentralization == Fraction(1, 2)
    assert ppu.min_utxo_value == 1_000_000
    tx = _row("s7 update all fields at alonzo 6")
    (ppu,) = tx.transaction_body.update.proposed_updates.values()
    assert ppu.cost_models == {0: [0] * 166}
    assert ppu.coins_per_utxo_word == 34_482
    assert ppu.max_tx_ex_units.mem == 10_000_000_000
    tx = _row("s7 update all fields at babbage 7")
    (ppu,) = tx.transaction_body.update.proposed_updates.values()
    assert ppu.ada_per_utxo_byte == 34_482
    assert not hasattr(ppu, "decentralization")


def test_repeated_cost_model_language_keeps_the_last_entry():
    tx = _row("s7 update cost models language repeated at babbage 7")
    (ppu,) = tx.transaction_body.update.proposed_updates.values()
    assert ppu.cost_models == {0: [1] * 166}


def test_update_encodes_as_haskell():
    # ``encCBOR (Update ..)``: a definite array of the proposals, a ``Map`` in key
    # order, and the epoch; each ``PParamsUpdate`` a definite map in tag order.
    sorted_tx = _row("s7 update two genesis keys at babbage 7")
    unsorted_tx = _row("s7 update two genesis keys unsorted at babbage 7")
    a = sorted_tx.transaction_body.update
    assert a.to_cbor() in sorted_tx.transaction_body.original_cbor
    # The unsorted row names the genesis keys 0x48.. then 0x47..; Haskell's ``Map``
    # encodes 0x47.. first.
    raw = unsorted_tx.transaction_body.update.to_cbor()
    assert raw.index(bytes([0x47]) * 28) < raw.index(bytes([0x48]) * 28)
    assert raw not in unsorted_tx.transaction_body.original_cbor
    indef = _row("s7 update all fields indef at alonzo 6").transaction_body.update
    definite = _row("s7 update all fields at alonzo 6").transaction_body
    assert indef.to_cbor() in definite.original_cbor


def test_built_certificates_round_trip():
    gd = GenesisKeyDelegation(
        VerificationKeyHash(bytes(28)),
        VerificationKeyHash(bytes([1]) * 28),
        VrfKeyHash(bytes([2]) * 32),
    )
    credential = StakeCredential(VerificationKeyHash(bytes([3]) * 28))
    mir = MoveInstantaneousRewardsCert(
        MoveInstantaneousRewards(MIRPot.TREASURY, {credential: -7})
    )
    transfer = MoveInstantaneousRewardsCert(
        MoveInstantaneousRewards(MIRPot.RESERVES, 1_000_000)
    )
    assert gd.to_cbor()[:3] == bytes([0x84, 0x05, 0x58])
    assert mir.to_cbor()[:4] == bytes([0x82, 0x06, 0x82, 0x01])
    assert GenesisKeyDelegation.from_cbor(gd.to_cbor(), protocol_version=2) == gd
    for cert in (mir, transfer):
        raw = cert.to_cbor()
        assert MoveInstantaneousRewardsCert.from_cbor(raw, protocol_version=2) == cert


def test_built_update_round_trips():
    ppu = BabbageProtocolParamUpdate(max_block_header_size=1_100, min_fee_a=44)
    update = Update({VerificationKeyHash(bytes(28)): ppu}, 5)
    raw = update.to_cbor()
    # Fields in tag order: 0 before 4.
    assert raw.endswith(bytes.fromhex("a200182c041904 4c05".replace(" ", "")))
    assert Update.from_cbor(raw, protocol_version=7).to_cbor() == raw


@pytest.mark.parametrize("version", [9, 10, 11])
def test_conway_refuses_tags_5_and_6(version):
    gd = GenesisKeyDelegation(
        VerificationKeyHash(bytes(28)),
        VerificationKeyHash(bytes(28)),
        VrfKeyHash(bytes(32)),
    )
    with pytest.raises(
        DeserializeException,
        match="^Genesis delegation certificates are no longer supported$",
    ):
        GenesisKeyDelegation.from_cbor(gd.to_cbor(), protocol_version=version)
    mir = MoveInstantaneousRewardsCert(MoveInstantaneousRewards(MIRPot.RESERVES, 1))
    with pytest.raises(
        DeserializeException, match="^MIR certificates are no longer supported$"
    ):
        MoveInstantaneousRewardsCert.from_cbor(mir.to_cbor(), protocol_version=version)
