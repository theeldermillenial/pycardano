"""Records decoded as Haskell decodes them: from a definite or an indefinite array.

The stage-6 rows of ``conway_tx_decode.json`` (see ``gen_conway_tx_vectors.py``)
carry the Haskell ledger's verdict on each record of a transaction encoded definite,
indefinite and malformed. ``test_haskell_oracle_conway.py`` checks the verdicts, tx
ids and re-encodings of every row; this module checks the error texts where
pycardano writes Haskell's own, and the cases the verdicts alone do not show.

The three Haskell decoders (cardano-ledger-binary ``Decoding/Decoder.hs:644-699``,
``Decoding/Coders.hs:479-482``):

* ``decodeRecordSum`` (``Summands``) and ``decodeRecordNamed`` accept either array
  and check the size after the fields: "Size mismatch when decoding Sum <name>." or
  "... Record <name>.", and "Excess terms in array" for an indefinite array that
  goes on after the fields.
* ``decode (RecD ..)`` (below protocol version 12) checks the size before the fields
  and refuses an indefinite array: "An error occured while decoding RecD.".
"""

import json
import pathlib
from test.pycardano.test_address_error_text import read_haskell_string

import pytest

from pycardano import Transaction
from pycardano.serialization import original_cbor

VECTORS_FILE = (
    pathlib.Path(__file__).parent.parent
    / "resources"
    / "haskell"
    / "ledger_oracle"
    / "conway_tx_decode.json"
)
ROWS = {
    v["name"]: v
    for v in json.loads(VECTORS_FILE.read_text())["vectors"]
    if v["name"].startswith("s6 ")
}

_PREFIX = 'DecoderErrorDeserialiseFailure "Tx" (DeserialiseFailure '


def _decode(v):
    return Transaction.from_cbor(
        bytes.fromhex(v["cbor"]), protocol_version=v.get("protocol_version", 10)
    )


def _haskell_text(v) -> str:
    """The cborg failure text inside a refused row's error."""
    err = v["haskell_error"]
    assert err.startswith(_PREFIX) and err.endswith(")"), err
    offset, _, literal = err[len(_PREFIX) : -1].partition(" ")
    assert offset.isdigit(), err
    return read_haskell_string(literal)


def _is_record_text(text: str) -> bool:
    return (
        text.startswith("Size mismatch when decoding ")
        or text.endswith("\nError: Excess terms in array")
        or "not a valid key:." in text
    )


# Rows whose Haskell text pycardano does not write, with the reason.
TEXT_NOT_MATCHED = {
    # Haskell reads the next item of the enclosing structure as the missing field
    # (an indefinite array's break is no item); its text names that item.
    "short": "the text names the item after the array",
}


def _text_rows():
    out = []
    for name, v in ROWS.items():
        if v["haskell_ok"] or not _is_record_text(_haskell_text(v)):
            continue
        if any(name.endswith(" " + form) for form in TEXT_NOT_MATCHED):
            continue
        if "genesis delegation" in name or " mir " in name:
            continue  # not implemented (see PENDING_VERDICT)
        if name.startswith(("s6 script ref ", "s6 pool margin rational")):
            continue  # a nested decoder's text inside another; see test below
        if "(Int,(Credential " in _haskell_text(v):
            # The unknown key of a credential names its role ("(Int,(Credential
            # Staking))", say); pycardano's credential classes are not split by role.
            continue
        out.append(pytest.param(v, id=name))
    return out


TEXT_ROWS = _text_rows()


def test_text_rows_cover_every_decoder():
    texts = {_haskell_text(p.values[0]) for p in TEXT_ROWS}
    for fragment in (
        "Size mismatch when decoding Sum Credential.",
        "Size mismatch when decoding Sum DRep.",
        "Size mismatch when decoding Sum ConwayTxCert.",
        "An error occured while decoding ShelleyTxCert.\nError: Excess terms in array",
        "Size mismatch when decoding Sum StakePoolRelay.",
        "Size mismatch when decoding Sum Voter.",
        "Size mismatch when decoding Sum GovAction.",
        "Size mismatch when decoding Sum TimelockRaw.",
        "Size mismatch when decoding Sum MultiSig.",
        "Size mismatch when decoding Sum Datum.",
        "Size mismatch when decoding Record TxIn.",
        "Size mismatch when decoding Record WitVKey.",
        "Size mismatch when decoding Record BootstrapWitness.",
        "Size mismatch when decoding Record PoolMetadata.",
        "Size mismatch when decoding Record CBORGroup.",
        "Size mismatch when decoding Record Redeemer.",
        "Size mismatch when decoding Record PoolVotingThresholds.",
        "Size mismatch when decoding Record DRepVotingThresholds.",
        "Size mismatch when decoding Record RecD.",
        "An error occured while decoding RecD.\nError: Excess terms in array",
        "An error occured while decoding ConwayTxCert.\nError: Excess terms in array",
        "(Int,(ShelleyTxCert BabbageEra)) not a valid key:.\nError: 7",
        "(Int,(ConwayTxCert ConwayEra)) not a valid key:.\nError: 19",
        "(Int,(GovAction ConwayEra)) not a valid key:.\nError: 7",
        "(Int,DRep) not a valid key:.\nError: 4",
        "(Int,Voter) not a valid key:.\nError: 6",
        "(Int,(Datum ConwayEra)) not a valid key:.\nError: 2",
        "(Int,(Annotator (TimelockRaw * ConwayEra))) not a valid key:.\nError: 6",
        "(Int,(Annotator (MultiSigRaw ShelleyEra))) not a valid key:.\nError: 4",
    ):
        assert any(fragment in t for t in texts), fragment


@pytest.mark.parametrize("vector", TEXT_ROWS)
def test_record_error_text_is_haskells(vector):
    with pytest.raises(Exception) as info:
        _decode(vector)
    assert str(info.value) == _haskell_text(vector)


def test_indefinite_record_rows_exist_for_every_site():
    # Every site has its definite and its indefinite row, and Haskell takes or
    # refuses both the same way except where the record is ``RecD``.
    recd_sites = (
        "anchor in ",
        "gov action id as vote key",
        "voting procedure",
        "proposal procedure",
        "constitution",
        "previous gov action id",
        "prices",
        "max tx ex units",
        "ex units in redeemer",
        "value in ",
        "value at mary",
        "shelley-ma aux data",
        "review babbage update",
    )
    sites = {n[: -len(" def")] for n in ROWS if n.endswith(" def")}
    assert len(sites) > 80
    for site in sites:
        definite, indefinite = ROWS[site + " def"], ROWS[site + " indef"]
        if any(site[len("s6 ") :].startswith(r) for r in recd_sites):
            assert definite["haskell_ok"] and not indefinite["haskell_ok"], site
            assert "RecD" in _haskell_text(indefinite), site
        elif "conway cert" in site or "genesis delegation" in site or " mir " in site:
            continue
        elif site == "s6 redeemer value":
            # The map value is a plain pair (``decCBOR @(Data, ExUnits)``), which
            # cborg's tuple decoder takes from a definite array only.
            assert definite["haskell_ok"] and not indefinite["haskell_ok"]
            assert _haskell_text(indefinite) == "expected list len"
        else:
            assert definite["haskell_ok"] == indefinite["haskell_ok"], site


def test_whole_transaction_of_indefinite_records():
    v = ROWS["s6 whole tx of indefinite records"]
    assert v["haskell_ok"]
    raw = bytes.fromhex(v["cbor"])
    tx = _decode(v)
    assert str(tx.id) == v["haskell_txid"]
    assert tx.to_cbor() == raw
    body = tx.transaction_body
    assert len(body.certificates) == 6
    assert len(body.voting_procedures) == 2
    assert len(body.proposal_procedures) == 3
    # The parts keep the bytes they came in, indefinite arrays and all.
    assert b"\x9f" in original_cbor(body)
    assert b"\x9f" in original_cbor(tx.transaction_witness_set)


@pytest.mark.parametrize(
    "name",
    [
        "s6 same native script definite and indefinite",
        "s6 same datum definite and indefinite",
    ],
)
def test_same_value_other_bytes_is_another_element(name):
    # ``TxDats`` and the native scripts of a witness set are keyed by a hash of each
    # element's original bytes, so the two encodings are two elements.
    v = ROWS[name]
    tx = _decode(v)
    ws = tx.transaction_witness_set
    elements = ws.native_scripts if "script" in name else ws.plutus_data
    assert len(list(elements)) == 2
    assert len({original_cbor(e) for e in elements}) == 2
    assert tx.to_cbor() == bytes.fromhex(v["cbor"])


def test_same_certificate_twice_is_refused_in_conway_and_kept_in_babbage():
    conway = ROWS["s6 same cert definite and indefinite"]
    babbage = ROWS["s6 same cert definite and indefinite at babbage"]
    assert not conway["haskell_ok"] and babbage["haskell_ok"]
    with pytest.raises(Exception) as info:
        _decode(conway)
    # pycardano names the field the set is in.
    assert str(info.value).endswith(": " + _haskell_text(conway))
    assert len(_decode(babbage).transaction_body.certificates) == 2


# The rows of the stage-6 review (``_stage6_review_vectors``), refused ones whose
# Haskell text pycardano does not write, with the reason. The verdicts agree.
REVIEW_TEXT_NOT_MATCHED = {
    "s6 review redeemer map ex units null": "the map value's own union error",
    "s6 review redeemer map repeated key, first ex units null": "the same",
    "mint repeated": "pycardano names the Int64 domain of a mint quantity",
    "output repeated": "pycardano names the Word64 domain of an asset quantity",
    "update epoch null": "pycardano names the Word64 domain of an EpochNo",
}

REVIEW_ROWS = [
    pytest.param(v, id=name)
    for name, v in ROWS.items()
    if name.startswith("s6 review ")
    and not v["haskell_ok"]
    and not any(k in name for k in REVIEW_TEXT_NOT_MATCHED)
]


def test_review_rows_cover_legacy_outputs_of_every_era():
    texts = {_haskell_text(p.values[0]) for p in REVIEW_ROWS}
    for fragment in (
        # ``decodeRecordNamed "ShelleyTxOut" (const 2)``, below version 5.
        "Size mismatch when decoding Record ShelleyTxOut.\nExpected 3, but found 2.",
        "An error occured while decoding ShelleyTxOut.\nError: Excess terms in array",
        # ``AlonzoTxOut`` (versions 5 and 6) and Babbage's ``oldTxOut``.
        "An error occured while decoding txout.\nError: wrong number of terms in txout",
        "An error occured while decoding txout.\nError: Excess terms in txout",
        "An error occured while decoding TxOut.\nError: Wrong number of terms in TxOut",
        "An error occured while decoding TxOut.\nError: Excess terms in TxOut",
        # A null datum hash, a null ``ExUnits`` and the Shelley ``Update`` (``RecD``).
        "expected bytes",
        "expected list len or indef",
        "An error occured while decoding RecD.\nError: Excess terms in array",
        # The dropped entry of a repeated redeemer key decodes too.
        "expected list of length 2",
        "expected list len",
    ):
        assert fragment in texts, fragment


@pytest.mark.parametrize("vector", REVIEW_ROWS)
def test_review_row_error_text_is_haskells(vector):
    with pytest.raises(Exception) as info:
        _decode(vector)
    assert str(info.value) == _haskell_text(vector)


@pytest.mark.parametrize(
    "name",
    [
        "s6 review redeemer map repeated key, first short value",
        "s6 review mint repeated policy, first quantity 2^63 at babbage",
        "s6 review output repeated policy, first quantity -1 at mary",
    ],
)
def test_dropped_entry_of_a_repeated_key_still_decodes(name):
    # Haskell decodes every pair of a map before ``Map.fromList`` keeps the last
    # entry of a key, so a malformed entry that a later one replaces is an error.
    v = ROWS[name]
    assert not v["haskell_ok"]
    with pytest.raises(Exception):
        _decode(v)
