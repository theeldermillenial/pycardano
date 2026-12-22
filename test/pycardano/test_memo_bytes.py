"""Original bytes (Haskell ``MemoBytes``, audit fix 1) and protocol versions (fix 13).

Haskell keeps the bytes a transaction body, witness set, redeemers, datum, native
script and auxiliary data were decoded from, and hashes and re-serializes them
(cardano-ledger-core ``MemoBytes/Internal.hs:112-116,167-168``). These tests check
that pycardano does the same while a decoded value is unchanged, and that a changed
value is encoded from its fields again, as Haskell's ``mkMemoized`` does.
"""

import copy
import pickle
from hashlib import blake2b

import pytest
from cbor2 import CBORTag

import pycardano.serialization as serialization
from pycardano import (
    Transaction,
    TransactionBody,
    TransactionOutput,
    TransactionWitnessSet,
    VerificationKeyWitness,
)
from pycardano._strict import decode_context, decoding_protocol_version
from pycardano.exception import DeserializeException
from pycardano.key import VerificationKey
from pycardano.metadata import AuxiliaryData
from pycardano.nativescript import NativeScript
from pycardano.plutus import RawPlutusData, Redeemer, RedeemerMap, datum_hash
from pycardano.serialization import CBORSpans, MemoList, dumps, original_cbor

TXID = bytes(range(32))
ADDR = bytes([0x61]) + bytes([0xAB]) * 28
VKEY = bytes([7]) * 32
SIG = bytes([9]) * 64

# {0: #6.258([[txid, 0]]), 1: [[addr, 2000000]], 2: 200 as a 4-byte uint}
BODY_NONMIN = (
    bytes.fromhex("a300d901028182" + "5820")
    + TXID
    + bytes.fromhex("00018182581d")
    + ADDR
    + bytes.fromhex("1a001e8480021a000000c8")
)
# {0: #6.258([[vkey, sig]]), 4: [Constr 0 [1 as a 4-byte uint]], 5: [[0, 0, 42, [1, 1]]]}
WITS_NONMIN = (
    bytes.fromhex("a300d9010281825820")
    + VKEY
    + bytes.fromhex("5840")
    + SIG
    + bytes.fromhex("0481d879811a00000001")
    + bytes.fromhex("058184000018" + "2a" + "820101")
)
TX_NONMIN = b"\x84" + BODY_NONMIN + WITS_NONMIN + b"\xf5\xf6"


def h256(b: bytes) -> str:
    return blake2b(b, digest_size=32).hexdigest()


def test_tx_id_is_hash_of_original_body_bytes():
    tx = Transaction.from_cbor(TX_NONMIN)
    body = tx.transaction_body
    assert body.original_cbor == BODY_NONMIN
    assert str(tx.id) == h256(BODY_NONMIN)
    # pycardano's own encoding of the same body is shorter (fee 200 in one byte).
    assert len(dumps(body.to_primitive())) < len(BODY_NONMIN)
    assert tx.to_cbor() == TX_NONMIN


def test_changed_body_is_encoded_again_and_unchanged_again_is_original():
    body = TransactionBody.from_cbor(BODY_NONMIN)
    body.fee = 300
    changed = body.to_cbor()
    assert changed != BODY_NONMIN
    assert TransactionBody.from_cbor(changed).fee == 300
    assert str(body.id) == h256(changed)
    body.fee = 200
    assert body.to_cbor() == BODY_NONMIN


def test_nested_change_is_seen():
    body = TransactionBody.from_cbor(BODY_NONMIN)
    body.outputs.append(TransactionOutput.from_cbor(body.outputs[0].to_cbor()))
    assert len(TransactionBody.from_cbor(body.to_cbor()).outputs) == 2
    body.outputs.pop()
    assert body.to_cbor() == BODY_NONMIN


def test_adding_a_witness_to_a_decoded_tx():
    tx = Transaction.from_cbor(TX_NONMIN)
    extra = VerificationKeyWitness(VerificationKey(bytes([8]) * 32), bytes([1]) * 64)
    tx.transaction_witness_set.vkey_witnesses.append(extra)
    out = Transaction.from_cbor(tx.to_cbor())
    assert len(out.transaction_witness_set.vkey_witnesses) == 2
    # The body is untouched, so its bytes and the tx id are too.
    assert out.transaction_body.original_cbor == BODY_NONMIN
    assert out.id == tx.id


def test_witness_parts_keep_original_bytes():
    wits = TransactionWitnessSet.from_cbor(WITS_NONMIN)
    assert wits.to_cbor() == WITS_NONMIN
    datum = wits.plutus_data[0]
    assert isinstance(datum, RawPlutusData)
    assert datum.original_cbor == bytes.fromhex("d879811a00000001")
    assert str(datum_hash(datum)) == h256(bytes.fromhex("d879811a00000001"))
    assert type(wits.plutus_data) is MemoList
    assert dumps(wits.plutus_data) == bytes.fromhex("81d879811a00000001")
    assert type(wits.redeemer) is MemoList
    assert dumps(wits.redeemer) == bytes.fromhex("8184000018" + "2a" + "820101")


def test_changed_redeemer_changes_redeemers_and_witness_set():
    wits = TransactionWitnessSet.from_cbor(WITS_NONMIN)
    redeemer: Redeemer = wits.redeemer[0]
    redeemer.ex_units.mem = 5
    assert dumps(wits.redeemer) == bytes.fromhex("8184000018" + "2a" + "820501")
    assert wits.to_cbor() != WITS_NONMIN
    assert TransactionWitnessSet.from_cbor(wits.to_cbor()).redeemer[0].ex_units.mem == 5


def test_changed_datum_hash_follows_the_value():
    datum = RawPlutusData.from_cbor(bytes.fromhex("d879811a00000001"))
    assert str(datum_hash(datum)) == h256(bytes.fromhex("d879811a00000001"))
    datum.data.value[0] = 2
    # Changed, the datum hashes as pycardano encodes it from its value.
    assert str(datum_hash(datum)) == str(datum_hash(RawPlutusData(CBORTag(121, [2]))))


def test_native_script_hash_over_original_bytes():
    raw = bytes.fromhex("82041a0000000a")  # InvalidBefore 10, 4-byte int
    script = NativeScript.from_cbor(raw)
    assert script.original_cbor == raw
    assert str(script.hash()) == blake2b(b"\x00" + raw, digest_size=28).hexdigest()
    assert script.to_dict() == {"type": "after", "slot": 10}


def test_redeemer_map_and_auxiliary_data_keep_original_bytes():
    raw = bytes.fromhex("a1820000821a0000002a820101")
    redeemers = RedeemerMap.from_cbor(raw)
    assert redeemers.to_cbor() == raw
    aux_raw = bytes.fromhex("a11902d1a1616b1a00000001")
    aux = AuxiliaryData.from_cbor(aux_raw)
    assert aux.to_cbor() == aux_raw
    assert str(aux.hash()) == h256(aux_raw)


def test_copies_and_pickles_keep_original_bytes():
    tx = Transaction.from_cbor(TX_NONMIN)
    assert copy.deepcopy(tx).to_cbor() == TX_NONMIN
    assert copy.copy(tx).to_cbor() == TX_NONMIN
    # (Decoded Plutus data holds cbor2 tags, which cbor2 cannot pickle, and a
    # ``Value`` does not unpickle on this branch either, so pickle a script.)
    raw = bytes.fromhex("82041a0000000a")
    script = pickle.loads(pickle.dumps(NativeScript.from_cbor(raw)))
    assert script.original_cbor == raw
    assert script.to_cbor() == raw


def test_built_values_have_no_original_bytes():
    body = TransactionBody.from_cbor(BODY_NONMIN)
    built = TransactionBody(body.inputs, body.outputs, body.fee)
    assert built.original_cbor is None
    assert original_cbor(built.fee) is None
    assert built.to_cbor() != BODY_NONMIN
    assert "_cbor_memo" not in repr(body)


def test_to_primitive_is_structural():
    # Only an encode writes original bytes; to_primitive stays the plain structure.
    tx = Transaction.from_cbor(TX_NONMIN)
    primitive = tx.to_primitive()
    assert isinstance(primitive[0], dict)
    assert primitive[0][2] == 200


def test_spans_without_the_token_reader(monkeypatch):
    data = TX_NONMIN
    with_reader = CBORSpans(data)
    monkeypatch.setattr(serialization, "_TokenReader", None)
    without = CBORSpans(data)
    assert without._reader is None
    assert with_reader.items(0) == without.items(0)
    body_start = with_reader.items(0)[0][0]
    assert with_reader.entries(body_start) == without.entries(body_start)
    tx = Transaction.from_cbor(TX_NONMIN)
    assert tx.to_cbor() == TX_NONMIN
    assert str(tx.id) == h256(BODY_NONMIN)


def test_protocol_version_argument():
    assert decoding_protocol_version() == 9
    for bad in (1, 12, "9", None.__class__):
        with pytest.raises(ValueError):
            Transaction.from_cbor(TX_NONMIN, protocol_version=bad)
    with decode_context(7):
        assert decoding_protocol_version() == 7
        with decode_context():
            assert decoding_protocol_version() == 7
    assert decoding_protocol_version() == 9


def test_version_gates():
    # Babbage (version 7): the 258 tag is not allowed, a zero quantity is pruned.
    with pytest.raises(DeserializeException, match="tag 258"):
        TransactionBody.from_cbor(BODY_NONMIN, protocol_version=7)
    zero = bytes.fromhex("82581d") + ADDR + bytes.fromhex("821a001e8480a1581c")
    zero += bytes([0xCD]) * 28 + bytes.fromhex("a1416100")
    with pytest.raises(DeserializeException, match="zeros"):
        TransactionOutput.from_cbor(zero)
    pruned = TransactionOutput.from_cbor(zero, protocol_version=7)
    assert not pruned.amount.multi_asset
    # The original bytes are kept, so the pruned output still encodes as it came.
    assert pruned.to_cbor() == zero


def test_output_map_form_is_kept():
    raw = bytes.fromhex("a200581d") + ADDR + bytes.fromhex("011a001e8480")
    out = TransactionOutput.from_cbor(raw)
    assert out.post_alonzo
    # Encoded from its fields again (no original bytes), it is still a map.
    out._cbor_memo = None
    assert out.to_cbor() == raw
