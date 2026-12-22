"""Value-type behaviour of keys, hashes and identifiers (vibe-node pycardano audit, fix #12).

Haskell's ledger keeps these in maps and sets, ordered by their derived ``Ord``.
pycardano needs them hashable, and ordered the same way, so that map and set
encodings and lookups agree with Haskell.
"""

import copy
import pickle

import pytest

from pycardano.certificate import DRep, DRepCredential, DRepKind, StakeCredential
from pycardano.governance import (
    CommitteeColdCredential,
    CommitteeHotCredential,
    GovActionId,
    Voter,
    VoterType,
)
from pycardano.hash import ScriptHash, TransactionId, VerificationKeyHash
from pycardano.transaction import TransactionInput

LOW, HIGH = b"\x00" * 28, b"\xff" * 28


@pytest.mark.parametrize(
    "cls",
    [StakeCredential, CommitteeColdCredential, CommitteeHotCredential, DRepCredential],
)
def test_credentials_are_hashable_and_follow_haskell_order(cls):
    key_low = cls(VerificationKeyHash(LOW))
    key_high = cls(VerificationKeyHash(HIGH))
    script_high = cls(ScriptHash(HIGH))
    # Usable as dict keys (committee credentials used to raise TypeError).
    assert {key_low: 1}[cls(VerificationKeyHash(LOW))] == 1
    # ScriptHashObj sorts before KeyHashObj whatever the bytes (Credential.hs).
    assert sorted([key_high, key_low, script_high]) == [script_high, key_low, key_high]


def test_drep_is_hashable_and_follows_haskell_order():
    abstain = DRep(DRepKind.ALWAYS_ABSTAIN)
    no_conf = DRep(DRepKind.ALWAYS_NO_CONFIDENCE)
    key = DRep(DRepKind.VERIFICATION_KEY_HASH, VerificationKeyHash(HIGH))
    script = DRep(DRepKind.SCRIPT_HASH, ScriptHash(LOW))
    assert {abstain: 1, key: 2}[DRep(DRepKind.ALWAYS_ABSTAIN)] == 1
    # DRepKeyHash < DRepScriptHash < DRepAlwaysAbstain < DRepAlwaysNoConfidence.
    assert sorted([no_conf, abstain, script, key]) == [key, script, abstain, no_conf]


def test_voter_follows_haskell_order():
    pool = Voter(VerificationKeyHash(LOW), VoterType.STAKING_POOL)
    drep_key = Voter(VerificationKeyHash(LOW), VoterType.DREP)
    drep_script = Voter(ScriptHash(HIGH), VoterType.DREP)
    cc_key = Voter(VerificationKeyHash(HIGH), VoterType.COMMITTEE_HOT)
    # CommitteeVoter < DRepVoter < StakePoolVoter; script before key inside each.
    assert sorted([pool, drep_key, drep_script, cc_key]) == [
        cc_key,
        drep_script,
        drep_key,
        pool,
    ]


def test_gov_action_id_order():
    a = GovActionId(TransactionId(bytes(32)), 5)
    b = GovActionId(TransactionId(bytes(32)), 6)
    c = GovActionId(TransactionId(b"\x01" * 32), 0)
    assert sorted([c, b, a]) == [a, b, c]


def test_transaction_input_is_an_immutable_ordered_value():
    a = TransactionInput(TransactionId(bytes(32)), 1)
    b = TransactionInput(TransactionId(bytes(32)), 0)
    c = TransactionInput(TransactionId(b"\x01" * 32), 0)
    assert sorted([c, a, b]) == [b, a, c]
    assert a == TransactionInput(TransactionId(bytes(32)), 1)
    assert hash(a) == hash(TransactionInput(TransactionId(bytes(32)), 1))
    assert not hasattr(a, "__dict__")
    with pytest.raises(AttributeError):
        a.index = 2
    assert copy.deepcopy(a) == a
    assert pickle.loads(pickle.dumps(a)) == a
    assert TransactionInput.from_cbor(a.to_cbor()) == a


def test_hashes_are_immutable_and_ordered():
    h = VerificationKeyHash(LOW)
    with pytest.raises(AttributeError):
        h._payload = HIGH
    assert h < VerificationKeyHash(HIGH)
    assert pickle.loads(pickle.dumps(h)) == h
    assert copy.deepcopy(h) == h
