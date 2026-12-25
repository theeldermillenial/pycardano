"""Lean, immutable hashes, credentials, transaction inputs and governance ids.

The hashes are ``bytes`` subclasses with no instance dict. The containers held by the
million in a ledger state (credentials, transaction inputs, DReps, governance action
ids, voters) keep their hash as exact ``bytes`` and hand out typed hashes. Equality,
hashing and ordering follow the Haskell ledger (cardano-ledger-core 8af7a3a9):

* ``KeyHash``/``ScriptHash`` are newtypes over the hash bytes, ordered by the bytes.
* ``data Credential kr = ScriptHashObj !ScriptHash | KeyHashObj !(KeyHash kr)``
  deriving ``Eq, Ord`` (``Credential.hs:98-101``): constructor first, so every script
  credential sorts before every key credential. The role is a phantom type.
* ``data TxIn = TxIn !TxId !TxIx`` deriving ``Ord`` (``TxIn.hs:65-71``).
* ``data DRep = DRepKeyHash | DRepScriptHash | DRepAlwaysAbstain |
  DRepAlwaysNoConfidence`` deriving ``Ord`` (``DRep.hs:67-72``).
* ``GovActionId !TxId !GovActionIx`` and ``data Voter = CommitteeVoter (Credential ..)
  | DRepVoter (Credential ..) | StakePoolVoter (KeyHash ..)`` deriving ``Ord`` (Conway
  ``Governance/Procedures.hs``).

The property checks draw from a seeded ``random.Random``, so every run sees the same
values.
"""

import copy
import gc
import pickle
import random
from itertools import product

import pytest

from pycardano import hash as hash_module
from pycardano.certificate import (
    Anchor,
    AuthCommitteeHotCertificate,
    DRep,
    DRepCredential,
    DRepKind,
    GovernanceCredential,
    IdFormat,
    StakeCredential,
    VoteDelegation,
)
from pycardano.cip.cip67 import CIP67TokenName
from pycardano.cip.cip68 import CIP68ReferenceNFTName
from pycardano.exception import DeserializeException
from pycardano.governance import (
    CommitteeColdCredential,
    CommitteeColdCredentialEpochMap,
    CommitteeHotCredential,
    GovActionId,
    Voter,
    VoterType,
)
from pycardano.hash import (
    AnchorDataHash,
    AuxiliaryDataHash,
    ConstrainedBytes,
    DatumHash,
    PolicyHash,
    PolicyId,
    PoolKeyHash,
    PoolMetadataHash,
    RewardAccountHash,
    ScriptDataHash,
    ScriptHash,
    TransactionId,
    VerificationKeyHash,
    VrfKeyHash,
)
from pycardano.serialization import IndefiniteByteString
from pycardano.transaction import AssetName, TransactionInput

SEED = 20261224

HASH_TYPES = [
    (VerificationKeyHash, 28),
    (ScriptHash, 28),
    (PolicyHash, 28),
    (PolicyId, 28),
    (ScriptDataHash, 32),
    (TransactionId, 32),
    (DatumHash, 32),
    (AuxiliaryDataHash, 32),
    (PoolKeyHash, 28),
    (PoolMetadataHash, 32),
    (VrfKeyHash, 32),
    (RewardAccountHash, 29),
    (AnchorDataHash, 32),
    (AssetName, 5),
]


def _all_subclasses(cls):
    for sub in cls.__subclasses__():
        yield sub
        yield from _all_subclasses(sub)


def _rng():
    return random.Random(SEED)


def _hashes(rng, n, size=28):
    # A small alphabet makes shared prefixes and equal values common.
    return [
        bytes(rng.choice(b"\x00\x01\xfe\xff") for _ in range(size)) for _ in range(n)
    ]


# -- The hashes ---------------------------------------------------------------------


def test_no_constrained_bytes_class_has_an_instance_dict():
    import pycardano.cip.cip68  # noqa: F401
    import pycardano.cip.cip102  # noqa: F401 - registers its subclasses

    classes = [ConstrainedBytes] + [
        c
        for c in _all_subclasses(ConstrainedBytes)
        if c.__module__.startswith("pycardano")
    ]
    assert len(classes) > 20
    for cls in classes:
        assert cls.__dictoffset__ == 0, cls
        assert "__dict__" not in dir(cls), cls


@pytest.mark.parametrize(
    "cls,size", HASH_TYPES, ids=lambda x: getattr(x, "__name__", x)
)
def test_hash_is_its_bytes(cls, size):
    raw = bytes(range(size))
    h = cls(raw)
    assert isinstance(h, bytes)
    assert h == raw and raw == h
    assert hash(h) == hash(raw)
    assert {raw: 1}[h] == 1
    assert {h: 1}[raw] == 1
    assert h in {raw} and raw in {h}
    assert type(h.payload) is bytes and h.payload == raw
    assert type(h.to_primitive()) is bytes and h.to_primitive() == raw
    assert type(bytes(h)) is bytes
    assert h.to_cbor() == cls(raw).to_cbor()
    assert type(cls.from_cbor(h.to_cbor())) is cls
    assert cls.from_cbor(h.to_cbor()) == h


@pytest.mark.parametrize(
    "cls,size", HASH_TYPES, ids=lambda x: getattr(x, "__name__", x)
)
def test_hash_is_immutable_and_copies_are_itself(cls, size):
    h = cls(bytes(size))
    with pytest.raises(AttributeError):
        h.payload = b"x"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        h.anything = 1  # type: ignore[attr-defined]
    assert copy.copy(h) is h
    assert copy.deepcopy(h) is h
    p = pickle.loads(pickle.dumps(h))
    assert type(p) is cls and p == h


def test_hash_text_forms_are_unchanged():
    h = VerificationKeyHash(bytes(range(28)))
    assert str(h) == bytes(range(28)).hex()
    assert repr(h) == f"VerificationKeyHash(hex='{bytes(range(28)).hex()}')"
    assert repr(AssetName(b"ab")) == "AssetName(b'ab')"
    assert f"{h}" == str(h)


def test_hash_ordering_is_bytes_ordering():
    rng = _rng()
    raws = _hashes(rng, 300)
    hashes = [VerificationKeyHash(r) for r in raws]
    assert sorted(hashes) == sorted(raws)
    # A hash and raw bytes order against each other, as bytes.
    mixed = hashes[:150] + raws[150:]
    assert [bytes(x) for x in sorted(mixed)] == sorted(raws)


def test_hash_size_and_type_are_checked():
    with pytest.raises(Exception, match="Invalid byte size"):
        VerificationKeyHash(bytes(27))
    with pytest.raises(Exception, match="Invalid byte size"):
        TransactionId(bytes(33))
    with pytest.raises(TypeError):
        VerificationKeyHash("00" * 28)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        AssetName("abc")  # type: ignore[arg-type]
    # A hex string is a Python convenience of from_primitive, never of CBOR.
    assert VerificationKeyHash.from_primitive("00" * 28) == bytes(28)
    with pytest.raises(DeserializeException):
        VerificationKeyHash.from_cbor(b"\x78\x38" + b"0" * 56)


def test_different_hash_types_with_the_same_bytes_are_equal():
    # Haskell never compares a KeyHash with a ScriptHash (they are different types);
    # as bytes they are equal, as they were before. Credentials carry the kind.
    raw = bytes(range(28))
    assert VerificationKeyHash(raw) == ScriptHash(raw)


def test_token_name_subclasses_keep_validating():
    name = bytes.fromhex("000643b0617273656372797074")
    for value in (name, name.hex(), AssetName(name)):
        token = CIP67TokenName(value)
        assert token == name and token.label == 100
        assert type(token) is CIP67TokenName
    assert CIP68ReferenceNFTName(name) == name
    with pytest.raises(Exception):
        CIP68ReferenceNFTName(bytes.fromhex("000de1404d794e4654"))


# -- Credentials --------------------------------------------------------------------


def _credential(code, raw, cls=StakeCredential):
    return cls(VerificationKeyHash(raw) if code == 0 else ScriptHash(raw))


def _haskell_credential_key(code, raw):
    # ScriptHashObj is the first constructor, KeyHashObj the second.
    return (0 if code == 1 else 1, raw)


def test_credential_eq_ord_hash_follow_haskell():
    rng = _rng()
    raws = _hashes(rng, 40)
    pairs = [(rng.randrange(2), rng.choice(raws)) for _ in range(120)]
    creds = [_credential(c, r) for c, r in pairs]
    keys = [_haskell_credential_key(c, r) for c, r in pairs]

    order = sorted(range(len(creds)), key=lambda i: keys[i])
    assert [keys[i] for i in order] == sorted(keys)
    assert sorted(creds) == [creds[i] for i in order]

    for (a, ka), (b, kb) in product(list(zip(creds, keys))[:60], repeat=2):
        assert (a == b) == (ka == kb)
        assert (a != b) == (ka != kb)
        assert (a < b) == (ka < kb)
        assert (a <= b) == (ka <= kb)
        assert (a > b) == (ka > kb)
        assert (a >= b) == (ka >= kb)
        if a == b:
            assert hash(a) == hash(b)


def test_key_and_script_credentials_with_the_same_bytes_differ():
    raw = bytes(range(28))
    key, script = _credential(0, raw), _credential(1, raw)
    assert key != script
    assert len({key, script}) == 2
    assert script < key
    assert key.to_cbor() == bytes.fromhex("8200581c") + raw
    assert script.to_cbor() == bytes.fromhex("8201581c") + raw
    # A credential is not a hash: it never equals bare bytes.
    assert key != raw and key != VerificationKeyHash(raw)
    for cls in (DRepCredential, CommitteeColdCredential, CommitteeHotCredential):
        assert _credential(0, raw, cls) != _credential(1, raw, cls)


def test_credential_roles_compare_by_value():
    # Haskell's key role is a phantom type (coerceKeyRole changes it without
    # touching the value), so a credential is the same value in every role.
    raw = bytes(range(28))
    for code in (0, 1):
        values = [
            _credential(code, raw, cls)
            for cls in (
                StakeCredential,
                DRepCredential,
                CommitteeColdCredential,
                CommitteeHotCredential,
            )
        ]
        for a, b in product(values, repeat=2):
            assert a == b and hash(a) == hash(b) and not a < b
        assert len(set(values)) == 1


def test_committee_certificate_finds_its_committee_entry():
    # A decoded AuthCommitteeHotCertificate carries StakeCredential fields, while
    # the committee map is keyed by CommitteeColdCredential.
    cold, hot = bytes(range(28)), bytes(range(1, 29))
    cert = AuthCommitteeHotCertificate(
        StakeCredential(VerificationKeyHash(cold)), StakeCredential(ScriptHash(hot))
    )
    decoded = AuthCommitteeHotCertificate.from_cbor(cert.to_cbor())
    assert decoded == cert
    committee = CommitteeColdCredentialEpochMap(
        {CommitteeColdCredential(VerificationKeyHash(cold)): 100}
    )
    assert committee[decoded.committee_cold_credential] == 100
    hot_keys = {CommitteeHotCredential(ScriptHash(hot)): "hot"}
    assert hot_keys[decoded.committee_hot_credential] == "hot"
    # A key credential with those bytes is someone else.
    assert StakeCredential(ScriptHash(cold)) not in committee


def test_drep_registration_credential_finds_a_stake_keyed_entry():
    raw = bytes(range(28))
    dreps = {DRepCredential(ScriptHash(raw)): "state"}
    assert dreps[StakeCredential(ScriptHash(raw))] == "state"
    assert StakeCredential(VerificationKeyHash(raw)) not in dreps


def test_credential_typed_view_and_construction():
    raw = bytes(range(28))
    key = StakeCredential(VerificationKeyHash(raw))
    assert type(key.credential) is VerificationKeyHash and key.credential == raw
    script = StakeCredential(ScriptHash(raw))
    assert type(script.credential) is ScriptHash
    # A pool key hash is a key hash; a policy id is a script hash.
    assert StakeCredential(PoolKeyHash(raw)) == key
    assert StakeCredential(PolicyId(raw)) == script
    # Raw bytes name neither constructor: taking them as a script hash would build a
    # credential that never equals the key credential meant, so they are refused.
    for value in (raw, bytes(27), raw.hex(), None, TransactionId(bytes(32))):
        with pytest.raises(TypeError):
            StakeCredential(value)
        with pytest.raises(TypeError):
            DRepCredential(value)
    assert StakeCredential(credential=VerificationKeyHash(raw)) == key


def test_credential_is_immutable():
    raw = bytes(range(28))
    cred = StakeCredential(VerificationKeyHash(raw))
    for name, value in (
        ("credential", ScriptHash(raw)),
        ("_CODE", 1),
        ("_raw", bytes(28)),
        ("other", 1),
    ):
        with pytest.raises(AttributeError):
            setattr(cred, name, value)
    with pytest.raises(AttributeError):
        del cred._raw
    assert cred.to_cbor() == bytes.fromhex("8200581c") + raw


def test_governance_credential_id_format_is_presentation_only():
    raw = bytes(range(28))
    a = DRepCredential(VerificationKeyHash(raw))
    b = DRepCredential(VerificationKeyHash(raw))
    b.id_format = IdFormat.CIP105
    assert a == b and hash(a) == hash(b)
    assert a.to_cbor() == b.to_cbor()
    assert a.encode() != b.encode()
    assert DRepCredential.decode(a.encode()) == a
    assert DRepCredential.decode(b.encode()) == b
    with pytest.raises(AttributeError):
        a.credential = ScriptHash(raw)  # type: ignore[misc]
    assert DRepCredential.governance_key_type.name == "DREP"
    assert CommitteeColdCredential.governance_key_type.name == "CC_COLD"
    assert CommitteeHotCredential.governance_key_type.name == "CC_HOT"


@pytest.mark.parametrize(
    "cls",
    [StakeCredential, DRepCredential, CommitteeColdCredential, CommitteeHotCredential],
)
@pytest.mark.parametrize("code", [0, 1])
def test_credential_cbor_pickle_copy_round_trip(cls, code):
    raw = bytes(range(28))
    cred = _credential(code, raw, cls)
    cbor = cred.to_cbor()
    assert cbor == bytes([0x82, code, 0x58, 0x1C]) + raw
    decoded = cls.from_cbor(cbor)
    assert type(decoded) is cls and decoded == cred
    assert decoded.to_cbor() == cbor
    assert type(decoded.credential) is type(cred.credential)
    for other in (
        pickle.loads(pickle.dumps(cred)),
        copy.copy(cred),
        copy.deepcopy(cred),
    ):
        assert type(other) is cls and other == cred and other.to_cbor() == cbor
    if issubclass(cls, GovernanceCredential):
        cred.id_format = IdFormat.CIP105
        assert pickle.loads(pickle.dumps(cred)).id_format is IdFormat.CIP105
        clone = copy.copy(cred)
        assert clone is not cred and clone.id_format is IdFormat.CIP105
    else:
        assert copy.copy(cred) is cred


def test_credential_decode_checks():
    raw = bytes(range(28))
    for bad in (
        [0],
        [0, raw, 1],
        [2, raw],
        [True, raw],
        [0, bytes(27)],
        [1, bytes(29)],
    ):
        with pytest.raises(DeserializeException):
            StakeCredential.from_primitive(bad)
    # A hex string is a Python convenience; in CBOR the hash is a byte string.
    assert StakeCredential.from_primitive([0, raw.hex()]) == StakeCredential(
        VerificationKeyHash(raw)
    )
    with pytest.raises(DeserializeException):
        StakeCredential.from_cbor(bytes.fromhex("8200783800") + b"0" * 55)
    # The decode fast path and the checked path build the same value.
    assert StakeCredential.from_primitive([0, raw]) == StakeCredential.from_primitive(
        (0, VerificationKeyHash(raw))
    )


def test_credential_repr():
    raw = bytes(range(28))
    text = repr(StakeCredential(VerificationKeyHash(raw)))
    assert "'_CODE': 0" in text and raw.hex() in text
    assert repr(DRepCredential(VerificationKeyHash(raw))).startswith("drep1")


# -- Transaction inputs -------------------------------------------------------------


def test_transaction_input_eq_ord_hash_follow_haskell():
    rng = _rng()
    txids = _hashes(rng, 30, 32)
    pairs = [
        (rng.choice(txids), rng.choice((0, 1, 2, 255, 256, 65535))) for _ in range(150)
    ]
    txins = [TransactionInput(TransactionId(t), i) for t, i in pairs]
    assert [(x.transaction_id.payload, x.index) for x in sorted(txins)] == sorted(pairs)
    for (a, ka), (b, kb) in product(list(zip(txins, pairs))[:60], repeat=2):
        assert (a == b) == (ka == kb)
        assert (a < b) == (ka < kb)
        assert (a >= b) == (ka >= kb)
        if a == b:
            assert hash(a) == hash(b)


def test_transaction_input_is_immutable_and_round_trips():
    txid = bytes(range(32))
    txin = TransactionInput(TransactionId(txid), 3)
    for name in ("transaction_id", "index", "_txid", "other"):
        with pytest.raises(AttributeError):
            setattr(txin, name, 1)
    cbor = txin.to_cbor()
    assert cbor == bytes.fromhex("825820") + txid + b"\x03"
    decoded = TransactionInput.from_cbor(cbor)
    assert decoded == txin and decoded.to_cbor() == cbor
    assert type(decoded.transaction_id) is TransactionId
    assert decoded.transaction_id == txid
    for other in (
        pickle.loads(pickle.dumps(txin)),
        copy.copy(txin),
        copy.deepcopy(txin),
    ):
        assert other == txin
    assert copy.copy(txin) is txin
    assert repr(txin) == f"TransactionInput({txid.hex()}#3)"
    # Raw transaction id bytes are accepted and size-checked.
    assert TransactionInput(txid, 3) == txin
    with pytest.raises(Exception, match="Invalid byte size"):
        TransactionInput(bytes(31), 3)


def test_transaction_input_decode_checks():
    txid = bytes(range(32))
    for bad in ([txid], [txid, 0, 0], [bytes(31), 0], [txid.hex()[:-2], 0]):
        with pytest.raises(DeserializeException):
            TransactionInput.from_primitive(bad)
    # TxIx is a Word16 on the CBOR decode path ("expected word16").
    head = bytes.fromhex("825820") + txid
    for index in (bytes.fromhex("1a00010000"), b"\x20", b"\xf5"):
        with pytest.raises(DeserializeException):
            TransactionInput.from_cbor(head + index)
    # A text string is not a transaction id in CBOR.
    with pytest.raises(DeserializeException):
        TransactionInput.from_cbor(
            bytes.fromhex("827840") + txid.hex().encode() + b"\x00"
        )


# -- DReps --------------------------------------------------------------------------


def _drep(kind, raw=None):
    if kind is DRepKind.VERIFICATION_KEY_HASH:
        return DRep(kind, VerificationKeyHash(raw))
    if kind is DRepKind.SCRIPT_HASH:
        return DRep(kind, ScriptHash(raw))
    return DRep(kind)


def test_drep_eq_ord_hash_follow_haskell():
    rng = _rng()
    raws = _hashes(rng, 20)
    rows = []
    for _ in range(120):
        kind = rng.choice(list(DRepKind))
        raw = rng.choice(raws) if kind.value < 2 else None
        rows.append((kind, raw))
    dreps = [_drep(k, r) for k, r in rows]
    keys = [(k.value, r or b"") for k, r in rows]
    assert [(d.kind.value, d._raw or b"") for d in sorted(dreps)] == sorted(keys)
    for (a, ka), (b, kb) in product(list(zip(dreps, keys))[:60], repeat=2):
        assert (a == b) == (ka == kb)
        assert (a < b) == (ka < kb)
        if a == b:
            assert hash(a) == hash(b)


@pytest.mark.parametrize("kind", list(DRepKind))
def test_drep_round_trips_and_is_immutable(kind):
    raw = bytes(range(28))
    drep = _drep(kind, raw)
    cbor = drep.to_cbor()
    if kind.value < 2:
        assert cbor == bytes([0x82, kind.value, 0x58, 0x1C]) + raw
    else:
        assert cbor == bytes([0x81, kind.value])
    decoded = DRep.from_cbor(cbor)
    assert decoded == drep and decoded.to_cbor() == cbor
    assert decoded.kind is kind
    for other in (
        pickle.loads(pickle.dumps(drep)),
        copy.copy(drep),
        copy.deepcopy(drep),
    ):
        assert other == drep and other.to_cbor() == cbor
    for name in ("kind", "credential", "_raw", "_meta"):
        with pytest.raises(AttributeError):
            setattr(drep, name, None)
    drep.id_format = IdFormat.CIP105
    assert drep.id_format is IdFormat.CIP105 and drep.kind is kind
    assert drep == decoded and drep.to_cbor() == cbor


def test_drep_key_and_script_with_the_same_bytes_differ():
    raw = bytes(range(28))
    key = DRep(DRepKind.VERIFICATION_KEY_HASH, VerificationKeyHash(raw))
    script = DRep(DRepKind.SCRIPT_HASH, ScriptHash(raw))
    assert key != script and len({key, script}) == 2 and key < script
    assert type(key.credential) is VerificationKeyHash
    assert type(script.credential) is ScriptHash
    assert DRep(DRepKind.ALWAYS_ABSTAIN).credential is None


def test_vote_delegation_target_finds_its_drep():
    raw = bytes(range(28))
    cert = VoteDelegation(
        StakeCredential(VerificationKeyHash(bytes(28))),
        DRep(DRepKind.SCRIPT_HASH, ScriptHash(raw)),
    )
    decoded = VoteDelegation.from_cbor(cert.to_cbor())
    assert {DRep(DRepKind.SCRIPT_HASH, ScriptHash(raw)): "state"}[
        decoded.drep
    ] == "state"
    assert decoded.drep.encode() == cert.drep.encode()


# -- Governance action ids, voters and anchors --------------------------------------


def test_gov_action_id_eq_ord_and_round_trip():
    rng = _rng()
    txids = _hashes(rng, 20, 32)
    pairs = [(rng.choice(txids), rng.randrange(3)) for _ in range(80)]
    ids = [GovActionId(TransactionId(t), i) for t, i in pairs]
    assert [
        (g.transaction_id.payload, g.gov_action_index) for g in sorted(ids)
    ] == sorted(pairs)
    g = ids[0]
    cbor = g.to_cbor()
    assert cbor == bytes.fromhex("825820") + pairs[0][0] + bytes([pairs[0][1]])
    decoded = GovActionId.from_cbor(cbor)
    assert decoded == g and hash(decoded) == hash(g) and decoded.to_cbor() == cbor
    assert type(decoded.transaction_id) is TransactionId
    assert GovActionId.decode(g.encode()) == g
    for other in (pickle.loads(pickle.dumps(g)), copy.copy(g), copy.deepcopy(g)):
        assert other == g
    for name in ("transaction_id", "gov_action_index", "_txid"):
        with pytest.raises(AttributeError):
            setattr(g, name, 1)
    with pytest.raises(ValueError):
        GovActionId(TransactionId(bytes(32)), 65536)
    with pytest.raises(DeserializeException):
        GovActionId.from_cbor(
            bytes.fromhex("825820") + bytes(32) + bytes.fromhex("1a00010000")
        )


VOTERS = [
    (VoterType.COMMITTEE_HOT, VerificationKeyHash, 0),
    (VoterType.COMMITTEE_HOT, ScriptHash, 1),
    (VoterType.DREP, VerificationKeyHash, 2),
    (VoterType.DREP, ScriptHash, 3),
    (VoterType.STAKING_POOL, VerificationKeyHash, 4),
]


def test_voter_eq_ord_follow_haskell():
    rng = _rng()
    raws = _hashes(rng, 10)
    rows = [(rng.randrange(5), rng.choice(raws)) for _ in range(100)]
    voters = [Voter(VOTERS[c][1](r), VOTERS[c][0]) for c, r in rows]
    # (constructor, script-before-key inside a credential, hash bytes)
    rank = {0: (0, 1), 1: (0, 0), 2: (1, 1), 3: (1, 0), 4: (2, 1)}
    keys = [rank[c] + (r,) for c, r in rows]
    assert [rank[v._CODE] + (v._raw,) for v in sorted(voters)] == sorted(keys)
    for (a, ka), (b, kb) in product(list(zip(voters, keys))[:50], repeat=2):
        assert (a == b) == (ka == kb)
        assert (a < b) == (ka < kb)
        if a == b:
            assert hash(a) == hash(b)


@pytest.mark.parametrize("voter_type,hash_cls,code", VOTERS)
def test_voter_round_trips_and_is_immutable(voter_type, hash_cls, code):
    raw = bytes(range(28))
    voter = Voter(hash_cls(raw), voter_type)
    assert voter.voter_type is voter_type and type(voter.credential) is hash_cls
    cbor = voter.to_cbor()
    assert cbor == bytes([0x82, code, 0x58, 0x1C]) + raw
    decoded = Voter.from_cbor(cbor)
    assert decoded == voter and decoded.to_cbor() == cbor
    for other in (
        pickle.loads(pickle.dumps(voter)),
        copy.copy(voter),
        copy.deepcopy(voter),
    ):
        assert other == voter
    for name in ("credential", "voter_type", "_CODE"):
        with pytest.raises(AttributeError):
            setattr(voter, name, None)
    assert "voter_type" in repr(voter)


def test_voter_key_and_script_with_the_same_bytes_differ():
    raw = bytes(range(28))
    assert Voter(VerificationKeyHash(raw), VoterType.DREP) != Voter(
        ScriptHash(raw), VoterType.DREP
    )
    with pytest.raises(ValueError):
        Voter(ScriptHash(raw), VoterType.STAKING_POOL)
    # Raw bytes name neither a key nor a script voter.
    for voter_type in VoterType:
        with pytest.raises(TypeError):
            Voter(raw, voter_type)


def test_anchor_is_immutable_and_round_trips():
    anchor = Anchor("https://example.com", AnchorDataHash(bytes(range(32))))
    cbor = anchor.to_cbor()
    decoded = Anchor.from_cbor(cbor)
    assert decoded == anchor and decoded.to_cbor() == cbor
    for other in (
        pickle.loads(pickle.dumps(anchor)),
        copy.copy(anchor),
        copy.deepcopy(anchor),
    ):
        assert other == anchor
    for name in ("url", "data_hash"):
        with pytest.raises(AttributeError):
            setattr(anchor, name, None)
    assert "example.com" in repr(anchor)
    with pytest.raises(TypeError):
        hash(anchor)
    # The Python ``from_primitive`` refuses extra elements with the decode error, as
    # the CBOR path does (``decodeRecordNamed "Anchor"``); it cannot keep them as
    # ``unknown_fieldN`` attributes on a slotted, immutable value.
    primitive = anchor.to_primitive()
    assert Anchor.from_primitive(primitive) == anchor
    with pytest.raises(DeserializeException):
        Anchor.from_primitive(list(primitive) + [1])
    with pytest.raises(DeserializeException):
        Anchor.from_cbor(bytes.fromhex("83") + cbor[1:] + b"\x01")


# -- Memory shape -------------------------------------------------------------------


def test_state_resident_values_hold_exact_bytes_and_no_instance_dict():
    raw28, raw32 = bytes(range(28)), bytes(range(32))
    values = [
        StakeCredential(VerificationKeyHash(raw28)),
        DRepCredential(ScriptHash(raw28)),
        CommitteeColdCredential(VerificationKeyHash(raw28)),
        CommitteeHotCredential(VerificationKeyHash(raw28)),
        DRep(DRepKind.VERIFICATION_KEY_HASH, VerificationKeyHash(raw28)),
        TransactionInput(TransactionId(raw32), 0),
        GovActionId(TransactionId(raw32), 0),
        Voter(VerificationKeyHash(raw28), VoterType.DREP),
        Anchor("u", AnchorDataHash(raw32)),
    ]
    for value in values:
        assert not hasattr(value, "__dict__"), type(value)
    for value in values[:8]:
        held = value._raw if hasattr(value, "_raw") else value._txid
        # Exact bytes, which the garbage collector does not track.
        assert type(held) is bytes and not gc.is_tracked(held)


def test_decoded_credential_keeps_the_decoded_bytes():
    raw = bytes(range(28))
    cred = StakeCredential.from_primitive([0, raw])
    assert cred._raw is raw
    txin = TransactionInput.from_primitive([bytes(32), 0])
    assert type(txin._txid) is bytes


def test_hash_module_exports_are_unchanged():
    for name in hash_module.__all__:
        assert hasattr(hash_module, name)


def test_indefinite_length_hash_is_refused_and_encodes_definite():
    # A hash is its bytes. Haskell decodes it with ``decodeBytes``, definite-length
    # only below version 12 (cardano-ledger-binary ``Decoding/Decoder.hs:353-363``):
    # an indefinite-length one fails with cborg's "expected bytes" (M7.1.4d). A hash
    # built from such bytes in Python encodes definite, as Haskell's ``encCBOR`` of a
    # ``Hash`` does.
    txid = bytes(range(32))
    cbor = b"\x82\x5f\x50" + txid[:16] + b"\x50" + txid[16:] + b"\xff\x00"
    with pytest.raises(DeserializeException, match="^expected bytes$"):
        TransactionInput.from_cbor(cbor)
    chunked = IndefiniteByteString(txid, (16, 16))
    txin = TransactionInput(TransactionId.from_primitive(chunked), 0)
    assert txin.to_cbor() == bytes.fromhex("825820") + txid + b"\x00"
