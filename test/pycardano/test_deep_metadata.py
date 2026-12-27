"""Transaction metadata nested to any depth (vibe-node M7.1.12, VNODE-534).

Haskell decodes a metadatum with ``decodeMetadatum`` (cardano-ledger-core
``Metadata.hs``), which has no depth bound: a transaction's metadata nests as deep as
its size allows. The 11.2.4 node adopted two preview transactions whose metadata
nests lists about 16,050 and 4,000 deep (the rows of
test/resources/haskell/ledger_oracle/preview_deep_metadata_txs.json). pycardano's
metadata check, its conversion to primitives and its encoder walk such values with
explicit stacks; these tests hold them to Haskell's verdicts and to the verdicts,
texts and bytes of the recursive versions they replace.
"""

import json
import random
import re
from hashlib import blake2b
from pathlib import Path
from test.pycardano.test_metadata import METADATUM_CASES

import pytest

from pycardano import serialization
from pycardano.exception import DeserializeException, InvalidArgumentException
from pycardano.metadata import (
    AlonzoMetadata,
    AuxiliaryData,
    Metadata,
    ShelleyMarryMetadata,
    _check_metadatum,
    _metadata_error,
)
from pycardano.serialization import (
    FrozenDict,
    Indefinite,
    IndefiniteDict,
    IndefiniteFrozenDict,
    IndefiniteFrozenList,
    IndefiniteList,
    _cbor_head,
    _normalize_immutable,
)
from pycardano.transaction import Transaction

DEPTH = 20_000

# The cbor2 fork's encoder is iterative (theeldermillenial/cbor2#3, in the 6.3.0.post1
# release pycardano installs with uv); stock cbor2's recurses once per nesting level
# and overflows the C stack (a crash, not an exception) on definite lists thousands
# deep. Only the fork has the decode hooks.
needs_iterative_encoder = pytest.mark.skipif(
    not serialization._HAS_DECODE_HOOKS,
    reason="stock cbor2's encoder recurses once per nesting level",
)

ORACLE_DIR = Path(__file__).parent.parent / "resources" / "haskell" / "ledger_oracle"
PREVIEW_TXS = json.loads((ORACLE_DIR / "preview_deep_metadata_txs.json").read_text())[
    "rows"
]
CONWAY_VECTORS = json.loads((ORACLE_DIR / "conway_tx_decode.json").read_text())[
    "vectors"
]


def _blake2b_256(data: bytes) -> str:
    return blake2b(data, digest_size=32).hexdigest()


# A metadatum nested ``n`` deep around an inner one: (prefix, suffix) per level.
WRAPPERS = {
    "definite list": ("81", ""),
    "indefinite list": ("9f", "ff"),
    "definite map value": ("a100", ""),
    "indefinite map value": ("bf00", "ff"),
    "definite map key": ("a1", "00"),
    "indefinite map key": ("bf", "00ff"),
    "list in a key map": ("9fa1", "00ff"),
}


def _nest(wrapper: str, n: int, inner: str) -> bytes:
    prefix, suffix = WRAPPERS[wrapper]
    return bytes.fromhex(prefix * n + inner + suffix * n)


def _metadata(metadatum: bytes) -> bytes:
    """``{1: metadatum}``."""
    return b"\xa1\x01" + metadatum


# --- The recursive versions, as they were before the walks became iterative -------


def _recursive_check_metadatum(data: bytes, offset: int, check_sizes: bool) -> int:
    major, argument, after = _cbor_head(data, offset)
    if major in (0, 1):
        return after
    if major in (2, 3):
        if argument is not None:
            size, end = argument, after + argument
        else:
            size, end = 0, after
            while data[end] != 0xFF:
                _, length, chunk = _cbor_head(data, end)
                size += length  # type: ignore[operator]
                end = chunk + length  # type: ignore[operator]
            end += 1
        if check_sizes and size > 64:
            kind = "bytes" if major == 2 else "text"
            raise _metadata_error(
                offset, f"{kind} .size (0..64): {kind} exceeds 64 bytes"
            )
        return end
    if major in (4, 5):
        per_entry = 1 if major == 4 else 2
        if argument is None:
            while data[after] != 0xFF:
                after = _recursive_check_metadatum(data, after, check_sizes)
            return after + 1
        for _ in range(argument * per_entry):
            after = _recursive_check_metadatum(data, after, check_sizes)
        return after
    kind = "a tag" if major == 6 else "a simple value or float"
    raise _metadata_error(offset, f"Unsupported token type: {kind}")


def _recursive_normalize_immutable(value):
    if isinstance(value, Indefinite):
        return value
    if isinstance(value, tuple):
        return [_recursive_normalize_immutable(v) for v in value]
    if isinstance(value, list):
        return [_recursive_normalize_immutable(v) for v in value]
    if isinstance(value, FrozenDict) and not isinstance(value, dict):
        return {k: _recursive_normalize_immutable(v) for k, v in value.items()}
    if isinstance(value, dict):
        return {k: _recursive_normalize_immutable(v) for k, v in value.items()}
    return value


def _outcome(check, data: bytes, check_sizes: bool):
    try:
        return check(data, 0, check_sizes)
    except DeserializeException as e:
        return str(e)


def _head(major: int, argument: int, rng: random.Random) -> bytes:
    """A head for ``argument``, sometimes longer than it needs to be."""
    sizes = [n for n in (0, 1, 2, 4, 8) if argument < (24 if n == 0 else 1 << 8 * n)]
    n = sizes[0] if rng.random() < 0.8 else rng.choice(sizes)
    if n == 0:
        return bytes([major << 5 | argument])
    info = {1: 24, 2: 25, 4: 26, 8: 27}[n]
    return bytes([major << 5 | info]) + argument.to_bytes(n, "big")


def _random_metadatum(rng: random.Random, depth: int) -> bytes:
    """Well-formed CBOR, a metadatum or not, nested at most ``depth`` deep."""
    kinds = ["uint", "nint", "bytes", "text", "chunks", "tag", "simple"]
    if depth > 0:
        kinds += ["list", "list", "map", "map"]
    kind = rng.choice(kinds)
    if kind in ("uint", "nint"):
        return _head(
            0 if kind == "uint" else 1, rng.choice([0, 23, 24, 255, 2**64 - 1]), rng
        )
    if kind in ("bytes", "text"):
        n = rng.choice([0, 1, 63, 64, 65, 70])
        return _head(2 if kind == "bytes" else 3, n, rng) + b"a" * n
    if kind == "chunks":
        major = rng.choice([2, 3])
        chunks = [rng.choice([0, 1, 30, 64, 65]) for _ in range(rng.randint(0, 3))]
        body = b"".join(_head(major, n, rng) + b"a" * n for n in chunks)
        return bytes([major << 5 | 31]) + body + b"\xff"
    if kind == "tag":
        return rng.choice([b"\xc2\x41\x01", b"\xd8\x79\x80", b"\xd9\xd9\xf7\x01"])
    if kind == "simple":
        return rng.choice(
            [b"\xf4", b"\xf5", b"\xf6", b"\xf7", b"\xf9\x3c\x00", b"\xfb" + bytes(8)]
        )
    n = rng.randint(0, 3)
    items = [
        _random_metadatum(rng, depth - 1)
        for _ in range(n * (2 if kind == "map" else 1))
    ]
    major = 4 if kind == "list" else 5
    if rng.random() < 0.5:
        return bytes([major << 5 | 31]) + b"".join(items) + b"\xff"
    return _head(major, n, rng) + b"".join(items)


# --- (b) The iterative check gives the recursive check's verdicts and texts ---------


def test_check_metadatum_is_the_recursive_check():
    rng = random.Random(534)
    refused = 0
    for _ in range(5000):
        data = _random_metadatum(rng, 5)
        for check_sizes in (True, False):
            ours = _outcome(_check_metadatum, data, check_sizes)
            assert ours == _outcome(_recursive_check_metadatum, data, check_sizes), data
            refused += isinstance(ours, str)
    # Both verdicts are exercised.
    assert 1000 < refused < 9000


REFUSED_AT_9 = [value for value, ok_9, _ in METADATUM_CASES if not ok_9]
TEXT = re.compile(r"Invalid metadata at byte (\d+): (.*)")


@pytest.mark.parametrize("wrapper", sorted(WRAPPERS))
@pytest.mark.parametrize("value", REFUSED_AT_9)
def test_refusal_at_depth_is_the_shallow_refusal(wrapper, value):
    """A refused metadatum nested 20,000 deep is refused with the text it gets nested
    three deep, at the offset of the same item; three deep, that is the recursive
    check's text."""
    prefix_len = len(bytes.fromhex(WRAPPERS[wrapper][0]))
    refusals = set()
    for depth in (3, DEPTH):
        raw = _metadata(_nest(wrapper, depth, value))
        with pytest.raises(DeserializeException) as refusal:
            Metadata.from_cbor(raw, protocol_version=9)
        offset, text = TEXT.fullmatch(str(refusal.value)).groups()  # type: ignore
        # The offset within the innermost metadatum, and the text.
        refusals.add((int(offset) - 2 - prefix_len * depth, text))
        with pytest.raises(DeserializeException, match=re.escape(text)):
            AuxiliaryData.from_cbor(raw, protocol_version=9)
        if depth == 3:
            with pytest.raises(DeserializeException) as recursive:
                _recursive_check_metadatum(raw, 2, True)
            assert str(recursive.value) == str(refusal.value)
    assert len(refusals) == 1


ACCEPTED_AT_9 = [value for value, ok_9, _ in METADATUM_CASES if ok_9]
REPEATED_KEY = "a2616101616102"
assert REPEATED_KEY in ACCEPTED_AT_9


@pytest.mark.parametrize("wrapper", sorted(WRAPPERS))
@pytest.mark.parametrize("value", ACCEPTED_AT_9)
def test_accepted_at_depth(wrapper, value):
    # A map that repeats a key takes the slower item-by-item route (its spans are
    # scanned once per level): 5,000 levels, past the recursion limit and as deep as
    # a 16 KiB transaction nests this wrapper, keep the test quick.
    raw = _metadata(_nest(wrapper, _depth(value), value))
    assert Metadata.from_cbor(raw, protocol_version=9)
    assert AuxiliaryData.from_cbor(raw, protocol_version=9)


def _depth(value: str) -> int:
    return 5_000 if value == REPEATED_KEY else DEPTH


@needs_iterative_encoder
@pytest.mark.parametrize("wrapper", sorted(WRAPPERS))
@pytest.mark.parametrize("value", ACCEPTED_AT_9)
def test_accepted_at_depth_reencodes(wrapper, value):
    raw = _metadata(_nest(wrapper, _depth(value), value))
    assert Metadata.from_cbor(raw, protocol_version=9).to_cbor() == raw
    assert AuxiliaryData.from_cbor(raw, protocol_version=9).to_cbor() == raw


@pytest.mark.parametrize("wrapper", sorted(WRAPPERS))
def test_sizes_are_not_checked_at_version_2_at_depth(wrapper):
    raw = _metadata(_nest(wrapper, DEPTH, "7841" + "61" * 65))
    assert Metadata.from_cbor(raw, protocol_version=2)
    with pytest.raises(DeserializeException, match="exceeds 64 bytes"):
        Metadata.from_cbor(raw, protocol_version=9)


# --- (a) 20,000 deep: decode, re-encode byte for byte, same hashes and tx id --------


def _auxiliary_data_forms(metadata: bytes):
    yield "shelley", metadata
    yield "allegra", b"\x82" + metadata + b"\x80"
    yield "alonzo", b"\xd9\x01\x03\xa1\x00" + metadata


def _transaction(aux: bytes):
    """A Conway transaction with auxiliary data ``aux``: ``(bytes, body bytes)``."""
    body = (
        bytes.fromhex(
            "a4" "00" "81825820" + "00" * 32 + "00" "01" "80" "02" "1a00030d40"
        )
        + b"\x07\x58\x20"
        + blake2b(aux, digest_size=32).digest()
    )
    return b"\x84" + body + b"\xa0\xf5" + aux, body


@pytest.mark.parametrize("wrapper", sorted(WRAPPERS))
def test_deep_metadata_decodes_with_its_tx_id(wrapper):
    metadata = _metadata(_nest(wrapper, DEPTH, "00"))
    for form, aux in _auxiliary_data_forms(metadata):
        assert AuxiliaryData.from_cbor(aux), form
        tx_bytes, body = _transaction(aux)
        assert Transaction.from_cbor(tx_bytes).id.payload.hex() == _blake2b_256(body)


@needs_iterative_encoder
@pytest.mark.parametrize("wrapper", sorted(WRAPPERS))
def test_deep_metadata_round_trips(wrapper):
    metadata = _metadata(_nest(wrapper, DEPTH, "00"))
    assert Metadata.from_cbor(metadata).to_cbor() == metadata
    for form, aux in _auxiliary_data_forms(metadata):
        decoded = AuxiliaryData.from_cbor(aux)
        assert decoded.to_cbor() == aux, form
        assert decoded.hash().payload == blake2b(aux, digest_size=32).digest(), form
        tx_bytes, body = _transaction(aux)
        tx = Transaction.from_cbor(tx_bytes)
        assert tx.id.payload.hex() == _blake2b_256(body), form
        assert tx.to_cbor() == tx_bytes, form
        assert tx.auxiliary_data.hash() == tx.transaction_body.auxiliary_data_hash
        again = Transaction.from_cbor(tx.to_cbor())
        assert again.id == tx.id and again.to_cbor() == tx_bytes, form


@needs_iterative_encoder
def test_deep_metadata_built_in_python():
    """Metadata nested 20,000 deep, built as Python lists and dicts: validated,
    encoded, and decoded back to the same value and tx id."""
    value: object = "leaf"
    for level in range(DEPTH):
        value = [value] if level % 2 else {level: value}
    metadata = Metadata({1: value})
    for aux in (
        AuxiliaryData(metadata),
        AuxiliaryData(ShelleyMarryMetadata(metadata, [])),
        AuxiliaryData(AlonzoMetadata(metadata=metadata)),
    ):
        raw = aux.to_cbor()
        assert AuxiliaryData.from_cbor(raw).to_cbor() == raw
        tx_bytes, body = _transaction(raw)
        tx = Transaction.from_cbor(tx_bytes)
        assert tx.id.payload.hex() == _blake2b_256(body)
        assert tx.to_cbor() == tx_bytes
        assert tx.auxiliary_data.hash() == aux.hash()


def test_deep_metadata_validation_walks_every_level():
    value: object = "x" * 64
    for _ in range(DEPTH):
        value = [value]
    primitive = Metadata({1: value}).to_primitive()[1]  # past the recursion limit
    for _ in range(DEPTH):
        assert type(primitive) is list and len(primitive) == 1
        primitive = primitive[0]
    assert primitive == "x" * 64
    # Too long a text at the bottom is refused.
    bad = "x" * 65
    for _ in range(DEPTH):
        bad = [bad]
    with pytest.raises(InvalidArgumentException, match="exceeds 64 bytes"):
        Metadata({1: bad})


# --- (c) The two preview transactions Haskell adopted ------------------------------


@pytest.mark.parametrize("row", PREVIEW_TXS, ids=[r["id"] for r in PREVIEW_TXS])
def test_preview_deep_metadata_transaction_decodes_as_haskells(row):
    tx_bytes = bytes.fromhex(row["tx"])
    haskell = row["haskell"]
    assert haskell["ok"] and haskell["reencode"]
    tx = Transaction.from_cbor(tx_bytes)
    assert tx.id.payload.hex() == haskell["txid"]
    # Lists nested thousands deep, as the description of the row says.
    value, depth = tx.auxiliary_data.data[1], 0
    while isinstance(value, list):
        value, depth = value[0], depth + 1
    assert depth >= 4000


@needs_iterative_encoder
@pytest.mark.parametrize("row", PREVIEW_TXS, ids=[r["id"] for r in PREVIEW_TXS])
def test_preview_deep_metadata_transaction_reencodes_as_haskells(row):
    tx_bytes = bytes.fromhex(row["tx"])
    assert row["haskell"]["reencode"]
    tx = Transaction.from_cbor(tx_bytes)
    assert tx.to_cbor() == tx_bytes
    assert tx.auxiliary_data.hash() == tx.transaction_body.auxiliary_data_hash


# --- The iterative conversions are the recursive ones -------------------------------


def _random_immutable(rng: random.Random, depth: int):
    kind = rng.choice(["leaf", "leaf", "tuple", "list", "frozendict", "dict", "indef"])
    if depth == 0 or kind == "leaf":
        return rng.choice([0, -1, b"x", "y", None, 2**70])
    n = rng.randint(0, 3)
    if kind in ("tuple", "list"):
        items = [_random_immutable(rng, depth - 1) for _ in range(n)]
        return tuple(items) if kind == "tuple" else items
    if kind == "indef":
        return IndefiniteList([_random_immutable(rng, depth - 1) for _ in range(n)])
    entries = {i: _random_immutable(rng, depth - 1) for i in range(n)}
    return FrozenDict(entries) if kind == "frozendict" else entries


def _same(a, b) -> bool:
    """Equal, with the same types throughout (iterative)."""
    todo = [(a, b)]
    while todo:
        x, y = todo.pop()
        if type(x) is not type(y):
            return False
        if isinstance(x, (list, tuple, IndefiniteList)) or type(x).__name__ in (
            "FrozenList",
            "IndefiniteFrozenList",
        ):
            if len(x) != len(y):
                return False
            todo.extend(zip(x, y))
        elif isinstance(x, (dict, FrozenDict)):
            if list(x) != list(y):
                return False
            todo.extend((x[k], y[k]) for k in x)
        elif hasattr(x, "tag") and hasattr(x, "value"):
            if x.tag != y.tag:
                return False
            todo.append((x.value, y.value))
        elif x != y:
            return False
    return True


def test_normalize_immutable_is_the_recursive_one():
    rng = random.Random(1112)
    for _ in range(3000):
        value = _random_immutable(rng, 5)
        assert _same(_normalize_immutable(value), _recursive_normalize_immutable(value))
    deep: object = 0
    for level in range(DEPTH):
        deep = (deep,) if level % 2 else FrozenDict({0: deep})
    out = _normalize_immutable(deep)
    for level in reversed(range(DEPTH)):
        assert type(out) is (list if level % 2 else dict)
        out = out[0]
    assert out == 0


@pytest.fixture
def without_recursion(monkeypatch):
    """Every conversion to primitives and every indefinite-length container written
    by the iterative walks, from the root on."""
    monkeypatch.setattr(serialization, "_DFS_RECURSION_DEPTH", -1)
    monkeypatch.setattr(serialization, "_ENCODE_NESTING_DEPTH", 0)


ACCEPTED_VECTORS = [v for v in CONWAY_VECTORS if v["haskell_ok"] is True]


def _decoded(vector):
    return Transaction.from_cbor(
        bytes.fromhex(vector["cbor"]),
        protocol_version=vector.get("protocol_version", 10),
    )


def test_iterative_walks_are_the_recursive_ones(monkeypatch):
    """The Conway transactions Haskell accepts (the oracle vectors, 963 of them) give
    the same primitives, of the same types, and the same bytes either way."""
    assert len(ACCEPTED_VECTORS) > 900
    recursive = []
    for vector in ACCEPTED_VECTORS:
        tx = _decoded(vector)
        recursive.append(
            (tx.to_primitive(), tx.to_cbor(), tx.transaction_body.to_cbor())
        )
    monkeypatch.setattr(serialization, "_DFS_RECURSION_DEPTH", -1)
    monkeypatch.setattr(serialization, "_ENCODE_NESTING_DEPTH", 0)
    for vector, (primitive, cbor, body) in zip(ACCEPTED_VECTORS, recursive):
        tx = _decoded(vector)
        assert _same(tx.to_primitive(), primitive), vector["name"]
        assert tx.to_cbor() == cbor, vector["name"]
        assert tx.transaction_body.to_cbor() == body, vector["name"]


def test_iterative_walks_keep_indefinite_and_frozen_shapes(without_recursion):
    key = IndefiniteFrozenList([1, 2])
    key.freeze()
    value = IndefiniteDict(
        {
            key: IndefiniteList([b"x", {3: (4, 5)}]),
            IndefiniteFrozenDict({6: 7}): [IndefiniteList([])],
        }
    )
    metadata = Metadata.from_primitive({1: value})
    raw = metadata.to_cbor()
    assert raw == bytes.fromhex(
        "a101" "bf" "9f0102ff" "9f4178a103820405ff" "bf0607ff" "819fff" "ff"
    )
    assert Metadata.from_cbor(raw).to_cbor() == raw
    primitive = metadata.to_primitive()[1]
    assert type(primitive) is IndefiniteDict
    keys = list(primitive)
    assert type(keys[0]) is IndefiniteFrozenList
    assert type(keys[1]) is IndefiniteFrozenDict
