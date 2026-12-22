"""Repeated map keys, decided by the decoder of each value as in Haskell.

* Plutus data and metadatum maps are lists of pairs and keep every pair
  (plutus-core ``PlutusCore/Data.hs`` ``decodeMap``; cardano-ledger-core
  ``Metadata.hs`` ``decodeMapN``).
* ``decodeMap`` fields refuse a repeated key from protocol version 9 and keep the
  last entry before (cardano-ledger-binary ``Decoding/Decoder.hs``
  ``decodeMapByKey``).
* The redeemer map keeps the last entry (``Map.fromList``, cardano-ledger-alonzo
  ``TxWits.hs`` ``decodeMapRedeemers``).
* Records encoded as maps refuse a repeated field at every version
  (``decodeSparse``, ``Decoding/Coders.hs``).
"""

from dataclasses import dataclass
from hashlib import blake2b
from typing import Dict

import pytest

from pycardano import (
    Metadata,
    MultiAsset,
    RawPlutusData,
    RedeemerMap,
    TransactionBody,
    Withdrawals,
)
from pycardano.exception import DeserializeException
from pycardano.plutus import datum_hash
from pycardano.serialization import (
    ArrayCBORSerializable,
    DuplicateKeyMap,
    dumps,
    resolve_duplicate_keys,
)

REWARD = bytes([0xE1]) + bytes([0xAB]) * 28
POLICY = bytes([0xCD]) * 28


def _bs(b: bytes) -> bytes:
    assert len(b) < 256
    return (bytes([0x40 + len(b)]) if len(b) < 24 else bytes([0x58, len(b)])) + b


def test_plutus_data_keeps_every_pair():
    # 121([{0: 1, 1: 5, 0: 2}])
    raw = bytes.fromhex("d87981a3000101050002")
    datum = RawPlutusData.from_cbor(raw)
    (inner,) = datum.data.value
    assert inner == DuplicateKeyMap([(0, 1), (1, 5), (0, 2)])
    assert datum.to_cbor() == raw
    assert datum_hash(datum).payload == blake2b(raw, digest_size=32).digest()
    assert datum.to_dict() == {
        "constructor": 0,
        "fields": [
            {
                "map": [
                    {"k": {"int": 0}, "v": {"int": 1}},
                    {"k": {"int": 1}, "v": {"int": 5}},
                    {"k": {"int": 0}, "v": {"int": 2}},
                ]
            }
        ],
    }


def test_plutus_data_with_repeated_keys_encodes_its_pairs_when_rebuilt():
    datum = RawPlutusData(DuplicateKeyMap([(0, 1), (0, 2)]))
    assert datum.to_cbor() == bytes.fromhex("a200010002")


@pytest.mark.parametrize("version", [7, 9, 10])
def test_plutus_data_keeps_pairs_at_every_version(version):
    raw = bytes.fromhex("a200010002")
    datum = RawPlutusData.from_cbor(raw, protocol_version=version)
    assert datum.data.pairs == ((0, 1), (0, 2))


def _withdrawals(*amounts: int) -> bytes:
    return bytes([0xA0 + len(amounts)]) + b"".join(
        _bs(REWARD) + bytes([a]) for a in amounts
    )


def test_decode_map_refuses_repeated_keys_from_version_9():
    raw = _withdrawals(1, 2)
    for version in (9, 10, 11):
        with pytest.raises(DeserializeException, match="duplicate map key"):
            Withdrawals.from_cbor(raw, protocol_version=version)


@pytest.mark.parametrize("version", [2, 5, 7, 8])
def test_decode_map_keeps_the_last_entry_before_version_9(version):
    withdrawals = Withdrawals.from_cbor(_withdrawals(1, 2), protocol_version=version)
    assert dict(withdrawals.data) == {REWARD: 2}


def test_multi_asset_keeps_the_last_entry_before_version_9():
    # {policy: {"a": 1}, policy: {"b": 2}}
    raw = (
        b"\xa2"
        + _bs(POLICY)
        + b"\xa1"
        + _bs(b"a")
        + b"\x01"
        + _bs(POLICY)
        + b"\xa1"
        + _bs(b"b")
        + b"\x02"
    )
    assets = MultiAsset.from_cbor(raw, protocol_version=7)
    assert len(assets) == 1
    ((_, asset),) = assets.items()
    assert [(name.payload, amount) for name, amount in asset.items()] == [(b"b", 2)]
    with pytest.raises(DeserializeException):
        MultiAsset.from_cbor(raw, protocol_version=9)


def test_redeemer_map_keeps_the_last_entry():
    # {[0, 0]: [7, [1, 1]], [0, 0]: [9, [2, 2]]}
    raw = bytes.fromhex("a28200008207820101" "8200008209820202")
    redeemers = RedeemerMap.from_cbor(raw, protocol_version=10)
    ((key, value),) = redeemers.items()
    assert (key.tag.value, key.index) == (0, 0)
    assert value.data == 9
    assert (value.ex_units.mem, value.ex_units.steps) == (2, 2)
    # The redeemers keep their original bytes, both pairs included.
    assert redeemers.to_cbor() == raw


@pytest.mark.parametrize("version", [7, 9])
def test_record_refuses_a_repeated_field_at_every_version(version):
    # {0: [], 1: [], 2: 1, 2: 2}
    raw = bytes.fromhex("a4008001800201" "0202")
    with pytest.raises(DeserializeException, match="duplicate field key 2"):
        TransactionBody.from_cbor(raw, protocol_version=version)


def test_metadatum_maps_keep_every_pair():
    # {1: {"a": 1, "a": 2}}
    raw = bytes.fromhex("a101a2616101616102")
    metadata = Metadata.from_cbor(raw)
    assert metadata[1] == DuplicateKeyMap([("a", 1), ("a", 2)])
    assert metadata.to_cbor() == raw


def test_metadata_labels_are_a_decode_map():
    raw = bytes.fromhex("a201010102")  # {1: 1, 1: 2}
    with pytest.raises(DeserializeException, match="duplicate map key"):
        Metadata.from_cbor(raw, protocol_version=9)
    assert dict(Metadata.from_cbor(raw, protocol_version=7).data) == {1: 2}


@dataclass
class _WithDict(ArrayCBORSerializable):
    values: Dict[int, int]


def test_typed_dict_fields_are_a_decode_map():
    raw = bytes.fromhex("81a200010002")  # [{0: 1, 0: 2}]
    with pytest.raises(DeserializeException):
        _WithDict.from_cbor(raw, protocol_version=9)
    assert _WithDict.from_cbor(raw, protocol_version=7).values == {0: 2}


def test_resolve_duplicate_keys_outside_a_decode_keeps_the_last_entry():
    assert resolve_duplicate_keys(DuplicateKeyMap([(0, 1), (0, 2)]), "x") == {0: 2}
    assert dumps(resolve_duplicate_keys(DuplicateKeyMap([(0, 1)]), "x")) == bytes(
        [0xA1, 0, 1]
    )
