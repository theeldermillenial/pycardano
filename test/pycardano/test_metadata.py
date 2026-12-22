from test.pycardano.util import check_two_way_cbor

import pytest
from cbor2 import CBORTag

from pycardano.exception import DeserializeException, InvalidArgumentException
from pycardano.key import VerificationKey
from pycardano.metadata import (
    AlonzoMetadata,
    AuxiliaryData,
    Metadata,
    ShelleyMarryMetadata,
)
from pycardano.nativescript import (
    InvalidBefore,
    InvalidHereAfter,
    ScriptAll,
    ScriptPubkey,
)
from pycardano.plutus import PlutusV1Script

M_PRIMITIVE = {123: {"test": b"123", 2: 3, 3: [1, 2, {(1, 2, 3): "token"}]}}


def generate_script():
    vk1 = VerificationKey.from_cbor(
        "58206443a101bdb948366fc87369336224595d36d8b0eee5602cba8b81a024e58473"
    )
    vk2 = VerificationKey.from_cbor(
        "58206443a101bdb948366fc87369336224595d36d8b0eee5602cba8b81a024e58475"
    )
    spk1 = ScriptPubkey(key_hash=vk1.hash())
    spk2 = ScriptPubkey(key_hash=vk2.hash())
    before = InvalidHereAfter(123456789)
    after = InvalidBefore(123456780)
    script = ScriptAll([before, after, spk1, spk2])
    return script


def test_metadata():
    m = Metadata(M_PRIMITIVE)
    check_two_way_cbor(m)
    assert M_PRIMITIVE == m.to_primitive()


def test_shelley_marry_metadata():
    script = generate_script()
    m = Metadata(M_PRIMITIVE)

    shelley_marry_m = ShelleyMarryMetadata(m, [script])

    check_two_way_cbor(shelley_marry_m)

    assert [m.to_primitive(), [script.to_primitive()]] == shelley_marry_m.to_primitive()


def test_alonzo_metadata():
    script = generate_script()
    m = Metadata(M_PRIMITIVE)
    plutus_scripts = [PlutusV1Script(b"fake_script")]

    alonzo_m = AlonzoMetadata(m, [script], plutus_v1_scripts=plutus_scripts)

    check_two_way_cbor(alonzo_m)

    assert (
        CBORTag(
            AlonzoMetadata.TAG,
            {0: m.to_primitive(), 1: [script.to_primitive()], 2: plutus_scripts},
        )
        == alonzo_m.to_primitive()
    )


def test_auxiliary_data():
    script = generate_script()
    plutus_scripts = [PlutusV1Script(b"fake_script")]

    m = Metadata(M_PRIMITIVE)
    shelley_marry_m = ShelleyMarryMetadata(m, [script])
    alonzo_m = AlonzoMetadata(m, [script], plutus_v1_scripts=plutus_scripts)

    check_two_way_cbor(AuxiliaryData(m))
    check_two_way_cbor(AuxiliaryData(shelley_marry_m))
    check_two_way_cbor(AuxiliaryData(alonzo_m))


def test_axuiliary_data_hash():
    data = {
        721: {
            "{policy_id}": {
                "{policy_name}": {
                    "description": "<optional>",
                    "image": "<required>",
                    "location": {
                        "arweave": "<optional>",
                        "https": "<optional>",
                        "ipfs": "<required>",
                    },
                    "name": "<required>",
                    "sha256": "<required>",
                    "type": "<required>",
                }
            }
        }
    }

    aux_data = AuxiliaryData(AlonzoMetadata(metadata=Metadata(data)))
    assert "592a2df0e091566969b3044626faa8023dabe6f39c78f33bed9e105e55159221" == str(
        aux_data.hash()
    )


def test_metadata_invalid_type():
    data = {"abc": "abc"}
    with pytest.raises(InvalidArgumentException):
        Metadata(data)

    data = {123: {"1": set()}}
    with pytest.raises(InvalidArgumentException):
        Metadata(data)


def test_metadata_valid_size():
    data = {
        123: {"1": bytes(Metadata.MAX_ITEM_SIZE), "2": "1" * Metadata.MAX_ITEM_SIZE}
    }
    Metadata(data)


def test_metadata_invalid_size():
    data = {123: {"1": bytes(Metadata.MAX_ITEM_SIZE + 1)}}

    with pytest.raises(InvalidArgumentException):
        Metadata(data)

    data = {123: {"1": "1" * (Metadata.MAX_ITEM_SIZE + 1)}}

    with pytest.raises(InvalidArgumentException):
        Metadata(data)


# What ``decodeMetadatum`` (cardano-ledger-core ``Metadata.hs``) accepts as the value
# of label 1, at protocol version 9 and at version 2 (Shelley, no size checks). Every
# case was sent to the Haskell ledger oracle as the auxiliary data of a transaction
# of that era, and Haskell's verdict is the one asserted.
METADATUM_CASES = [
    # (value, accepted at 9, accepted at 2)
    ("7840" + "61" * 64, True, True),  # text of 64 bytes
    ("7841" + "61" * 65, False, True),  # text of 65 bytes
    ("7f7828" + "61" * 40 + "7819" + "61" * 25 + "ff", False, True),  # indefinite, 65
    ("5840" + "00" * 64, True, True),
    ("5841" + "00" * 65, False, True),
    ("5f5828" + "00" * 40 + "5818" + "00" * 24 + "ff", True, True),  # indefinite, 64
    ("5f5828" + "00" * 40 + "5819" + "00" * 25 + "ff", False, True),  # indefinite, 65
    ("81a1616b7841" + "61" * 65, False, True),  # nested
    ("a17841" + "61" * 65 + "01", False, True),  # a map key
    ("1bffffffffffffffff", True, True),  # 2^64 - 1
    ("3bffffffffffffffff", True, True),  # -2^64
    ("c24101", False, False),  # a bignum, even a small one
    ("d87980", False, False),  # a tag
    ("d9d9f701", False, False),  # self-described
    ("f5", False, False),
    ("f6", False, False),
    ("f93c00", False, False),
    ("a2616101616102", True, True),  # a repeated key
]


@pytest.mark.parametrize("value, ok_9, ok_2", METADATUM_CASES)
def test_metadatum_bounds_on_decode(value, ok_9, ok_2):
    raw = bytes.fromhex("a101" + value)
    for version, ok in ((9, ok_9), (2, ok_2)):
        if ok:
            assert Metadata.from_cbor(raw, protocol_version=version).to_cbor() == raw
            assert AuxiliaryData.from_cbor(raw, protocol_version=version)
        else:
            with pytest.raises(DeserializeException):
                Metadata.from_cbor(raw, protocol_version=version)
            with pytest.raises(DeserializeException):
                AuxiliaryData.from_cbor(raw, protocol_version=version)


@pytest.mark.parametrize(
    "label, ok",
    [
        ("1bffffffffffffffff", True),  # 2^64 - 1
        ("c24101", False),  # a bignum
        ("20", False),  # -1
    ],
)
def test_metadata_labels_are_word64(label, ok):
    raw = bytes.fromhex("a1" + label + "01")
    if ok:
        assert Metadata.from_cbor(raw).to_cbor() == raw
    else:
        with pytest.raises(DeserializeException):
            Metadata.from_cbor(raw)


def test_metadata_bounds_in_every_auxiliary_data_form():
    text_65 = "a1017841" + "61" * 65
    for raw in (
        text_65,  # Shelley: the map
        "82" + text_65 + "80",  # Allegra: [metadata, scripts]
        "d90103a100" + text_65,  # Alonzo: 259({0: metadata})
    ):
        with pytest.raises(DeserializeException, match="exceeds 64 bytes"):
            AuxiliaryData.from_cbor(bytes.fromhex(raw))
