import json
import os
import tempfile

from pycardano import (
    PaymentSigningKey,
    PaymentVerificationKey,
    Transaction,
    TransactionWitnessSet,
    Unit,
    VerificationKeyWitness,
)


def test_witness_save_load():
    sk = PaymentSigningKey.generate()
    vk = PaymentVerificationKey.from_signing_key(sk)
    witness = VerificationKeyWitness(
        vkey=vk,
        signature=sk.sign(b"test"),
    )

    with tempfile.NamedTemporaryFile(delete=False) as f:
        tmp_path = f.name
    try:
        witness.save(tmp_path)
        loaded_witness = VerificationKeyWitness.load(tmp_path)
        assert witness == loaded_witness

        assert witness != vk
    finally:
        os.unlink(tmp_path)


def test_redeemer_decode():
    witness = TransactionWitnessSet(plutus_data=[Unit()])
    encoded = witness.to_cbor()
    decoded = TransactionWitnessSet.from_cbor(encoded)
    assert isinstance(decoded.plutus_data, list)


# --- fixed sizes (vibe-node pycardano audit, fix #2) -------------------------------

import subprocess  # noqa: E402
import sys  # noqa: E402

import pytest  # noqa: E402

from pycardano import VerificationKey  # noqa: E402
from pycardano._strict import InvalidByteSizeException  # noqa: E402
from pycardano.exception import (  # noqa: E402
    DeserializeException,
    InvalidDataException,
)
from pycardano.hash import TransactionId, VerificationKeyHash  # noqa: E402

VKEY = bytes([7]) * 32
SIG = bytes([9]) * 64


def _wit_cbor(vkey: bytes, sig: bytes) -> bytes:
    return b"\x82" + bytes([0x58, len(vkey)]) + vkey + bytes([0x58, len(sig)]) + sig


@pytest.mark.parametrize("size", [0, 63, 65, 128])
def test_witness_signature_must_be_64_bytes(size):
    # The Dugite case: Haskell rejects a 63-byte signature at decode
    # ("PinnedSizedBytes 64: wrong length").
    with pytest.raises(InvalidByteSizeException):
        VerificationKeyWitness.from_cbor(_wit_cbor(VKEY, bytes(size)))
    with pytest.raises(InvalidByteSizeException):
        VerificationKeyWitness(VerificationKey(VKEY), bytes(size))


@pytest.mark.parametrize("size", [0, 31, 33, 64])
def test_witness_vkey_must_be_32_bytes(size):
    with pytest.raises(InvalidByteSizeException):
        VerificationKeyWitness.from_cbor(_wit_cbor(bytes(size), SIG))
    with pytest.raises(InvalidByteSizeException):
        VerificationKeyWitness(VerificationKey(bytes(size)), SIG)


def test_witness_signature_must_be_bytes():
    with pytest.raises(DeserializeException):
        VerificationKeyWitness.from_primitive([VKEY, SIG.hex()])


def test_witness_exact_sizes_round_trip():
    raw = _wit_cbor(VKEY, SIG)
    assert VerificationKeyWitness.from_cbor(raw).to_cbor() == raw


def test_size_error_is_both_invalid_data_and_deserialize():
    with pytest.raises(InvalidDataException):
        TransactionId(bytes(31))
    with pytest.raises(DeserializeException):
        VerificationKeyHash.from_primitive(bytes(27))


def test_size_checks_survive_python_O():
    # The checks used to be ``assert`` statements, which ``python -O`` strips.
    code = (
        "from pycardano.hash import TransactionId\n"
        "from pycardano._strict import InvalidByteSizeException\n"
        "try:\n"
        "    TransactionId(bytes(31))\n"
        "except InvalidByteSizeException:\n"
        "    print('rejected')\n"
    )
    out = subprocess.run(
        [sys.executable, "-O", "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "rejected"
