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
    # The short-signature case: Haskell rejects a 63-byte signature at decode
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


# --- Bootstrap witnesses (audit fix 11) --------------------------------------------


def _bootstrap(vkey="07" * 32, sig="09" * 64, chain_code="00" * 32, attrs="a0"):
    def b(h):
        n = len(h) // 2
        return ("58" + f"{n:02x}" if n >= 24 else f"{0x40 + n:02x}") + h

    return "84" + b(vkey) + b(sig) + b(chain_code) + b(attrs)


def test_bootstrap_witness_round_trip():
    from pycardano.witness import BootstrapWitness

    cbor = _bootstrap()
    witness = BootstrapWitness.from_cbor(cbor)
    assert witness.vkey.payload == bytes([7]) * 32
    assert witness.signature == bytes([9]) * 64
    assert witness.chain_code == bytes(32)
    assert witness.attributes == b"\xa0"
    assert witness.to_cbor_hex() == cbor
    # In a witness set, key 2.
    wits = TransactionWitnessSet.from_cbor("a102d9010281" + cbor)
    assert wits.bootstrap_witness == [witness]
    assert wits.to_cbor_hex() == "a102d9010281" + cbor


def test_bootstrap_witness_sizes():
    from pycardano.witness import BootstrapWitness

    # Haskell checks the chain code length only from protocol version 12.
    assert BootstrapWitness.from_cbor(_bootstrap(chain_code="00" * 31)).chain_code == (
        bytes(31)
    )
    for bad in (
        _bootstrap(sig="09" * 63),
        _bootstrap(vkey="07" * 33),
        _bootstrap()[:-4].replace("84", "83", 1),
    ):
        with pytest.raises(DeserializeException):
            BootstrapWitness.from_cbor(bad)
    with pytest.raises(InvalidByteSizeException):
        BootstrapWitness(VerificationKey(bytes(32)), bytes(63), bytes(32), b"")
