"""A null value under a map-encoded record's key is refused, as Haskell refuses it.

Found by vibe-node's wave I review (cardano-node 11.2.4 ledger oracle, decode kinds
``txbody`` and ``tx``). Haskell decodes the transaction body, a post-Alonzo output and
the Alonzo auxiliary data as ``SparseKeyed`` records (cardano-ledger-binary
``Decoding/Coders.hs``): an absent field is an absent key, and every field's decoder
refuses ``null``. The fork's ``MapCBORSerializable`` read a null under an ``Optional``
field as "absent" and accepted these transactions.

The oracle's answers (Conway, version 9; the Babbage answers at 7 are the same for the
output keys):

* body key 7 (auxiliary data hash) null: ``DeserialiseFailure 89 "expected bytes"``;
* body key 11 (script data hash) null: ``"expected bytes"``;
* body key 15 (network id) null: ``"expected word8"``;
* body key 16 (collateral return) null: ``"expected list len or indef"``;
* output key 2 (datum) null: ``DeserialiseFailure 81 "expected list len or indef"``;
* output key 3 (reference script) null: ``DeserialiseFailure 81 "expected tag"``;
* Alonzo auxiliary data (tag 259) key 2, 3 or 4 (Plutus scripts) null:
  ``DeserialiseFailure 95 "expected list len or indef"``.
"""

import pytest

from pycardano.exception import DeserializeException
from pycardano.transaction import Transaction, TransactionBody

TXID = bytes(range(200, 232))
ADDR = b"\x60" + bytes(range(50, 78))
NULL = b"\xf6"


def _head(major: int, value: int) -> bytes:
    if value < 24:
        return bytes([major << 5 | value])
    for width, ai in ((1, 24), (2, 25), (4, 26), (8, 27)):
        if value < 2 ** (8 * width):
            return bytes([major << 5 | ai]) + value.to_bytes(width, "big")
    raise ValueError(value)


def _uint(v: int) -> bytes:
    return _head(0, v)


def _bstr(b: bytes) -> bytes:
    return _head(2, len(b)) + b


def _cmap(*pairs: tuple[bytes, bytes]) -> bytes:
    return _head(5, len(pairs)) + b"".join(k + v for k, v in pairs)


def _body(*extra: tuple[bytes, bytes], output: bytes | None = None) -> bytes:
    out = _cmap((_uint(0), _bstr(ADDR)), (_uint(1), _uint(2_000_000)))
    return _cmap(
        (_uint(0), b"\x81\x82" + _bstr(TXID) + b"\x00"),
        (_uint(1), b"\x81" + (out if output is None else output)),
        (_uint(2), _uint(200_000)),
        *extra,
    )


def _tx(body: bytes, aux: bytes = NULL) -> bytes:
    return b"\x84" + body + b"\xa0\xf5" + aux


@pytest.mark.parametrize("key", [7, 11, 15, 16])
@pytest.mark.parametrize("version", [7, 9])
def test_a_null_body_field_is_refused(key, version):
    with pytest.raises(DeserializeException, match="is null"):
        TransactionBody.from_cbor(_body((_uint(key), NULL)), protocol_version=version)


@pytest.mark.parametrize("key", [2, 3])
@pytest.mark.parametrize("version", [7, 9])
def test_a_null_output_field_is_refused(key, version):
    output = _cmap(
        (_uint(0), _bstr(ADDR)), (_uint(1), _uint(2_000_000)), (_uint(key), NULL)
    )
    with pytest.raises(DeserializeException, match="is null"):
        TransactionBody.from_cbor(_body(output=output), protocol_version=version)


def test_a_null_collateral_return_field_is_refused():
    ret = _cmap((_uint(0), _bstr(ADDR)), (_uint(1), _uint(5)), (_uint(2), NULL))
    with pytest.raises(DeserializeException, match="is null"):
        TransactionBody.from_cbor(_body((_uint(16), ret)), protocol_version=9)


@pytest.mark.parametrize("key", [2, 3, 4])
def test_a_null_alonzo_aux_data_field_is_refused(key):
    aux = b"\xd9\x01\x03" + _cmap((_uint(key), NULL))
    with pytest.raises(DeserializeException):
        Transaction.from_cbor(_tx(_body(), aux), protocol_version=9)


def test_the_fields_still_decode_when_present_or_absent():
    TransactionBody.from_cbor(_body(), protocol_version=9)
    body = TransactionBody.from_cbor(
        _body((_uint(15), _uint(0)), (_uint(11), _bstr(bytes(32)))),
        protocol_version=9,
    )
    assert body.network_id is not None and body.script_data_hash is not None
    Transaction.from_cbor(
        _tx(_body(), b"\xd9\x01\x03" + _cmap((_uint(2), b"\x80"))), protocol_version=9
    )


def test_python_construction_keeps_none_as_absent():
    # Off the CBOR decode path a ``None`` field value is "absent", as before.
    prim = TransactionBody.from_cbor(_body(), protocol_version=9).to_primitive()
    prim[7] = None
    assert TransactionBody.from_primitive(prim).auxiliary_data_hash is None
