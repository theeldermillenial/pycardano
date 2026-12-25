"""Output decoding rules found by vibe-node's m7.1.8 differential (11.2.4 ledger oracle).

``decodeMultiAsset``'s size bound: "MultiAsset is too big to compact".

Haskell (cardano-ledger-mary ``Value.hs:331-341``, ``isMultiAssetSmallEnough`` at
``Value.hs:743-745``) fails the decode of a ``MultiAsset`` whose compact form would
not fit its ``Word16`` offsets: ``44 * assets + 28 * policies > 65535``. The bound
holds for output values and for the mint field, at every protocol version, and is
taken over the decoded (pruned, below version 9) map.

The cardano-node 11.2.4 ledger oracle's verdicts on a minimal Conway body whose one
output holds one policy with ``n`` one-quantity assets (recorded with vibe-node's
``vibe.tools.oracle.tx_out_vectors``):

* ``n = 1488`` (``44 * 1488 + 28 = 65500``): accepted at versions 7 and 9;
* ``n = 1489`` (``65544``): ``DecoderErrorDeserialiseFailure "TxBody"
  (DeserialiseFailure 6071 "MultiAsset is too big to compact")`` at 7 and 9.
"""

import pytest

from pycardano.exception import DeserializeException
from pycardano.transaction import MultiAsset, TransactionBody

PID = bytes(range(28))
TXID = bytes(range(200, 232))
ADDR = b"\x60" + bytes(range(50, 78))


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


def _multi_asset(n: int, quantity: bytes = b"\x01", zeros: int = 0) -> bytes:
    """One policy, ``n`` assets named by two big-endian bytes; the last ``zeros`` are 0."""
    entries = b"".join(
        _bstr(i.to_bytes(2, "big")) + (b"\x00" if i >= n - zeros else quantity)
        for i in range(n)
    )
    return _head(5, 1) + _bstr(PID) + _head(5, n) + entries


def _body(output_ma: bytes | None = None, mint: bytes | None = None) -> bytes:
    value = (
        _uint(2_000_000)
        if output_ma is None
        else b"\x82\x1a\x00\x1e\x84\x80" + output_ma
    )
    output = b"\xa2\x00" + _bstr(ADDR) + b"\x01" + value
    pairs = [
        (_uint(0), b"\x81\x82" + _bstr(TXID) + b"\x00"),
        (_uint(1), b"\x81" + output),
        (_uint(2), _uint(200_000)),
    ]
    if mint is not None:
        pairs.append((_uint(9), mint))
    return _head(5, len(pairs)) + b"".join(k + v for k, v in pairs)


@pytest.mark.parametrize("version", [7, 9])
def test_output_at_the_bound_decodes(version):
    body = TransactionBody.from_cbor(
        _body(_multi_asset(1488)), protocol_version=version
    )
    assert sum(len(a) for a in body.outputs[0].amount.multi_asset.values()) == 1488


@pytest.mark.parametrize("version", [7, 9])
def test_output_over_the_bound_is_refused(version):
    with pytest.raises(DeserializeException, match="MultiAsset is too big to compact"):
        TransactionBody.from_cbor(_body(_multi_asset(1489)), protocol_version=version)


@pytest.mark.parametrize("version", [7, 9])
def test_mint_over_the_bound_is_refused(version):
    with pytest.raises(DeserializeException, match="MultiAsset is too big to compact"):
        TransactionBody.from_cbor(
            _body(mint=_multi_asset(1489)), protocol_version=version
        )
    TransactionBody.from_cbor(_body(mint=_multi_asset(1488)), protocol_version=version)


def test_the_bound_counts_the_pruned_map_before_version_9():
    # Below 9 zero quantities are pruned first (``decodeWithPrunning``), so 1489 assets
    # with one zero are 1488 after pruning.
    TransactionBody.from_cbor(_body(_multi_asset(1489, zeros=1)), protocol_version=7)


def test_python_construction_is_not_bounded():
    # The bound is the decoder's; building a value in Python is not a decode.
    ma = MultiAsset.from_primitive(
        {PID: {i.to_bytes(2, "big"): 1 for i in range(1489)}}
    )
    assert len(ma[PID]) == 1489


# --- reference scripts: PlutusV3 is a Conway language ---------------------------------
#
# The 11.2.4 oracle on a body whose output carries ``3: #6.24([3, flat])``:
# Babbage (version 7) ``DecoderErrorDeserialiseFailure "TxBody" (DeserialiseFailure
# 101 "Script: DecoderErrorDeserialiseFailure \"Script\" (DeserialiseFailure 17
# \"PlutusV3 isn't supported in the Babbage era\")")``; Conway (9) accepts it.

FLAT = bytes.fromhex("4d01000033222220051200120011")


def _script_ref_body(language: int) -> bytes:
    inner = b"\x82" + _uint(language) + _bstr(FLAT)
    output = (
        b"\xa3\x00"
        + _bstr(ADDR)
        + b"\x01"
        + _uint(2_000_000)
        + b"\x03\xd8\x18"
        + _bstr(inner)
    )
    return (
        b"\xa3\x00\x81\x82"
        + _bstr(TXID)
        + b"\x00\x01\x81"
        + output
        + b"\x02"
        + _uint(200_000)
    )


def test_plutus_v3_reference_script_is_refused_before_conway():
    with pytest.raises(
        DeserializeException, match="PlutusV3 isn't supported in the Babbage era"
    ):
        TransactionBody.from_cbor(_script_ref_body(3), protocol_version=7)
    body = TransactionBody.from_cbor(_script_ref_body(3), protocol_version=9)
    assert body.outputs[0].script.version == 3


@pytest.mark.parametrize("language", [1, 2])
def test_plutus_v1_v2_reference_scripts_decode_in_babbage(language):
    body = TransactionBody.from_cbor(_script_ref_body(language), protocol_version=7)
    assert body.outputs[0].script.version == language
