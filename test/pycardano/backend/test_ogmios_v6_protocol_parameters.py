import copy
import json
import pathlib

import pytest
from ogmios.statequery import QueryProtocolParameters

from pycardano.backend import ogmios_v6
from pycardano.backend.ogmios_v6 import (
    OgmiosV6ChainContext,
    _normalize_protocol_parameters_response,
)

_V7_REPLY = json.loads(
    (
        pathlib.Path(__file__).parents[2]
        / "resources"
        / "ogmios"
        / "v7_protocol_parameters.json"
    ).read_text()
)


def _v6_reply():
    reply = copy.deepcopy(_V7_REPLY)
    result = reply["result"]
    result["maxReferenceScriptsSize"] = result.pop(
        "maxReferenceScriptsSizePerTransaction"
    )
    return reply


class _FakeClient:
    rpc_version = "2.0"

    def __init__(self, reply):
        self._reply = reply
        self.sent = []
        self.query_protocol_parameters = QueryProtocolParameters(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def send(self, payload):
        self.sent.append(payload)

    def receive(self):
        return copy.deepcopy(self._reply)


def _fetch(monkeypatch, reply):
    monkeypatch.setattr(ogmios_v6, "OgmiosClient", lambda *a, **kw: _FakeClient(reply))
    ctx = OgmiosV6ChainContext.__new__(OgmiosV6ChainContext)
    ctx.host, ctx.port, ctx.path, ctx.secure = "localhost", 1337, "", False
    ctx.additional_headers = None
    return ctx._fetch_protocol_param()


class TestNormalizeProtocolParametersResponse:
    def test_v7_name_is_mapped_to_v6_name(self):
        out = _normalize_protocol_parameters_response(copy.deepcopy(_V7_REPLY))
        assert "maxReferenceScriptsSizePerTransaction" not in out["result"]
        assert out["result"]["maxReferenceScriptsSize"] == {"bytes": 204800}

    def test_v6_reply_is_unchanged(self):
        reply = _v6_reply()
        assert _normalize_protocol_parameters_response(copy.deepcopy(reply)) == reply

    def test_unknown_fields_are_dropped(self):
        reply = _v6_reply()
        reply["result"]["someFutureParameter"] = 1
        out = _normalize_protocol_parameters_response(reply)
        assert "someFutureParameter" not in out["result"]
        assert out["result"] == _v6_reply()["result"]

    @pytest.mark.parametrize(
        "reply",
        [
            {"jsonrpc": "2.0", "error": {"code": -32600, "message": "x"}, "id": None},
            {"jsonrpc": "2.0", "result": None, "id": None},
            None,
        ],
    )
    def test_replies_without_a_result_object_pass_through(self, reply):
        assert _normalize_protocol_parameters_response(reply) == reply


class TestFetchProtocolParam:
    @pytest.mark.parametrize("reply", [_V7_REPLY, _v6_reply()], ids=["v7", "v6"])
    def test_v6_and_v7_replies_give_the_same_parameters(self, monkeypatch, reply):
        params = _fetch(monkeypatch, reply)
        assert params.maximum_reference_scripts_size == {"bytes": 204800}
        assert params.min_fee_reference_scripts == {
            "base": 15.0,
            "range": 25600,
            "multiplier": 1.2,
        }
        assert params.max_tx_size == _V7_REPLY["result"]["maxTransactionSize"]["bytes"]
        assert params.protocol_major_version == _V7_REPLY["result"]["version"]["major"]
        assert set(params.cost_models) == {"PlutusV1", "PlutusV2", "PlutusV3"}

    def test_v6_and_v7_parameters_are_equal(self, monkeypatch):
        assert _fetch(monkeypatch, _V7_REPLY) == _fetch(monkeypatch, _v6_reply())
