"""dsn_ui 的 System-1 决策接口（/v1/decide）契约测试。

前端（decide.service.ts / DecisionPanel.svelte）依赖这里的响应字段，
所以契约必须被锁住：字段名、类型、错误码。

打桩：不连真实模型，用假客户端返回固定的 logprobs 分布。
"""

from __future__ import annotations

import struct
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aicf_ui import system1_api  # noqa: E402
from aicf.infra.decision.client import (  # noqa: E402
    DecisionUnavailable,
    RawDecision,
    RawSystemOne,
)


class _StubLauncher:
    def __init__(self, base_url="http://127.0.0.1:8090"):
        self.base_url = base_url
        self.running = True

    def is_running(self):
        return self.running


class _StubSpec:
    def __init__(self, model_path="/models/JEV-27B-VL.Q4_K_M.gguf", base_url="http://127.0.0.1:8090"):
        self.base_url = base_url
        self.launcher = _StubLauncher(base_url)
        self.llama_config = type("Cfg", (), {
            "model_path": model_path,
            "mmproj_path": "/models/JEV-27B-VL.mmproj.gguf",
        })()


class _StubOrchestrator:
    def __init__(self, specs):
        self._specs = specs
        self._scheduler = None

    def get_default_model(self):
        return next(iter(self._specs), None)


class _StubClient:
    model = "jev:test"

    def __init__(self, candidates=None, fail=False, answers=None, native_fail=0):
        self._candidates = candidates or {"Y": 0.9, "N": 0.1}
        self._fail = fail
        self._answers = answers or {}
        self._native_fail = native_fail
        # 记录走了哪条通道：logprobs 还是原生 /v1/systemone
        self.calls = []

    def candidates(self, messages, **kw):
        self.calls.append("logprobs")
        if self._fail:
            raise DecisionUnavailable("端点不可达")
        return RawDecision(candidates=dict(self._candidates), model="jev:test", latency_ms=12.0)

    def systemone(self, body, **kw):
        self.calls.append("systemone")
        if self._native_fail:
            raise DecisionUnavailable(
                "the model is not a decision model", status_code=self._native_fail)
        return RawSystemOne(answers=dict(self._answers), model="h2o:test", latency_ms=8.0)

    def probe(self, expect_model_path=""):
        return True, ""

    def systemone_supported(self, expect_model_path=""):
        return True, ""


def _write_native_gguf(path: Path, decision_type: str = "h2o-lightning") -> Path:
    """写一个带决策头元数据的最小 GGUF 文件。

    真实的判定依据就是 GGUF 头里的 "<arch>.decision.type"，
    所以测试也得用真的文件，不能靠名字骗过去。

    decision_type 可以换，用来测"决策模型也带文本生成"的那一类
    （上游只有 granite-switch 是这样的）。
    """

    def w_str(text: str) -> bytes:
        raw = text.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<I", 3)          # version
    out += struct.pack("<Q", 0)          # tensor count
    metadata = {
        "general.architecture": "qwen35",
        "qwen35.decision.type": decision_type,
    }
    out += struct.pack("<Q", len(metadata))
    for key, value in metadata.items():
        out += w_str(key)
        out += struct.pack("<I", 8) + w_str(value)
    path.write_bytes(bytes(out))
    return path


def _make_client(monkeypatch, *, candidates=None, fail=False, specs=None,
                 answers=None, native_fail=0):
    specs = specs or {"jev:JEV-27B-VL": _StubSpec()}
    engine = type("Engine", (), {"orchestrator": _StubOrchestrator(specs)})()
    stub = _StubClient(candidates=candidates, fail=fail, answers=answers,
                       native_fail=native_fail)

    @contextmanager
    def _fake_backend(orchestrator, model_name, *, timeout=None):
        yield stub

    monkeypatch.setattr(system1_api, "orchestrator_decision_client", _fake_backend)
    monkeypatch.setattr(
        system1_api, "scan_jev_models",
        lambda: [type("M", (), {
            "model_path": "/models/JEV-27B-VL.Q4_K_M.gguf",
            "mmproj_path": "/models/JEV-27B-VL.mmproj.gguf",
        })()],
    )

    app = FastAPI()
    system1_api.register_system1_routes(app, engine)
    client = TestClient(app)
    # 测试要看走的是哪条通道
    client.stub = stub
    return client


# ── 决策主路径 ──

def test_decide_yes_no_returns_contract_fields(monkeypatch):
    client = _make_client(monkeypatch)
    r = client.post("/v1/decide", json={
        "type": "yes_no", "question": "威胁取消订阅吗？", "state": "邮件正文"})
    assert r.status_code == 200
    body = r.json()
    assert body["type"] == "yes_no"
    assert body["answer"] is True
    assert body["probability"] == pytest.approx(0.9)
    assert set(body["distribution"]) == {"Y", "N"}
    assert body["model"] == "jev:test"
    assert body["latency_ms"] == pytest.approx(12.0)
    assert "raw_candidates" in body


def test_decide_choice_returns_label(monkeypatch):
    client = _make_client(monkeypatch, candidates={"A": 0.7, "B": 0.3})
    r = client.post("/v1/decide", json={
        "type": "choice", "question": "分派给谁？", "options": ["billing", "technical"]})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "A"
    assert body["label"] == "billing"


def test_decide_score_returns_expectation(monkeypatch):
    client = _make_client(monkeypatch, candidates={"0": 0.2, "1": 0.2, "2": 0.2, "3": 0.4})
    r = client.post("/v1/decide", json={
        "type": "score", "question": "多紧急？", "max_score": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == 3
    assert body["expectation"] == pytest.approx(1.8)


# ── 错误路径 ──

def test_decide_rejects_unknown_type(monkeypatch):
    client = _make_client(monkeypatch)
    r = client.post("/v1/decide", json={"type": "wat"})
    assert r.status_code == 400


def test_decide_rejects_choice_without_options(monkeypatch):
    client = _make_client(monkeypatch)
    r = client.post("/v1/decide", json={"type": "choice", "question": "q"})
    assert r.status_code == 400


def test_decide_rejects_unknown_model(monkeypatch):
    client = _make_client(monkeypatch)
    r = client.post("/v1/decide", json={"type": "yes_no", "model": "nope"})
    assert r.status_code == 404


def test_decide_upstream_failure_is_502(monkeypatch):
    client = _make_client(monkeypatch, fail=True)
    r = client.post("/v1/decide", json={"type": "yes_no", "question": "q"})
    assert r.status_code == 502
    assert r.json()["error"]["type"] == "upstream_error"


# ── 原生 typed-decision 通道（/v1/systemone）──

def _native_spec(tmp_path):
    """一个带决策头的模型：GGUF 头里有 qwen35.decision.type。"""
    gguf = _write_native_gguf(tmp_path / "h2o-lightning-4b-Q8_0.gguf")
    return {"h2oai/h2o-lightning-4b": _StubSpec(model_path=str(gguf))}


def test_capabilities_reports_system1_for_a_native_decision_model(monkeypatch, tmp_path):
    """原生决策模型不在 ~/qwen_weights 下，也能被认出来。"""
    client = _make_client(monkeypatch, specs=_native_spec(tmp_path))
    r = client.get("/v1/decide/capabilities?model=h2oai/h2o-lightning-4b")
    assert r.status_code == 200
    body = r.json()
    assert body["system1"] is True
    assert body["supported_types"] == ["yes_no", "choice", "score"]


def test_capabilities_reports_no_system2_for_a_decision_only_model(monkeypatch, tmp_path):
    """原生决策模型只服务 /v1/systemone —— 聊天端点是被关掉的（501）。

    所以能力探测不能对它说"也能聊天"，否则前端会把用户送进一条死路。
    """
    client = _make_client(monkeypatch, specs=_native_spec(tmp_path))
    r = client.get("/v1/decide/capabilities?model=h2oai/h2o-lightning-4b")
    body = r.json()
    assert body["system1"] is True
    assert body["system2"] is False


def test_capabilities_reports_system2_for_a_text_decision_model(monkeypatch, tmp_path):
    """granite-switch 是上游唯一"决策 + 文本"都有的决策类型。"""
    gguf = _write_native_gguf(tmp_path / "granite-switch.gguf", "granite-switch")
    specs = {"granite:switch": _StubSpec(model_path=str(gguf))}
    client = _make_client(monkeypatch, specs=specs)
    r = client.get("/v1/decide/capabilities?model=granite:switch")
    body = r.json()
    assert body["system1"] is True
    assert body["system2"] is True


def test_capabilities_reports_system2_for_an_ordinary_model(monkeypatch):
    """普通模型没有决策头，但它是能聊天的（System 2）。"""
    specs = {"gemma:3-4b": _StubSpec(model_path="/models/gemma-3-4b-it-Q4_K_M.gguf")}
    client = _make_client(monkeypatch, specs=specs)
    r = client.get("/v1/decide/capabilities?model=gemma:3-4b")
    body = r.json()
    assert body["system1"] is False
    assert body["system2"] is True


def test_decide_uses_the_native_channel_for_a_native_model(monkeypatch, tmp_path):
    client = _make_client(
        monkeypatch, specs=_native_spec(tmp_path),
        answers={"q1": {"type": "noul", "noul": 0.917}})
    r = client.post("/v1/decide", json={
        "model": "h2oai/h2o-lightning-4b",
        "type": "yes_no", "question": "威胁取消订阅吗？", "state": "邮件正文"})
    assert r.status_code == 200
    body = r.json()
    assert client.stub.calls == ["systemone"]
    assert body["type"] == "yes_no"
    assert body["answer"] is True
    assert body["probability"] == pytest.approx(0.917)
    assert body["distribution"]["Y"] == pytest.approx(0.917)
    assert body["distribution"]["N"] == pytest.approx(0.083)
    assert body["model"] == "h2o:test"


def test_decide_maps_a_native_choice_answer(monkeypatch, tmp_path):
    client = _make_client(
        monkeypatch, specs=_native_spec(tmp_path),
        answers={"q1": {"type": "choice", "choice": "A",
                        "probabilities": {"A": 0.7, "B": 0.3}}})
    r = client.post("/v1/decide", json={
        "model": "h2oai/h2o-lightning-4b", "type": "choice",
        "question": "分派给谁？", "options": ["billing", "technical"]})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "A"
    assert body["label"] == "billing"
    assert body["probability"] == pytest.approx(0.7)


def test_decide_maps_a_native_score_answer(monkeypatch, tmp_path):
    client = _make_client(
        monkeypatch, specs=_native_spec(tmp_path),
        answers={"q1": {"type": "score", "score": 1.8,
                        "probabilities": {"0": 0.2, "1": 0.2, "2": 0.2, "3": 0.4}}})
    r = client.post("/v1/decide", json={
        "model": "h2oai/h2o-lightning-4b", "type": "score",
        "question": "多紧急？", "max_score": 4})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == 3
    assert body["expectation"] == pytest.approx(1.8)


def test_decide_falls_back_to_logprobs_when_the_native_endpoint_is_missing(monkeypatch, tmp_path):
    """旧版 llama.cpp 没有 /v1/systemone（501）—— 退回 logprobs 通道。"""
    client = _make_client(
        monkeypatch, specs=_native_spec(tmp_path), native_fail=501,
        candidates={"Y": 0.9, "N": 0.1})
    r = client.post("/v1/decide", json={
        "model": "h2oai/h2o-lightning-4b",
        "type": "yes_no", "question": "q", "state": "s"})
    assert r.status_code == 200
    assert client.stub.calls == ["systemone", "logprobs"]
    assert r.json()["answer"] is True


# ── 能力探测 ──

def test_capabilities_reports_system1_for_decision_model(monkeypatch):
    client = _make_client(monkeypatch)
    r = client.get("/v1/decide/capabilities")
    assert r.status_code == 200
    body = r.json()
    assert body["system1"] is True
    assert body["supported_types"] == ["yes_no", "choice", "score"]
    assert body["max_choice_options"] == 256
    assert body["vision"] is True


def test_capabilities_disables_system1_for_plain_model(monkeypatch):
    """普通模型没有决策头 —— 概率没校准，必须报告不支持。"""
    specs = {"gemma:3-4b": _StubSpec(model_path="/models/gemma-3-4b-it-Q4_K_M.gguf")}
    client = _make_client(monkeypatch, specs=specs)
    r = client.get("/v1/decide/capabilities")
    body = r.json()
    assert body["system1"] is False
    assert body["supported_types"] == []
    assert body["max_choice_options"] == 0
