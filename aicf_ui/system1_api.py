# aicf_ui/system1_api.py
"""The System-1 decision endpoint of the dual-system hybrid model: one forward
pass that returns a calibrated probability.
#
# ## Background: why two conversation endpoints exist
#
# The JEV-27B-VL model DSN hosts is a dual-system hybrid:
#
#   * **System 2 (normal chat)** - ordinary autoregressive generation that
#     writes the answer token by token. It goes through
#     `/v1/chat/completions`, which dsn_ui has supported for a while.
#
#   * **System 1 (decision)** - a typed-decision head fused into the weights at
#     training time. Give it a closed option set and it writes the answer
#     distribution onto the probability of the next token in a single forward
#     pass, with no reasoning text.
#
# On llama.cpp the correct way to reach System 1 is to read **logprobs**, not
# the content:
#
#     max_tokens=1, logprobs=true, top_logprobs=N
#     -> choices[0].logprobs.content[0] holds the vocabulary distribution
#     -> the probabilities of the option tokens (Y/N, A/B, digits) are picked
#        out and normalized
#
# (The `POST /v1/decide` endpoint in the model card belongs to the vLLM
# serve_decide.py sidecar. llama.cpp has no such endpoint, but the logprobs
# give the same distribution.)
#
# ## What this module does
#
# Only routing: parse the request, pick a backend, hand it to
# harness/decisions, build the response.
#
# The parts:
#   * transport (HTTP, logprobs)      -> infra/decision/client.py
#   * semantics (prompt, read, confidence) -> harness/decisions/core.py
#   * process lifecycle (start, reclaim)   -> infra/resources/decision_service.py
#   * use case adapters (emotion, crisis)  -> harness/decisions/use_cases.py
#
# ## Backend selection
#
#   1. **A pool managed decision resource**, when one is registered. It is
#      started on demand and reclaimed when idle. dsn_study uses this path.
#   2. **An orchestrator managed model**, the default here. JEV is also the
#      System-2 chat model, so the user may be chatting with it and the
#      idle reaper must not stop it behind their back.
#
# ## The two channels of one decision
#
# A model that has a decision head can answer a decision in two ways:
#
#   1. **The logprobs channel** (the JEV way, and the fallback for every
#      ordinary model): generate one token and read the vocabulary
#      distribution at that position. The prompt has to push the answer
#      onto a single token, and the probability mass has to be merged
#      over the spellings of that token.
#   2. **The native channel** (llama.cpp >= 11773): the model answers a
#      typed question itself on `POST /v1/systemone` and returns the
#      answer distribution. No prompt engineering, and the probabilities
#      are the ones the decision head was trained to produce.
#
# Which one is used is decided by the **weights**, not by the name of the
# model: a GGUF that carries the metadata key `<arch>.decision.type` has
# a decision head that llama.cpp serves itself
# (`aicf/infra/decision/gguf_meta.py`). The JEV models do not carry that
# key - they are served by an older llama.cpp build - so they keep using
# the logprobs channel, and so does every ordinary model (gemma and
# friends): their logprobs are not calibrated, so they are reported as
# "no decision head" at all.
#
# If the native channel is not there anyway (an old server answers 501,
# or the route does not exist at all), the logprobs channel takes over.
#
# ## The contract
#
#     POST /v1/decide              one decision entry point (type: yes_no | choice | score)
#     GET  /v1/decide/capabilities probe whether the model can decide
#
# Request body (type=yes_no):
#     {
#       "model": "jev-27b-vl",          # optional, the default model otherwise
#       "type": "yes_no",
#       "state": "the email body ...",  # or "messages": [...]
#       "question": "does this email threaten to cancel the subscription?",
#       "image_url": "data:image/png;base64,..."   # optional, for image decisions
#     }
#
# Response:
#     {
#       "type": "yes_no",
#       "answer": true,
#       "probability": 0.9170,
#       "distribution": {"Y": 0.9170, "N": 0.0830},
#       "raw_candidates": {"Y": 0.9170, "N": 0.0829, "Yes": 0.0003},
#       "model": "jev-27b-vl",
#       "latency_ms": 412
#     }
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from aicf.harness.decisions.core import (
    SYSTEMONE_QUESTION_ID,
    DecisionError,
    DecisionRequest,
    build_messages,
    build_systemone_request,
    interpret,
    interpret_systemone,
)
from aicf.infra.decision.backends import orchestrator_decision_client
from aicf.infra.decision.client import DecisionUnavailable
from aicf.infra.decision.gguf_meta import decision_type, has_decision_head
from aicf.infra.decision.jev import scan_jev_models

logger = logging.getLogger("DSNUISystem1")

#: The decision types System-1 supports.
SUPPORTED_TYPES = ("yes_no", "choice", "score")

#: The decision types that also generate text (System 2).
#:
#: A native decision model is served on ``POST /v1/systemone``, and for
#: every decision type but granite-switch the chat endpoint is closed
#: (HTTP 501). Upstream's table is
#: ``server_model_output_modalities`` in ``tools/server/server-common.cpp``.
DECISION_TYPES_WITH_TEXT = frozenset({"granite-switch"})

#: A choice question supports up to 256 options (double letter labels).
MAX_CHOICE_OPTIONS = 256


def register_system1_routes(app, engine) -> None:
    """Mount the System-1 decision routes on the FastAPI app."""

    # -- backend selection --

    def _resolve_model(model_name: Optional[str]) -> tuple[str, Any]:
        """Resolve the model name and its spec in the orchestrator."""
        orch = engine.orchestrator
        name = model_name or orch.get_default_model()
        if not name:
            raise HTTPException(status_code=400, detail="no model given and no default model")
        spec = orch._specs.get(name)
        if spec is None:
            raise HTTPException(status_code=404, detail=f"no such model: {name}")
        return name, spec

    def _is_decision_model(spec) -> bool:
        """Whether the model carries a decision head.

        Two ways to answer yes:

        1. **The weights say so.** A GGUF that carries the metadata key
           ``<arch>.decision.type`` has a decision head: llama.cpp reads
           that key when it loads the model and serves the typed decision
           itself. This is the principled test - it looks at the weight
           file, not at the name of the registry entry and not at the
           directory the weights live in.
        2. **The JEV family.** The JEV models are served by an older
           llama.cpp build that has no native decision endpoint, but they
           answer a decision through the logprobs channel all the same.
           They are found by scanning the JEV model root, and auxiliary
           files (the projector, drafts, qlora derivatives) do not count.

        The JEV scan is kept because the JEV weights do not carry the
        metadata key: their decision head is in the weights but not in
        the metadata.
        """
        cfg = getattr(spec, "llama_config", None)
        model_path = getattr(cfg, "model_path", None)
        if not model_path:
            return False
        for m in scan_jev_models():
            if os.path.abspath(m.model_path) == os.path.abspath(model_path):
                return True
        return has_decision_head(model_path)

    def _is_native_decision_model(spec) -> bool:
        """Whether the model answers typed decisions itself.

        The native endpoint (``POST /v1/systemone``) is served by
        llama.cpp >= 11773 exactly for the models whose metadata declares
        a decision type, so the GGUF header is the signal. The JEV models
        are **not** native: they run on an older build and keep using the
        logprobs channel.
        """
        cfg = getattr(spec, "llama_config", None)
        model_path = getattr(cfg, "model_path", None)
        if not model_path:
            return False
        return decision_type(model_path) is not None

    def _serves_text(spec) -> bool:
        """Whether the model can also generate text (System 2).

        A native decision model is served by llama.cpp on
        ``POST /v1/systemone`` and, for every decision type except
        granite-switch, **not** on the chat endpoint: the server answers
        a chat request with HTTP 501 ("This model is a decision model
        without text generation, use /v1/systemone").

        Upstream's own table is ``server_model_output_modalities`` in
        ``tools/server/server-common.cpp``: every decision type maps to
        ``{"decisions"}`` and only granite-switch maps to
        ``{"text", "decisions"}``. That table is mirrored here, so the
        capabilities endpoint does not claim a chat model that the
        server would refuse.

        An ordinary model (no decision head) still serves text - that is
        what System 2 is.
        """
        cfg = getattr(spec, "llama_config", None)
        model_path = getattr(cfg, "model_path", None)
        if not model_path:
            return True
        dtype = decision_type(model_path)
        if dtype is None:
            return True
        # The decision types that also generate text.
        return dtype in DECISION_TYPES_WITH_TEXT

    def _decide(client, dreq: DecisionRequest, *, native: bool):
        """Run one decision over the best channel the model supports.

        The native channel answers first when the model has one, because
        its probabilities are the ones the decision head was trained to
        produce. The logprobs channel is the fallback: it is the only
        channel for the JEV models and for every ordinary model, and it
        takes over when the running server does not serve native
        decisions (an old llama.cpp build answers 501, an old one without
        the route answers 404).
        """
        if native:
            body = build_systemone_request(dreq)
            try:
                raw = client.systemone(body)
            except DecisionUnavailable as e:
                if e.status_code not in (404, 501):
                    raise
                logger.info("原生决策端点不可用（%s），回退到 logprobs 通道", e)
            else:
                answer = raw.answers.get(SYSTEMONE_QUESTION_ID)
                if not answer:
                    raise DecisionError("the upstream returned no answer")
                return interpret_systemone(
                    answer, dreq, model=raw.model, latency_ms=raw.latency_ms)

        raw = client.candidates(build_messages(dreq), image_url=dreq.image_url or "")
        return interpret(raw.candidates, dreq, model=raw.model, latency_ms=raw.latency_ms)

    # -- routes --

    @app.get("/v1/decide/capabilities")
    async def decide_capabilities(model: Optional[str] = None):
        """Probe whether the model can serve a decision.

        It does not answer True unconditionally: only a model with a decision
        head (JEV and friends) returns probabilities with any calibration.
        An ordinary model returns logprobs too, but they are not calibrated.
        """
        try:
            name, spec = _resolve_model(model)
        except HTTPException as e:
            return JSONResponse(status_code=e.status_code, content={"error": e.detail})

        cfg = getattr(spec, "llama_config", None)
        vision = bool(getattr(cfg, "mmproj_path", None)) if cfg is not None else False
        launcher = getattr(spec, "launcher", None)
        endpoint = (getattr(launcher, "base_url", None)
                    or getattr(spec, "base_url", None) or "")

        # Whether the model also serves text (System 2). A native decision
        # model usually does not: llama.cpp closes its chat endpoint.
        system2 = _serves_text(spec)

        if not _is_decision_model(spec):
            return {
                "model": name,
                "endpoint": endpoint,
                "system1": False,
                "system1_reason": "this model has no decision head "
                                   "(neither the JEV family nor a GGUF with a decision type)",
                "system2": system2,
                "vision": vision,
                "supported_types": [],
                "max_choice_options": 0,
                "note": "System-1 needs a model with a fused typed-decision head",
            }

        # The model is running: probe it for real (identity check plus
        # logprobs). A model with a native decision endpoint is probed on
        # that endpoint instead - it does not answer a logprobs request
        # with a decision, it answers a typed question.
        running = bool(launcher is not None and launcher.is_running())
        if running:
            try:
                with orchestrator_decision_client(
                        engine.orchestrator, name, timeout=10) as client:
                    if _is_native_decision_model(spec):
                        ok, reason = client.systemone_supported(
                            expect_model_path=getattr(cfg, "model_path", "") or "")
                        if not ok:
                            # The running server does not serve native
                            # decisions: the logprobs channel may still work.
                            ok, reason = client.probe(
                                expect_model_path=getattr(cfg, "model_path", "") or "")
                    else:
                        ok, reason = client.probe(
                            expect_model_path=getattr(cfg, "model_path", "") or "")
            except DecisionUnavailable as e:
                # reason 随状态响应回给客户端，只透出异常类名
                ok, reason = False, "System-1 模型不可用"
        else:
            # Not running: the model starts on demand through the scheduler
            # lease, so no probe here. Probing would load 16GB of weights for
            # nothing.
            ok, reason = True, "the model is not loaded yet (it starts on the first decision)"

        return {
            "model": name,
            "endpoint": endpoint,
            "system1": ok,
            "system1_reason": reason or None,
            "system2": system2,
            "vision": vision,
            "supported_types": list(SUPPORTED_TYPES) if ok else [],
            "max_choice_options": MAX_CHOICE_OPTIONS if ok else 0,
            "note": "System-1 reads the probability distribution of a single forward "
                    "pass and generates no reasoning text"
            if ok else "this model cannot provide the logprobs a decision needs",
        }

    @app.post("/v1/decide")
    async def decide(req: Request):
        """The System-1 decision endpoint.

        One forward pass, with a calibrated probability and no chain of thought.
        """
        try:
            body = await req.json()
        except Exception:
            raise HTTPException(status_code=400, detail="the request body is not valid JSON")
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="the request body must be a JSON object")

        dtype = str(body.get("type") or "yes_no").strip().lower()
        if dtype not in SUPPORTED_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported decision type: {dtype} "
                        f"(pick one of {' / '.join(SUPPORTED_TYPES)})",
            )

        name, spec = _resolve_model(body.get("model"))

        dreq = DecisionRequest(
            type=dtype,
            state=body.get("state") or body.get("text") or "",
            question=body.get("question") or "",
            options=body.get("options"),
            max_score=body.get("max_score", 5),
            model=name,
            image_url=body.get("image_url") or "",
            instruction=body.get("instruction") or "",
            messages=body.get("messages"),
        )
        try:
            dreq.validate()
        except DecisionError as e:
            raise HTTPException(status_code=400, detail=str(e))

        try:
            with orchestrator_decision_client(
                    engine.orchestrator, name, timeout=600) as client:
                result = _decide(
                    client, dreq, native=_is_native_decision_model(spec))
        except DecisionUnavailable as e:
            logger.warning("the System-1 decision failed: model=%s err=%s", name, e)
            return JSONResponse(
                status_code=502,
                content={"error": {"type": "upstream_error", "message": "System-1 决策不可用"}},
            )
        except DecisionError as e:
            raise HTTPException(status_code=400, detail=str(e))

        payload = result.to_dict()
        payload["model"] = payload.get("model") or name
        return payload

    logger.info("the System-1 decision API is enabled: GET /v1/decide/capabilities, POST /v1/decide")
