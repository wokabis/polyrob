"""OpenAI-compatible /v1 router. Gated; mounted by app.py only
when OPENAI_COMPAT_API_ENABLED is on. Reuses POLYROB auth (request.state.user_id),
per-request billing, and the tool-light chat agent (chat_once)."""
import asyncio
import json
import logging
import time

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from api.dependencies import get_user_id
from api.openai_compat.model_map import map_model
from api.openai_compat.models import (ChatCompletionRequest, ChatCompletionResponse,
                                       ImageGenerationRequest, ModelsListResponse, _ModelCard)
from api.payment_verification import verify_payment_for_request

logger = logging.getLogger(__name__)
router = APIRouter(tags=["openai-compatible"])


class _OpenAICompatError(Exception):
    """Provider error that /v1 should return as an OpenAI-shaped JSON error."""

    def __init__(self, status_code: int, message: str, error_type: str = "api_error"):
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_type = error_type



def _estimate_tokens(text: str, model: str = "gpt-4o") -> int:
    """Estimate token count using model registry when available, with fallback."""
    if not text:
        return 0
    try:
        from modules.llm.token_counter import count_tokens
        return count_tokens(text, model)
    except Exception:
        # Fallback to character-based estimation
        return max(1, len(text) // 4)


def openai_compat_enabled() -> bool:
    """Whether the OpenAI-compatible /v1 surface is mounted (default OFF)."""
    from core.env import bool_env
    return bool_env("OPENAI_COMPAT_API_ENABLED", False)


def _get_container():
    from core.container import DependencyContainer
    return DependencyContainer.get_instance()


def _chat_once_accepts(param: str, agent) -> bool:
    """Whether the agent's ``chat_once`` takes ``param`` (B18).

    Feature-detected rather than assumed: the seam lives in the agents tier and
    gains parameters over time. A ``**kwargs``-taking implementation counts as
    accepting anything.
    """
    import inspect

    try:
        sig = inspect.signature(agent.chat_once)
    except (TypeError, ValueError):
        return False
    if param in sig.parameters:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD
               for p in sig.parameters.values())


def _last_user_message(req: ChatCompletionRequest):
    for m in reversed(req.messages):
        if m.role == "user" and ((m.content or "").strip() or m.non_text_parts):
            return m
    return None


def _last_user_text(req: ChatCompletionRequest) -> str:
    m = _last_user_message(req)
    return m.content if m is not None else ""


def _sse_data(payload: dict) -> str:
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"


#: 019 P4: seconds between SSE keep-alive comments while chat_once runs.
#: Comment frames (": ...") are SSE-spec-legal and ignored by OpenAI SDK
#: parsers; they stop client/proxy idle timeouts on long agent turns.
STREAM_KEEPALIVE_SEC = 15.0

#: Seconds between client-disconnect checks while a NON-streamed turn runs.
DISCONNECT_POLL_SEC = 1.0


async def _run_until_disconnect(request: Request, run):
    """Await ``run()`` unless the client goes away first; then cancel the turn.

    A non-streamed turn used to keep running (and reserving credits) after the
    caller had closed the connection; the streamed path already cancels."""
    task = asyncio.create_task(run())
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=DISCONNECT_POLL_SEC)
            if done:
                return task.result()
            if await request.is_disconnected():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                logger.info("openai-compat: client disconnected; the turn was cancelled")
                raise HTTPException(status_code=499, detail="client closed the request")
    except asyncio.CancelledError:
        task.cancel()
        raise


async def _stream_chat_completion(*, chat_id: str, created: int, model: str, reply: str,
                                  usage: dict = None):
    """Emit OpenAI-compatible SSE chunks.

    The underlying chat_once API returns one complete reply today, so this is basic
    streaming compatibility rather than provider token streaming.

    API15: ``usage`` (set when the caller sent ``stream_options.include_usage``)
    adds OpenAI's final usage chunk — ``choices: []`` plus ``usage`` — before
    ``[DONE]``.
    """
    yield _sse_data({
        "id": chat_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
    })
    if reply:
        yield _sse_data({
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"content": reply}, "finish_reason": None}],
        })
    yield _sse_data({
        "id": chat_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    })
    if usage is not None:
        yield _sse_data({
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [],
            "usage": usage,
        })
    yield "data: [DONE]\n\n"


def _stream_error_frames(message: str):
    """API14: a failed streamed turn as OpenAI's in-stream ERROR event.

    The headers already committed a 200, so the failure travels in the body.
    It used to be sent as assistant CONTENT with ``finish_reason: "stop"`` —
    a client stored "[error] …" as the model's answer. The OpenAI SDK raises
    an ``APIError`` on a data frame carrying ``error``.
    """
    yield _sse_data({"error": {"message": message, "type": "server_error",
                               "param": None, "code": "agent_turn_failed"}})
    yield "data: [DONE]\n\n"


def _wants_stream_usage(body: ChatCompletionRequest) -> bool:
    opts = (body.model_extra or {}).get("stream_options")
    return isinstance(opts, dict) and bool(opts.get("include_usage"))


@router.post("/v1/chat/completions")
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    user_id: str = Depends(get_user_id),
):
    """One agent turn, in OpenAI's shape.

    ⚠️ SINGLE-TURN (B18): only the LAST user message runs. POLYROB keeps its
    own per-session history keyed on `user`/`user_id`, so replaying a
    client-side transcript would duplicate it; `system` messages are NOT
    applied — the agent's system prompt comes from its own identity and skills.
    Documented in `docs/guide/api.md`.
    """
    await verify_payment_for_request(request, cost_credits=1)  # raises 402 if unpaid

    # B18: refuse a parameter we cannot honour, with the reason, instead of
    # dropping it. A caller who sent `tools` or `response_format` and got prose
    # back had no way to tell the instruction was discarded.
    unsupported = body.unsupported_fields()
    if unsupported:
        raise HTTPException(
            status_code=400,
            detail=("unsupported request parameter(s) — "
                    + body.unsupported_reason()),
        )

    # API13: a non-text part (image, audio, file) in the turn that RUNS is
    # refused with its type — never silently dropped from the request.
    last = _last_user_message(body)
    if last is not None and last.non_text_parts:
        raise HTTPException(
            status_code=400,
            detail=("unsupported content part type(s) — "
                    + ", ".join(sorted(set(last.non_text_parts)))
                    + ": this endpoint carries text parts only"),
        )

    text = _last_user_text(body)
    if not text:
        raise HTTPException(status_code=400, detail="no user message provided")

    container = _get_container()
    agent = container.get_agent("task_agent") if container else None
    if not agent or not hasattr(agent, "chat_once"):
        raise HTTPException(status_code=503, detail="agent unavailable")

    chat_id = body.user or user_id
    # B3: route body.model per request. map_model() never raises — an unknown
    # model with no provider slug/prefix falls back to the env-resolved
    # default provider (model string kept verbatim) — so this never 400s.
    provider, model = map_model(body.model) if body.model else (None, None)
    response_id = f"chatcmpl-{int(time.time()*1000)}"
    created = int(time.time())

    async def _run_direct_provider_chat() -> str:
        """One plain chat call against a keyless provider, bypassing the agent loop.

        The free keyless endpoints are intentionally small-prompt / tiny-model
        services: Pollinations rejects the agent's ~10k-token system prompt with
        HTTP 413 and a 0.8B model cannot drive the JSON action loop. The
        OpenAI-compatible surface is already single-turn (only the last user
        message runs), so call the provider directly with a compact payload.
        """
        llm = container.get_service("llm") if container else None
        if llm is None:
            raise _OpenAICompatError(503, "LLM manager unavailable", "service_unavailable")
        # Pollinations' free textual model is advertised as openai-fast with
        # `openai` as an alias, but alias expansion has intermittently returned
        # an invalid internal id (`openai/gpt-6-luna:classic`). Call the
        # working canonical id for both public names.
        effective_model = "openai-fast" if provider == "pollinations" else model
        try:
            client = await llm._create_isolated_client(provider, effective_model)
        except Exception as exc:
            logger.warning("openai-compat direct client build failed for %s/%s: %s",
                           provider, effective_model, exc)
            raise _OpenAICompatError(
                503, f"{provider}: provider unavailable", "service_unavailable")
        if client is None:
            raise _OpenAICompatError(
                503, f"model provider '{provider}' unavailable", "service_unavailable")
        try:
            attempts = 3 if provider == "pollinations" else 1
            reply = ""
            for attempt in range(attempts):
                try:
                    reply = await client.generate_response(
                        messages=[{"role": "user", "content": text}],
                        system="You are Polyrob, a helpful AI assistant. Answer the user directly.",
                        temperature=body.temperature,
                        max_tokens=2048,
                    )
                    break
                except Exception as exc:
                    # Pollinations' free pool intermittently routes to a stale
                    # node that rejects the openai-fast alias as an invalid
                    # internal id; another attempt normally lands on a healthy
                    # node. Only this harmless 400 is retried (never a 402/429).
                    if (provider == "pollinations" and attempt + 1 < attempts
                            and "invalid model or alias" in str(exc).lower()):
                        logger.info("openai-compat pollinations stale node; retrying (%d/%d)",
                                    attempt + 1, attempts)
                        await asyncio.sleep(0.75 * (attempt + 1))
                        continue
                    raise
            return str(reply or "")
        except Exception as exc:
            from core.exceptions import LLMContextLengthError, LLMRateLimitError
            logger.warning("openai-compat direct chat failed for %s/%s: %s",
                           provider, effective_model, exc)
            if (isinstance(exc, LLMRateLimitError)
                    or "rate limit" in str(exc).lower()
                    or "FREE_LIMIT" in str(exc)):
                status, kind, reason = 429, "rate_limit_error", "provider rate limit exceeded"
            elif isinstance(exc, LLMContextLengthError):
                status, kind, reason = 400, "invalid_request_error", "prompt too long for provider"
            else:
                status, kind, reason = 502, "api_error", f"provider request failed ({type(exc).__name__})"
            raise _OpenAICompatError(
                status, f"{provider}: {reason} (ref {response_id})", kind)
        finally:
            try:
                await client.cleanup()
            except Exception:
                logger.debug("openai-compat direct client cleanup failed", exc_info=True)

    _KEYLESS_DIRECT_PROVIDERS = frozenset({
        "kilo-free", "pollinations", "apisfreellm", "vlm-gateway", "ovhcloud",
    })

    # B18: `temperature` used to be parsed and then never passed anywhere — a
    # caller asking for temperature=0 got the agent's default sampling and no
    # sign the request had been dropped. Thread it when the chat seam accepts
    # one; refuse with the reason when it does not.
    chat_kwargs = {}
    if body.temperature is not None:
        if _chat_once_accepts("temperature", agent):
            chat_kwargs["temperature"] = body.temperature
        else:
            raise HTTPException(
                status_code=400,
                detail=("unsupported request parameter(s) — 'temperature': this "
                        "build's agent chat seam does not accept a per-request "
                        "temperature; omit the field to use the agent's "
                        "configured sampling"),
            )

    async def _run_chat() -> str:
        if provider in _KEYLESS_DIRECT_PROVIDERS:
            return await _run_direct_provider_chat()
        reply = await agent.chat_once(
            user_id=user_id, text=text, chat_id=chat_id, provider=provider,
            model=model, **chat_kwargs,
        )
        return str(reply or "")

    if body.stream:
        # 019 P4: chat_once buffers the WHOLE reply (true token streaming is
        # deferred to 019 P5), so the SSE body used to start only after the
        # turn finished — a multi-minute agent turn hit client/proxy idle
        # timeouts. Run chat_once concurrently and emit keep-alive comments
        # while it works; an error after headers surfaces as a final content
        # chunk (the stream already committed a 200).
        async def _stream_with_keepalive():
            chat_task = asyncio.create_task(_run_chat())
            try:
                while True:
                    try:
                        reply = await asyncio.wait_for(
                            asyncio.shield(chat_task), timeout=STREAM_KEEPALIVE_SEC
                        )
                        break
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
            except asyncio.CancelledError:
                chat_task.cancel()
                raise
            except Exception as e:
                ref = f"{response_id}"
                logger.error(f"openai-compat streamed chat failed (ref {ref}): {e}",
                             exc_info=True)
                for frame in _stream_error_frames(
                        f"agent turn failed ({type(e).__name__}); reference {ref}"):
                    yield frame
                return
            usage = None
            if _wants_stream_usage(body):
                p_tok = _estimate_tokens(text, model=body.model)
                c_tok = _estimate_tokens(reply, model=body.model)
                usage = {"prompt_tokens": p_tok, "completion_tokens": c_tok,
                         "total_tokens": p_tok + c_tok, "estimated": True}
            async for chunk in _stream_chat_completion(
                chat_id=response_id, created=created, model=body.model, reply=reply,
                usage=usage,
            ):
                yield chunk

        return StreamingResponse(
            _stream_with_keepalive(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        reply = await _run_until_disconnect(request, _run_chat)
    except _OpenAICompatError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {
                "message": exc.message,
                "type": exc.error_type,
                "code": exc.status_code,
            }},
        )
    # Use actual token counts when available, with fallback to estimation
    prompt_tokens = _estimate_tokens(text, model=body.model)
    completion_tokens = _estimate_tokens(reply, model=body.model)
    # body.model is echoed back verbatim (OpenAI-compat contract) even though
    # routing above used the mapped (provider, model) pair — see map_model().
    return ChatCompletionResponse.build(
        id=response_id, created=created,
        model=body.model, reply=reply,
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
    ).model_dump()


@router.get("/v1/models")
async def list_models(user_id: str = Depends(get_user_id)):
    """Spec-registry-derived model cards (UX assessment 2026-08-07, Q6).

    One card per initializable provider's effective default (honors
    the operator's ``DEFAULT_MODEL`` / a spec's ``default_model``) plus every
    spec-declared model — so a providers.yaml row is *discoverable*, not just
    routable, and a non-initializable provider is never advertised. Falls open to the DEFAULT_MODELS policy table on a registry fault.
    """
    from modules.llm.llm_client_registry import DEFAULT_MODELS, get_default_model

    cards = []
    try:
        from modules.llm.provider_spec import get_specs

        seen = set()
        for s in get_specs():
            if not s.initializable:
                continue
            default = get_default_model(s.name)
            for m in ([default] if default else []) + list(s.models):
                slug = f"{s.name}/{m}"
                if slug not in seen:
                    seen.add(slug)
                    cards.append(_ModelCard(id=slug))
    except Exception:
        cards = [_ModelCard(id=f"{prov}/{model}") for prov, model in DEFAULT_MODELS.items()]
    return ModelsListResponse(data=cards).model_dump()


@router.post("/v1/images/generations")
async def generate_images(
    body: ImageGenerationRequest,
    request: Request,
    user_id: str = Depends(get_user_id),
):
    """OpenAI-compatible text-to-image generation backed by Pollinations (keyless).

    Pollinations serves images at GET https://image.pollinations.ai/prompt/{prompt}
    (JPEG). Returns b64_json by default, or the direct image URL when
    response_format == "url".
    """
    await verify_payment_for_request(request, cost_credits=1)
    prompt = (body.prompt or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt is required")
    if body.n < 1 or body.n > 4:
        raise HTTPException(status_code=400, detail="n must be between 1 and 4")
    if body.response_format not in ("b64_json", "url"):
        raise HTTPException(status_code=400, detail="response_format must be b64_json or url")

    from urllib.parse import quote
    width = height = None
    if body.size and "x" in body.size.lower():
        try:
            w, h = body.size.lower().split("x", 1)
            width, height = int(w), int(h)
            if not (64 <= width <= 2048 and 64 <= height <= 2048):
                raise ValueError
        except Exception:
            raise HTTPException(status_code=400, detail="size must be WIDTHxHEIGHT (64..2048)")

    base = "https://image.pollinations.ai/prompt/" + quote(prompt, safe="")
    params = {}
    if width and height:
        params["width"] = width
        params["height"] = height

    data = []
    if body.response_format == "url":
        url = base + (("?" + "&".join(f"{k}={v}" for k, v in params.items())) if params else "")
        for _ in range(body.n):
            data.append({"url": url})
    else:
        import base64
        import httpx
        async with httpx.AsyncClient(timeout=90.0, follow_redirects=True) as client:
            for i in range(body.n):
                try:
                    # vary seed per image so n > 1 returns distinct results
                    req_params = dict(params)
                    if body.n > 1:
                        req_params["seed"] = int(time.time() * 1000) % 2147483647 + i
                    resp = await client.get(base, params=req_params)
                    resp.raise_for_status()
                    if not resp.headers.get("content-type", "").startswith("image/"):
                        raise RuntimeError(
                            f"unexpected content-type {resp.headers.get('content-type')!r}"
                        )
                    data.append({"b64_json": base64.b64encode(resp.content).decode("ascii")})
                except Exception as exc:
                    logger.error("Pollinations image generation failed: %s", exc)
                    raise HTTPException(status_code=502,
                                        detail=f"image generation failed: {type(exc).__name__}")
    return {"created": int(time.time()), "data": data}
