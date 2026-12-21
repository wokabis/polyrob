"""Generic, spec-parameterized LLM clients.

Two clients carry every ProviderSpec that names no bespoke class:

- ``OpenAICompatClient`` — any OpenAI-compatible ``/chat/completions`` endpoint
  (Ollama, LM Studio, vLLM, SGLang, llama.cpp, LiteLLM, Groq, Together,
  Fireworks, corporate gateways). Rides ``OpenRouterClient``'s transport with
  credentials/base URL/headers taken from the spec — the same subclass move
  ``NvidiaClient`` already proved out, parameterized instead of hardcoded.
- ``AnthropicCompatClient`` — any Anthropic-``/v1/messages``-compatible endpoint
  reached with a non-Anthropic credential (z.ai GLM Coding Plan; later a Claude
  subscription OAuth bearer). Rides ``AnthropicClient``.

Both derive their provider name from the service name (``{provider}_client`` —
the convention ``create_llm_client`` uses) and read their config block from
``BotConfig.get_llm_config()`` (populated for user-declared providers via
``profiles.extra_llm_config_blocks``).

This module is imported lazily (inside ``create_llm_client``) so the provider
SDKs it drags in never load at CLI entry-point import time. ⚠️
``AnthropicCompatClient`` lives in ``modules/llm/compat_anthropic.py`` because
its base class imports the ``anthropic`` SDK at module level, which is an extra, and an
OpenAI-compatible deployment must not need it.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from modules.llm.llm_client import LLMClient
from modules.llm.llm_client_registry import get_default_model
from modules.llm.model_registry import get_model_config
from modules.llm.openrouter_client import OpenAIWireSeat
from modules.llm.provider_spec import (
    NO_KEY_SENTINEL as _NO_KEY_SENTINEL,
    AuthType,
    ProviderSpec,
    get_spec,
)
from core.config import BotConfig
from core.exceptions import ServiceError


def _provider_from_service_name(name: str) -> str:
    return name[: -len("_client")] if name.endswith("_client") else name


def _spec_for(name: str) -> ProviderSpec:
    provider = _provider_from_service_name(name)
    spec = get_spec(provider)
    if spec is None:
        raise ServiceError(f"No ProviderSpec registered for '{provider}'")
    return spec


def _resolve_key(spec: ProviderSpec, cfg: Dict) -> Optional[str]:
    """The credential for *spec*: config block first, then its env-var chain.

    The chain matters — a provider that publishes several names (z.ai's
    GLM_API_KEY / ZAI_API_KEY / Z_AI_API_KEY) must not fail to construct just
    because the user set the alias rather than the primary.
    """
    key = cfg.get("api_key")
    if not key:
        _name, key = spec.resolve_env_key()
    if not key and spec.auth_type is AuthType.NONE:
        key = _NO_KEY_SENTINEL
    return key


_KEYLESS_OPENAI_CLASS = None


def _keyless_async_openai():
    """An AsyncOpenAI subclass that sends NO Authorization header.

    The OpenAI SDK requires a non-empty api_key and normally derives an
    Authorization: Bearer header from it. Keyless gateways (Kilo, OVHcloud, ...)
    reject even a sentinel Bearer, so override the auth_headers property to {}.
    Loaded lazily so the SDK is still imported only when a client is built.
    """
    global _KEYLESS_OPENAI_CLASS
    if _KEYLESS_OPENAI_CLASS is None:
        from openai import AsyncOpenAI

        class _KeylessAsyncOpenAI(AsyncOpenAI):
            @property
            def auth_headers(self) -> Dict[str, str]:
                return {}

            # openai>=3 builds request headers through _auth_headers(security),
            # not the auth_headers property, so override both. It also insists
            # on an auth header unless one is explicitly omitted per request;
            # skipping validation is the clean way to send none at all.
            def _auth_headers(self, security) -> Dict[str, str]:
                return {}

            def _validate_headers(self, headers, custom_headers) -> None:
                return None

        _KEYLESS_OPENAI_CLASS = _KeylessAsyncOpenAI
    return _KEYLESS_OPENAI_CLASS


class OpenAICompatClient(OpenAIWireSeat):
    """OpenAI-compatible chat-completions client driven by a ProviderSpec."""

    def __init__(self, config: BotConfig, name: str):
        # Skip OpenRouterClient.__init__ (it reads the 'openrouter' config block);
        # call the grandparent LLMClient initializer directly (NvidiaClient pattern).
        LLMClient.__init__(self, config=config, name=name)
        self._client = None
        self._spec = _spec_for(name)

        cfg = config.get_llm_config().get(self._spec.name, {}) or {}
        self.api_key = _resolve_key(self._spec, cfg)
        self._credential_source = cfg.get("credential_source", "env")
        self.model_type = cfg.get("model") or get_default_model(self._spec.name)

        # OpenRouter attribution headers don't apply; spec headers ride
        # _get_openrouter_headers below.
        self.site_url = ""
        self.site_name = ""

        self.max_tokens = get_model_config(self.model_type).max_completion_tokens
        self.supports_vision = self._resolve_supports_vision()
        self.temperature = 0.7

    def _supports_tools(self) -> bool:
        if not self._spec.supports_native_tools:
            return False
        return super()._supports_tools()

    def _profile_base_url(self) -> Optional[str]:
        # api_key is passed so a key-prefix rule can redirect the host
        # (a Kimi Code key must not go to the legacy platform endpoint).
        return self._spec.resolved_base_url(api_key=self.api_key)

    def _validate_llm_config(self) -> None:
        if self._spec.auth_type is AuthType.NONE:
            return
        if not self.api_key or self.api_key == _NO_KEY_SENTINEL:
            hint = f" (set {self._spec.env_key})" if self._spec.env_key else ""
            raise ServiceError(f"{self._spec.display_name} API key not provided{hint}")

    async def _validate_connection(self) -> None:
        # Keyless endpoints have no credential to validate, and a startup probe
        # only burns their small free quota (Pollinations allows one reply per
        # 45s; OVHcloud rate-limits bursts). Build the SDK and let the first real
        # turn surface any provider error.
        if self._spec.auth_type is AuthType.NONE:
            if not self._client:
                await self._setup_client()
            return
        await super()._validate_connection()

    async def _setup_client(self) -> None:
        from openai import AsyncOpenAI
        kwargs = {"api_key": self.api_key or _NO_KEY_SENTINEL}
        base_url = self._profile_base_url()
        if base_url:
            kwargs["base_url"] = base_url
        headers = self._spec.headers()
        if headers:
            kwargs["default_headers"] = headers
        if self._spec.auth_type is AuthType.NONE:
            # Keyless providers must receive NO Authorization header: the OpenAI
            # SDK requires a non-empty api_key but would otherwise send
            # "Bearer not-needed", which Kilo and OVHcloud reject with 401/403.
            # Explicit Omit() tells openai>=3 the header is deliberately absent.
            from openai import omit
            kwargs["default_headers"] = {**(kwargs.get("default_headers") or {}),
                                         "Authorization": omit}
            self._client = _keyless_async_openai()(**kwargs, **self._sdk_limits())
        else:
            self._client = AsyncOpenAI(**kwargs, **self._sdk_limits())

    def _get_openrouter_headers(self) -> Dict[str, str]:
        return self._spec.headers()

    def request_extras(self, request_params: Dict[str, Any],
                       max_tokens: Optional[int] = None) -> Dict[str, Any]:
        """Keep generic OpenAI-compatible wire payloads free of OpenRouter extras.

        The inherited OpenRouter extras add ``extra_body.usage.include`` (and
        routing/reasoning blocks) that strict generic gateways reject —
        Pollinations answers `usage: {include: true}` with 400 "Invalid model
        or alias". Only stamp the request for billing/observability; DeepSeek
        overrides this the same way.
        """
        from modules.llm.prefix_stamp import stamp_request
        stamp_request(request_params)
        return request_params

