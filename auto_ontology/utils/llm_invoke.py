# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLM client construction and structured-output invocation wrappers."""

import contextlib
import logging
import os
import random
import threading
import time
import weakref
from typing import Iterator, Type, TypeVar
from urllib.parse import urlparse

import requests as _requests
from langchain_core.language_models import BaseChatModel
from openai import LengthFinishReasonError
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from auto_ontology.utils.model_config import resolve

logger = logging.getLogger(__name__)


class StrictLLMOutputModel(BaseModel):
    """Base for LLM structured-output schemas.

    Forbids genuine hallucinated fields (``extra="forbid"``) but first strips any
    key starting with ``$`` — some models leak tool-calling metadata (e.g. a stray
    ``$FUNCTION_NAME`` field echoing the tool name) into the arguments payload,
    which would otherwise fail validation and burn all retry attempts even though
    the real data is fine. Opt a schema into this by inheriting from it instead of
    ``BaseModel``.
    """

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _strip_provider_artifact_keys(cls, data):
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if not k.startswith("$")}
        return data


RETRY_MAX_ATTEMPTS = 3
LLM_INVOKE_TIMEOUT_S = int(os.environ.get("LLM_INVOKE_TIMEOUT_S", "120"))

# Concurrent LLM requests are unbounded here by default. A process-wide cap used
# to live at this call site, defaulting to 6, to stop semantic compilation's
# nested fan-out (tables x terms) from saturating the endpoint's per-worker
# request cap and drawing HTTP 503s.
#
# The cost was paid by every caller. Callers that already bound their own
# concurrency -- a server handling N requests, an eval running N questions --
# gained nothing and hit a second, lower ceiling they could not see: measured on
# a 60-question benchmark at 12 workers, lifting this cap cut wall clock 25%
# with no change in error rate, because threads sat ~3s per node waiting on the
# semaphore before reaching the network.
#
# Fan-out that needs a bound now asks for one with `limit_inflight`, which
# applies it for the duration of a block. See `run_semantic_compilation`.
LLM_MAX_INFLIGHT = int(os.environ.get("LLM_MAX_INFLIGHT", "0"))

# The process-wide default, from the environment. None means unbounded. This is
# what the guard falls back to whenever no `limit_inflight` block is active.
_ENV_INFLIGHT: threading.BoundedSemaphore | None = (
    threading.BoundedSemaphore(LLM_MAX_INFLIGHT) if LLM_MAX_INFLIGHT > 0 else None
)

# Every `limit_inflight` block currently open, as (max_inflight, semaphore).
# Tracking the whole set rather than a save/restore of one global is what makes
# overlapping blocks safe: two blocks that overlap without nesting exit in the
# opposite order to a stack, and a save/restore would then have each one put
# back the value *it* captured -- dropping the bound of a block still running,
# and leaving a stale bound installed forever once both had exited.
_ACTIVE: list[tuple[int, threading.BoundedSemaphore]] = []
_ACTIVE_LOCK = threading.Lock()

# The bound in force. Rebound only under _ACTIVE_LOCK by `_refresh_inflight`,
# but read on the hot path without it: the read is a single attribute lookup,
# and a caller that reads a semaphore just as its block ends simply waits on a
# still-valid bound for that one invoke. That is a bounded staleness, not a
# correctness problem, and it keeps the lock off every LLM call.
_INFLIGHT: threading.BoundedSemaphore | None = _ENV_INFLIGHT


def _refresh_inflight() -> None:
    """Recompute the bound in force. Caller must hold ``_ACTIVE_LOCK``."""
    global _INFLIGHT
    # The most restrictive active block wins. Only one semaphore is ever
    # acquired, so nested blocks cannot deadlock against each other.
    _INFLIGHT = (
        min(_ACTIVE, key=lambda entry: entry[0])[1] if _ACTIVE else _ENV_INFLIGHT
    )


@contextlib.contextmanager
def limit_inflight(max_inflight: int) -> Iterator[None]:
    """Bound concurrent LLM invokes to *max_inflight* for the duration of the block.

    For call paths whose own parallelism multiplies -- semantic compilation runs
    tables in parallel and fans out again within each -- where the resulting
    request rate can exceed what the endpoint will serve and come back as 503.

    The bound is process-wide, because the fan-out it exists to limit spans
    worker threads the caller does not own. While several blocks overlap the
    most restrictive one applies, in any nesting or interleaving; once the last
    one exits the process returns to ``LLM_MAX_INFLIGHT``.

    A value of 0 or less registers nothing and leaves any other block's bound
    alone -- "I need no bound" must not mean "remove someone else's".
    """
    if max_inflight <= 0:
        yield
        return
    entry = (max_inflight, threading.BoundedSemaphore(max_inflight))
    with _ACTIVE_LOCK:
        _ACTIVE.append(entry)
        _refresh_inflight()
    try:
        yield
    finally:
        with _ACTIVE_LOCK:
            # Removal is by identity of the semaphore, so concurrent blocks
            # asking for the same size still remove their own entry.
            for index, candidate in enumerate(_ACTIVE):
                if candidate[1] is entry[1]:
                    del _ACTIVE[index]
                    break
            _refresh_inflight()


def _inflight_guard() -> "contextlib.AbstractContextManager[object]":
    """The active concurrency bound, or a no-op when unbounded."""
    semaphore = _INFLIGHT
    return semaphore if semaphore is not None else contextlib.nullcontext()


# Substrings that indicate a transient, retryable server condition.
_RETRYABLE_TOKENS = (
    "429",
    "Too Many Requests",
    "503",
    "ResourceExhausted",
    "Service Unavailable",
    "timed out",
    "APITimeoutError",
    "ReadTimeout",
    # Azure / LiteLLM connection failures
    "Connection error",
    "APIConnectionError",
    "AzureException",
    "InternalServerError",
    "litellm",
)

# Exception *type* names that are always transient/retryable regardless of
# message text. Needed because str(exception) for openai's typed errors
# (e.g. openai.InternalServerError) returns only the message body — never
# the class name — so a message like "upstream connect error or
# disconnect/reset before headers... Connection refused" silently fails
# every _RETRYABLE_TOKENS substring check above even though
# "InternalServerError" is right there in the token list. Matching on
# type(e).__name__ catches these regardless of how the provider phrases
# the underlying message.
_RETRYABLE_EXCEPTION_TYPES = frozenset(
    {
        "InternalServerError",
        "APIConnectionError",
        "APITimeoutError",
        "RateLimitError",
        "ServiceUnavailableError",
    }
)


def _is_retryable(e: Exception) -> bool:
    """Whether *e* signals a transient, retryable server condition."""
    return any(tok in str(e) for tok in _RETRYABLE_TOKENS) or (
        type(e).__name__ in _RETRYABLE_EXCEPTION_TYPES
    )


class _TimeoutSession(_requests.Session):
    """requests.Session that enforces a default timeout on every request."""

    def __init__(self, timeout: float = LLM_INVOKE_TIMEOUT_S, **kwargs):
        super().__init__(**kwargs)
        self._default_timeout = timeout

    def request(self, method, url, **kwargs):
        kwargs.setdefault("timeout", self._default_timeout)
        return super().request(method, url, **kwargs)


T = TypeVar("T", bound=BaseModel)

# Main (reasoning) model triplet. Each field falls back to DEFAULT_MODELS_<field>
# (and the API key additionally to the legacy NVIDIA_API_KEY) when unset.
_BASE_URL = resolve("REASONING", "ENDPOINT")
_MODEL_NAME = resolve("REASONING", "MODEL")
_API_KEY = resolve("REASONING", "API_KEY")

# Non-reasoning model. Kept fully separate (key/endpoint/model) so it can point at
# a different endpoint than the main model (e.g. inference vs integrate API). Each
# field falls back to DEFAULT_MODELS_<field> when unset.
_NON_REASONING_BASE_URL = resolve("NON_REASONING", "ENDPOINT")
_NON_REASONING_MODEL_NAME = resolve("NON_REASONING", "MODEL")
_NON_REASONING_API_KEY = resolve("NON_REASONING", "API_KEY")


# The hosted NVIDIA API catalog (build.nvidia.com, ``nvapi-`` keys). Its
# OpenAI-compatible endpoint takes structured output as ``response_format``
# (json_schema) or a top-level ``guided_json``, but rejects the
# ``nvext.guided_json`` that ``ChatNVIDIA.with_structured_output`` sends::
#
#     [400] Failed to deserialize the JSON body into the target type:
#     unknown field `guided_json`, expected one of `greed_sampling`, ...
#
# Measured against nvidia/nemotron-3.5-lightning-30b-a3b: nvext fails every
# time, response_format succeeds every time. Self-hosted NIMs keep ChatNVIDIA.
_HOSTED_NVIDIA_API_HOSTS = frozenset({"integrate.api.nvidia.com"})


def _is_hosted_nvidia_api(base_url: str) -> bool:
    """True when *base_url* points at the hosted NVIDIA API catalog."""
    return (urlparse(base_url).hostname or "").lower() in _HOSTED_NVIDIA_API_HOSTS


def _openai_compatible_hosts() -> frozenset[str]:
    """Hosts from ``OPENAI_COMPATIBLE_HOSTS`` (comma-separated), lower-cased.

    For an OpenAI-compatible gateway (LiteLLM, vLLM, ...) whose model names carry
    no ``openai/``-style prefix, e.g. ``claude-haiku-4-5`` behind LiteLLM.
    ``ChatNVIDIA`` would send its ``nvext`` extension, which such a gateway passes
    through and the provider rejects (Anthropic: 400 invalid_request_error).
    """
    raw = os.environ.get("OPENAI_COMPATIBLE_HOSTS", "")
    return frozenset(h.strip().lower() for h in raw.split(",") if h.strip())


def _is_openai_compatible_host(base_url: str) -> bool:
    """True when *base_url*'s host is listed in ``OPENAI_COMPATIBLE_HOSTS``."""
    return (urlparse(base_url).hostname or "").lower() in _openai_compatible_hosts()


# The nvapi- defaults put one reasoning model (nemotron-3.5-lightning) in both
# roles, but call sites size max_tokens for an answer, not for thinking. Measured
# on the SQL-attribute suggester (max_tokens=8192): 5-16k reasoning tokens, and
# about half the calls end with finish_reason=length and no answer at all. Such a
# call is retried once on a fresh client with this much room and time. A copy of
# the old client would not do: its HTTP client is built with the old timeout.
_LENGTH_RETRY_MAX_TOKENS = int(os.environ.get("LLM_LENGTH_RETRY_MAX_TOKENS", "32768"))
_LENGTH_RETRY_TIMEOUT_S = int(os.environ.get("LLM_LENGTH_RETRY_TIMEOUT_S", "300"))

# Turns a hosted model's thinking off. The non-reasoning role sends it: those are
# the agent's fast steps (intent, extraction, checks), and with thinking on the
# same model spends a minute and thousands of tokens on each of them.
_NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}


def _hosted_extra_body(thinking: bool, max_thinking_tokens: int | None) -> dict | None:
    """The hosted-API request extras for a thinking mode.

    ``nvext.max_thinking_tokens`` is the hosted endpoint's thinking cap. Measured
    on nemotron-3.5-lightning: a cap of 1024 stops reasoning at 1023 tokens and
    the call at ~12s, against 11-13k reasoning tokens and ~2 min uncapped. A
    top-level ``max_thinking_tokens`` is rejected (400 "Unsupported parameter").
    """
    if not thinking:
        return _NO_THINKING
    if max_thinking_tokens:
        return {"nvext": {"max_thinking_tokens": max_thinking_tokens}}
    return None


def _thinking_of(llm: BaseChatModel) -> tuple[bool, int | None]:
    """The (*thinking*, *max_thinking_tokens*) a hosted client was built with."""
    extra = getattr(llm, "extra_body", None) or {}
    if extra == _NO_THINKING:
        return False, None
    return True, (extra.get("nvext") or {}).get("max_thinking_tokens")


def _build_client(
    *,
    model: str,
    api_key: str,
    base_url: str,
    temperature: float,
    max_tokens: int,
    thinking: bool = True,
    max_thinking_tokens: int | None = None,
    timeout_s: float = LLM_INVOKE_TIMEOUT_S,
) -> BaseChatModel:
    """Build a chat client for the given model/endpoint.

    OpenAI-family models (``openai/``, ``azure/``, ``aws/`` prefixes) and hosts
    listed in ``OPENAI_COMPATIBLE_HOSTS`` go through ``ChatOpenAI``, which
    supports structured output. So does the hosted NVIDIA API (see
    ``_HOSTED_NVIDIA_API_HOSTS``). Everything else uses ``ChatNVIDIA``.

    *thinking*, *max_thinking_tokens* and *timeout_s* apply to the hosted NVIDIA
    API only.
    """
    if model.startswith(("openai/", "azure/", "aws/")) or _is_openai_compatible_host(
        base_url
    ):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            # temperature omitted: gpt-5.x/o-series reject any explicit value and
            # only allow the server default (1). Unset => langchain sends no
            # temperature field, so the provider default applies.
            # temperature=temperature,
            max_tokens=max_tokens,
            timeout=LLM_INVOKE_TIMEOUT_S,
            max_retries=0,
        )

    if _is_hosted_nvidia_api(base_url):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout_s,
            max_retries=0,
            extra_body=_hosted_extra_body(thinking, max_thinking_tokens),
        )

    from langchain_nvidia_ai_endpoints import ChatNVIDIA

    client = ChatNVIDIA(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    client._client.get_session_fn = lambda: _TimeoutSession(LLM_INVOKE_TIMEOUT_S)
    return client


def get_llm_client(
    *,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 8192,
    max_thinking_tokens: int | None = None,
) -> BaseChatModel:
    """Create an LLM client for the main reasoning model.

    Parameters
    ----------
    model : str | None
        Override the default ``REASONING_MODEL`` env var for this client.
    max_thinking_tokens : int | None
        Cap the model's thinking on the hosted NVIDIA API; ``None`` leaves it
        uncapped. Ignored on other endpoints.
    """
    if not _API_KEY:
        raise EnvironmentError("REASONING_API_KEY is not set")

    return _build_client(
        model=model or _MODEL_NAME,
        api_key=_API_KEY,
        base_url=_BASE_URL,
        temperature=temperature,
        max_tokens=max_tokens,
        max_thinking_tokens=max_thinking_tokens,
    )


def get_non_reasoning_llm_client(
    *,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 8192,
) -> BaseChatModel:
    """Create an LLM client for the non-reasoning model.

    Uses ``NON_REASONING_API_KEY`` / ``NON_REASONING_ENDPOINT`` /
    ``NON_REASONING_MODEL`` so it can target a different endpoint than the
    main agent model.

    Parameters
    ----------
    model : str | None
        Override the default ``NON_REASONING_MODEL`` env var for this client.
    """
    if not _NON_REASONING_API_KEY:
        raise EnvironmentError("NON_REASONING_API_KEY is not set")

    client = _build_client(
        model=model or _NON_REASONING_MODEL_NAME,
        api_key=_NON_REASONING_API_KEY,
        base_url=_NON_REASONING_BASE_URL,
        temperature=temperature,
        max_tokens=max_tokens,
        thinking=False,
    )
    _remember_non_reasoning(client)
    return client


def _with_more_room(llm: BaseChatModel) -> BaseChatModel | None:
    """A fresh hosted-NVIDIA client like *llm* with the length-retry budget.

    ``None`` when *llm* is not a hosted-NVIDIA client or already has that much
    room, so the caller re-raises instead of retrying the same request.
    """
    from langchain_openai import ChatOpenAI

    if not isinstance(llm, ChatOpenAI):
        return None
    if not _is_hosted_nvidia_api(str(llm.openai_api_base or "")):
        return None
    if (llm.max_tokens or 0) >= _LENGTH_RETRY_MAX_TOKENS:
        return None
    api_key = llm.openai_api_key
    thinking, max_thinking_tokens = _thinking_of(llm)
    return _build_client(
        model=llm.model_name,
        api_key=api_key.get_secret_value() if api_key else "",
        base_url=str(llm.openai_api_base),
        temperature=llm.temperature if llm.temperature is not None else 0.0,
        max_tokens=_LENGTH_RETRY_MAX_TOKENS,
        thinking=thinking,
        max_thinking_tokens=max_thinking_tokens,
        timeout_s=_LENGTH_RETRY_TIMEOUT_S,
    )


def _partial_text(exc: LengthFinishReasonError) -> str | None:
    """What a call wrote before it hit the length limit, if the error carries it."""
    try:
        return exc.completion.choices[0].message.content or ""
    except (AttributeError, IndexError, TypeError):
        return None


def _partial_output(text: str | None) -> str:
    """Head and tail of *text* for a log line."""
    if text is None:
        return "unavailable"
    if len(text) <= 400:
        return repr(text)
    return f"{len(text)} chars, head={text[:200]!r} … tail={text[-200:]!r}"


# A model stuck repeating itself until max_tokens. Seen on the intent check,
# both after a paragraph of "reasoning": newlines and spaces (guided JSON lets
# whitespace run on, and the hosted endpoint ignores
# ``guided_whitespace_pattern``), and "_1_1_1..." inside a string. A bigger
# budget only buys more repetition -- 300s per retry -- so a call that ran out
# this way is not given one. The tail is checked for a repeating unit of up to
# _LOOP_MAX_PERIOD chars across its last _LOOP_TAIL_CHARS.
_LOOP_TAIL_CHARS = 200
_LOOP_MAX_PERIOD = 32


def _is_repetition_loop(text: str | None) -> bool:
    """True when *text* ends in one short unit repeated, whitespace included."""
    if not text or len(text) < _LOOP_TAIL_CHARS:
        return False
    tail = text[-_LOOP_TAIL_CHARS:]
    return any(
        tail[period:] == tail[:-period] for period in range(1, _LOOP_MAX_PERIOD + 1)
    )


# Identity of every live non-reasoning client. Model name is not enough: the two
# roles can be configured to the same model string, and the langchain clients
# compare equal by their fields, so a reasoning call must not match a
# non-reasoning client that happens to share its configuration. ``.bind()``
# returns a wrapper whose ``bound`` is the client registered here.
_NON_REASONING_IDS: set[int] = set()
_NON_REASONING_STRONG_REFS: dict[int, object] = {}
_REASONING_FALLBACK_CLIENT: BaseChatModel | None = None
_REASONING_FALLBACK_LOCK = threading.Lock()

# How many ``bound`` links to follow. Real ``.bind()`` chains are a level or two
# deep; the cap stops the walk on objects whose ``bound`` never ends — a
# ``MagicMock`` returns a fresh mock for every attribute access.
_MAX_BINDING_DEPTH = 8


def _remember_non_reasoning(client: object) -> None:
    """Record *client* so a failed call on it can fall back to the reasoning model."""
    client_id = id(client)
    _NON_REASONING_IDS.add(client_id)
    try:
        weakref.finalize(client, _NON_REASONING_IDS.discard, client_id)
    except TypeError:
        # Keep non-weak-referenceable clients alive so Python cannot reuse their
        # registered id for an unrelated reasoning client.
        _NON_REASONING_STRONG_REFS[client_id] = client


def _is_non_reasoning_client(llm: object) -> bool:
    """Whether *llm* is a non-reasoning client, including a ``.bind()`` wrapper."""
    current = llm
    for _ in range(_MAX_BINDING_DEPTH):
        if id(current) in _NON_REASONING_IDS:
            registered = _NON_REASONING_STRONG_REFS.get(id(current))
            if registered is None or registered is current:
                return True
        bound = getattr(current, "bound", None)
        if bound is None or isinstance(bound, (str, bytes, int, float, bool)):
            return False
        current = bound
    return False


def _get_reasoning_fallback_client() -> BaseChatModel:
    """Build the default reasoning fallback once and reuse its connection pool."""
    global _REASONING_FALLBACK_CLIENT
    if _REASONING_FALLBACK_CLIENT is None:
        with _REASONING_FALLBACK_LOCK:
            if _REASONING_FALLBACK_CLIENT is None:
                _REASONING_FALLBACK_CLIENT = get_llm_client()
    return _REASONING_FALLBACK_CLIENT


def _reasoning_fallback_client(llm: object) -> BaseChatModel | None:
    """The reasoning client when *llm* is non-reasoning, else ``None``.

    A missing reasoning client leaves the original failure in place.
    """
    if not _is_non_reasoning_client(llm):
        return None
    try:
        return _get_reasoning_fallback_client()
    except Exception:
        logger.warning(
            "Non-reasoning LLM failed and the reasoning LLM client could not be created",
            exc_info=True,
        )
        return None


def _log_non_reasoning_fallback(exc: Exception, schema_name: str | None = None) -> None:
    """Log the handoff from a failed non-reasoning call to the reasoning model."""
    detail = (type(exc).__name__, str(exc)[:120])
    if schema_name is None:
        logger.warning(
            "Non-reasoning LLM exhausted %d retries (%s: %s) — falling back to reasoning LLM",
            RETRY_MAX_ATTEMPTS,
            *detail,
        )
        return
    logger.warning(
        "Non-reasoning LLM exhausted %d retries for %s (%s: %s) — falling back to reasoning LLM",
        RETRY_MAX_ATTEMPTS,
        schema_name,
        *detail,
    )


def _ensure_non_system_message(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Guarantee at least one non-system message.

    Anthropic/Bedrock (via the OpenAI-compatible gateway) reject requests that
    contain only system messages with "bedrock requires at least one non-system
    message". Many agents build a single ``SystemMessage`` prompt, so when no
    user/assistant message is present we promote the last system message to a
    ``HumanMessage`` (its content is the actual instruction). No-op when a
    non-system message already exists.
    """
    if not messages or any(not isinstance(m, SystemMessage) for m in messages):
        return messages
    converted = list(messages)
    converted[-1] = HumanMessage(content=converted[-1].content)
    return converted


def _is_claude(llm: BaseChatModel) -> bool:
    """True when *llm* serves an Anthropic/Claude model, matched by name."""
    model = str(getattr(llm, "model_name", "") or getattr(llm, "model", "") or "")
    lowered = model.lower()
    return "anthropic" in lowered or "claude" in lowered


def _system_messages_first(
    llm: BaseChatModel, messages: list[BaseMessage]
) -> list[BaseMessage]:
    """Move every system message ahead of the conversation for Claude models.

    Claude takes a single system prompt ahead of the conversation, but agents
    interleave them: ``sql_from_semantic`` sends system, user, system, system,
    user, and a validation retry appends a system message after the user turn.
    On the inference-api gateway, ``azure/anthropic/*`` rejects every request
    with a system message after a user message, because the gateway attaches
    prompt-cache markers in an order Anthropic refuses::

        messages.1.content.0.cache_control.ttl: a ttl='1h' cache_control block
        must not come after a ttl='5m' cache_control block.

    Measured against the live endpoint: system, user, system, user fails every
    time on ``azure/anthropic/claude-opus-5-5`` and succeeds once the system
    messages lead. Relative order within each group is kept. Other models keep
    the order they were given.
    """
    if not _is_claude(llm):
        return messages
    system = [m for m in messages if isinstance(m, SystemMessage)]
    rest = [m for m in messages if not isinstance(m, SystemMessage)]
    return system + rest


# Endpoints that refused a forced tool choice, learned at run time; see
# ``_structured_output_kwargs``.
_TOOL_CHOICE_REFUSED: set[str] = set()

_CALL_THE_TOOL = (
    "Reply only by calling the `{}` tool, with every required field filled in. "
    "It is the format of your answer, not an action to judge: do not reply "
    "in prose, even to say the tool cannot help."
)


def _endpoint_of(llm: BaseChatModel) -> str:
    """The base URL *llm* sends to, as far as its client exposes one."""
    for attr in ("openai_api_base", "base_url"):
        value = getattr(llm, attr, None)
        if value:
            return str(value)
    return ""


def _refuses_tool_choice(exc: Exception) -> bool:
    """Whether *exc* is an endpoint rejecting the ``tool_choice`` field itself."""
    return "tool_choice" in str(exc)


def _structured_output_kwargs(llm: BaseChatModel) -> dict:
    """Pick the ``with_structured_output`` method for *llm*.

    Anthropic/Claude models served through an OpenAI-compatible gateway reject
    the default json_schema / ``response_format`` path ("output_config.format:
    Extra inputs are not permitted"), but they support tool calling — so use
    ``function_calling`` for them. Everything else keeps langchain's default
    (json_schema for OpenAI), which is preferred where supported.

    The tool call is forced (langchain names the tool as the ``tool_choice``)
    because an unforced Claude does not always take it: asked a question about
    data values, it read the schema as a metadata-lookup tool, judged that it
    could not help, and answered in prose — three times running, so the
    information agent failed every time on that question.

    Some gateways reject any ``tool_choice``. Bedrock behind LiteLLM both maps
    it into ``toolConfig.toolChoice`` and forwards the original field::

        The additional field tool_choice/type conflicts with the existing field
        toolConfig.toolChoice.tool. Remove tool_choice/type and try again.

    Which endpoints do that is not configured anywhere: the first rejection
    records the endpoint (``_TOOL_CHOICE_REFUSED``), and from then on its calls
    omit the choice (``tool_choice=None``) and lean on a reminder instead.
    """
    if not _is_claude(llm):
        return {}
    if _endpoint_of(llm) in _TOOL_CHOICE_REFUSED:
        return {"method": "function_calling", "tool_choice": None}
    return {"method": "function_calling"}


def _invoke_text_once(llm: BaseChatModel, prompt: str) -> str:
    response = llm.invoke([HumanMessage(content=prompt)])
    content = getattr(response, "content", response)
    return content if isinstance(content, str) else str(content)


def invoke_text(llm: BaseChatModel, prompt: str) -> str:
    """Invoke the LLM with a single system-message *prompt* and return its text.

    Free-text counterpart to :func:`invoke_with_structured_output`, for callers
    that parse the raw response themselves (e.g. the text-to-PQL pipeline).
    A non-reasoning client that fails is retried once on the reasoning model.
    """
    try:
        return _invoke_text_once(llm, prompt)
    except Exception as exc:
        fallback = _reasoning_fallback_client(llm)
        if fallback is None:
            raise
        logger.warning(
            "Non-reasoning LLM call failed (%s: %s) — falling back to reasoning LLM",
            type(exc).__name__,
            str(exc)[:120],
        )
        return _invoke_text_once(fallback, prompt)


def _safe_invoke_text(llm: BaseChatModel, prompt: str) -> str:
    """invoke_text with retry/backoff for 503/429 and the inflight semaphore."""
    messages = [HumanMessage(content=prompt)]
    for attempt in range(RETRY_MAX_ATTEMPTS):
        try:
            with _inflight_guard():
                response = llm.invoke(messages)
            content = getattr(response, "content", response)
            return content if isinstance(content, str) else str(content)
        except _requests.exceptions.ReadTimeout:
            logger.error(
                "LLM invoke timed out after %ds on attempt %d/%d",
                LLM_INVOKE_TIMEOUT_S,
                attempt + 1,
                RETRY_MAX_ATTEMPTS,
            )
            if attempt < RETRY_MAX_ATTEMPTS - 1:
                time.sleep(2 ** (attempt + 1) + random.uniform(0, 1))
                continue
            raise
        except Exception as e:
            is_retryable = _is_retryable(e)
            if is_retryable and attempt < RETRY_MAX_ATTEMPTS - 1:
                wait = 2 ** (attempt + 1) + random.uniform(0, 1)
                logger.warning(
                    "Retryable LLM error on attempt %d/%d — retrying in %.1fs: %s",
                    attempt + 1,
                    RETRY_MAX_ATTEMPTS,
                    wait,
                    str(e)[:120],
                )
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("safe_invoke_text exhausted retries")


def safe_invoke_text(llm: BaseChatModel, prompt: str) -> str:
    """invoke_text with retry/backoff, then the reasoning model if this client is non-reasoning."""
    try:
        return _safe_invoke_text(llm, prompt)
    except Exception as exc:
        fallback = _reasoning_fallback_client(llm)
        if fallback is None:
            raise
        _log_non_reasoning_fallback(exc)
        return _safe_invoke_text(fallback, prompt)


def safe_invoke_with_structured_output(
    llm: BaseChatModel,
    messages: list[BaseMessage],
    schema: Type[T],
) -> T:
    """LLM structured call with retry."""
    current_messages = _ensure_non_system_message(messages.copy())
    schema_name = getattr(schema, "__name__", str(schema))
    structured_kwargs = _structured_output_kwargs(llm)

    for attempt in range(RETRY_MAX_ATTEMPTS):
        try:
            model_llm = llm.with_structured_output(schema, **structured_kwargs)
            with _inflight_guard():
                result = model_llm.invoke(_system_messages_first(llm, current_messages))
        except _requests.exceptions.ReadTimeout:
            logger.error(
                "LLM invoke timed out after %ds on attempt %d/%d for %s",
                LLM_INVOKE_TIMEOUT_S,
                attempt + 1,
                RETRY_MAX_ATTEMPTS,
                schema_name,
            )
            if attempt < RETRY_MAX_ATTEMPTS - 1:
                wait = 2 ** (attempt + 1) + random.uniform(0, 1)
                time.sleep(wait)
                continue
            raise
        except LengthFinishReasonError as e:
            # Out of output tokens before any answer: retrying at the same budget
            # mostly fails the same way, so retry once with room to finish.
            # The partial output is logged because it is the only evidence of
            # *why* — long thinking leaves it empty, a runaway answer does not.
            text = _partial_text(e)
            partial = _partial_output(text)
            if _is_repetition_loop(text):
                logger.warning(
                    "%s ran out of output tokens in a repetition loop — not "
                    "retrying with a bigger budget; partial output: %s",
                    schema_name,
                    partial,
                )
                raise
            roomier = _with_more_room(llm)
            if roomier is None or attempt == RETRY_MAX_ATTEMPTS - 1:
                logger.warning(
                    "%s ran out of output tokens; partial output: %s",
                    schema_name,
                    partial,
                )
                raise
            logger.warning(
                "%s ran out of output tokens on attempt %d/%d — retrying with "
                "max_tokens=%d and a %ds timeout; partial output: %s",
                schema_name,
                attempt + 1,
                RETRY_MAX_ATTEMPTS,
                _LENGTH_RETRY_MAX_TOKENS,
                _LENGTH_RETRY_TIMEOUT_S,
                partial,
            )
            llm = roomier
            continue
        except ValidationError as e:
            if attempt < RETRY_MAX_ATTEMPTS - 1:
                if attempt == 0:
                    # First retry: append the error so the model can self-correct.
                    current_messages.append(
                        SystemMessage(
                            content=(
                                "Your previous output did not validate. "
                                f"Validation errors:\n{str(e)}\n"
                                "Please return a **fully valid** object that satisfies the schema. "
                                "Do not omit required fields. Do not include extra keys."
                            )
                        )
                    )
                else:
                    # Subsequent retries: the accumulated error context didn't help —
                    # reset to fresh messages to avoid compounding the confusion.
                    logger.warning(
                        "Structured output still failing after error-context retry "
                        "(attempt %d/%d) for %s — resetting to fresh messages",
                        attempt + 1,
                        RETRY_MAX_ATTEMPTS,
                        schema_name,
                    )
                    current_messages = _ensure_non_system_message(messages.copy())
                continue
            else:
                logger.error(
                    f"Validation failed after {RETRY_MAX_ATTEMPTS} attempts for {schema_name}"
                )
                raise
        except Exception as e:
            forced = (
                structured_kwargs.get("method") == "function_calling"
                and "tool_choice" not in structured_kwargs
            )
            if forced and _refuses_tool_choice(e):
                endpoint = _endpoint_of(llm)
                _TOOL_CHOICE_REFUSED.add(endpoint)
                structured_kwargs = _structured_output_kwargs(llm)
                logger.warning(
                    "%s refused a forced tool choice — calling %s without one "
                    "from now on: %s",
                    endpoint or "The endpoint",
                    schema_name,
                    str(e)[:160],
                )
                continue
            is_retryable = _is_retryable(e)
            if is_retryable and attempt < RETRY_MAX_ATTEMPTS - 1:
                wait = 2 ** (attempt + 1) + random.uniform(0, 1)
                logger.warning(
                    "Retryable LLM error (endpoint saturated/rate-limited) on attempt "
                    "%d/%d for %s — retrying in %.1fs",
                    attempt + 1,
                    RETRY_MAX_ATTEMPTS,
                    schema_name,
                    wait,
                )
                time.sleep(wait)
                continue
            logger.error(
                f"Unexpected error on attempt {attempt + 1}/{RETRY_MAX_ATTEMPTS} for {schema_name}: "
                f"{type(e).__name__}: {e}",
                exc_info=True,
            )
            raise

        if result is None:
            logger.warning(
                "LLM returned None for %s on attempt %d/%d — retrying.",
                schema_name,
                attempt + 1,
                RETRY_MAX_ATTEMPTS,
            )
            if attempt < RETRY_MAX_ATTEMPTS - 1:
                if structured_kwargs.get("tool_choice", "unset") is None and not any(
                    m.content == _CALL_THE_TOOL.format(schema_name)
                    for m in current_messages
                ):
                    # Unforced, the model answered in prose. Say plainly that
                    # the tool is the only way to reply.
                    current_messages.append(
                        SystemMessage(content=_CALL_THE_TOOL.format(schema_name))
                    )
                wait = 2 ** (attempt + 1) + random.uniform(0, 1)
                time.sleep(wait)
            continue
        if isinstance(result, schema):
            return result
        return schema.model_validate(result)


def invoke_with_structured_output(
    llm: BaseChatModel,
    messages: list[BaseMessage],
    schema: Type[T],
) -> T | None:
    """Safe wrapper that returns None on failure.

    A non-reasoning client that still fails after its retries is tried once more
    on the reasoning model. Reasoning clients are not retried on a second model.
    """
    schema_name = getattr(schema, "__name__", str(schema))
    try:
        return safe_invoke_with_structured_output(llm, messages, schema)
    except Exception as e:
        fallback = _reasoning_fallback_client(llm)
        if fallback is not None:
            _log_non_reasoning_fallback(e, schema_name)
            try:
                return safe_invoke_with_structured_output(fallback, messages, schema)
            except Exception as e2:
                logger.error(
                    "Reasoning LLM also failed for %s: %s: %s",
                    schema_name,
                    type(e2).__name__,
                    str(e2)[:120],
                )
                return None
        logger.error(
            f"invoke_with_structured_output failed for {schema_name} after {RETRY_MAX_ATTEMPTS} attempts: "
            f"{type(e).__name__}: {e}",
            exc_info=True,
        )
        return None


def safe_invoke_text_nr(prompt: str) -> str:
    """Free-text call on the non-reasoning LLM.

    ``safe_invoke_text`` retries, then falls back to the reasoning model for
    that single call when the non-reasoning endpoint stays down.
    """
    try:
        client = get_non_reasoning_llm_client()
    except Exception as exc:
        _log_non_reasoning_fallback(exc)
        client = _get_reasoning_fallback_client()
    return safe_invoke_text(client, prompt)


def safe_invoke_structured_nr(
    messages: list[BaseMessage],
    schema: Type[T],
) -> T | None:
    """Structured call on the non-reasoning LLM.

    ``invoke_with_structured_output`` retries, then falls back to the reasoning
    model for that single call. Returns ``None`` when both models fail.
    """
    try:
        client = get_non_reasoning_llm_client()
    except Exception as exc:
        schema_name = getattr(schema, "__name__", str(schema))
        _log_non_reasoning_fallback(exc, schema_name)
        try:
            client = _get_reasoning_fallback_client()
        except Exception as fallback_exc:
            logger.error(
                "Reasoning LLM also failed for %s: %s: %s",
                schema_name,
                type(fallback_exc).__name__,
                str(fallback_exc)[:120],
            )
            return None
    return invoke_with_structured_output(client, messages, schema)
