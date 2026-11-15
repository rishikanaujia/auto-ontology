# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for LLM invocation helpers."""

import contextlib
import threading
import time
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from openai import LengthFinishReasonError
from pydantic import BaseModel

from auto_ontology.utils import llm_invoke
from auto_ontology.utils.llm_invoke import (
    _endpoint_of,
    _structured_output_kwargs,
    _system_messages_first,
)


@pytest.fixture(autouse=True)
def _isolate_fallback_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent client identities and cached fallback clients leaking across tests."""
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_IDS", set())
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_STRONG_REFS", {})
    monkeypatch.setattr(llm_invoke, "_REASONING_FALLBACK_CLIENT", None)
    monkeypatch.setattr(llm_invoke, "_TOOL_CHOICE_REFUSED", set())


class _Model:
    """Stand-in exposing the model name the way langchain clients do."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name


def test_claude_forces_the_tool_call() -> None:
    """Unforced, Claude sometimes answers in prose instead of calling the tool.

    Asked a question about data values, it read InformationAgentAction as a
    metadata-lookup tool, judged it could not help and said so in text, three
    times running. Leaving tool_choice out lets langchain name the tool.
    """
    kwargs = _structured_output_kwargs(_Model("claude-haiku-4-5"))

    assert kwargs == {"method": "function_calling"}


def test_an_endpoint_that_refused_the_tool_choice_is_called_without_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bedrock behind LiteLLM rejects any explicit tool choice::

        The additional field tool_choice/type conflicts with the existing field
        toolConfig.toolChoice.tool.

    Which endpoints do that is learned, not configured.
    """
    monkeypatch.setattr(llm_invoke, "_TOOL_CHOICE_REFUSED", {"https://gw/v1"})

    refused = _Endpoint("aws/anthropic/bedrock-claude-opus-4-8", "https://gw/v1")
    other = _Endpoint("aws/anthropic/bedrock-claude-opus-4-8", "https://other/v1")

    assert _structured_output_kwargs(refused) == {
        "method": "function_calling",
        "tool_choice": None,
    }
    assert _structured_output_kwargs(other) == {"method": "function_calling"}


class _Endpoint(_Model):
    def __init__(self, model_name: str, base: str) -> None:
        super().__init__(model_name)
        self.openai_api_base = base


def test_claude_is_matched_on_either_vendor_or_family_name() -> None:
    for name in (
        "aws/anthropic/bedrock-claude-opus-4-8",
        "claude-3-5-sonnet",
        "ANTHROPIC/Claude",
    ):
        assert _structured_output_kwargs(_Model(name))["method"] == "function_calling"


def test_other_models_keep_the_langchain_default() -> None:
    """json_schema is preferred where supported, so nothing is forced for them."""
    for name in ("nvidia/nemotron-3.5-lightning-30b-a3b", "gpt-4o", ""):
        assert _structured_output_kwargs(_Model(name)) == {}


def test_a_client_exposing_model_instead_of_model_name_still_matches() -> None:
    """Some langchain clients expose `model` rather than `model_name`."""

    class _AltModel:
        model: Any = "aws/anthropic/bedrock-claude-opus-4-8"

    assert _structured_output_kwargs(_AltModel())["method"] == "function_calling"


def _interleaved() -> list[BaseMessage]:
    """The shape sql_from_semantic sends: system, user, system, system, user."""
    return [
        SystemMessage(content="role"),
        HumanMessage(content="question"),
        SystemMessage(content="evidence"),
        SystemMessage(content="anchors"),
        HumanMessage(content="prompt"),
    ]


def test_claude_gets_its_system_messages_ahead_of_the_conversation() -> None:
    """azure/anthropic/* on the gateway 400s on a system message after a user one."""
    ordered = _system_messages_first(
        _Model("azure/anthropic/claude-opus-5-5"), _interleaved()
    )

    assert [m.content for m in ordered] == [
        "role",
        "evidence",
        "anchors",
        "question",
        "prompt",
    ]


def test_other_models_keep_their_message_order() -> None:
    messages = _interleaved()

    assert (
        _system_messages_first(
            _Model("nvidia/nemotron-3.5-lightning-30b-a3b"), messages
        )
        == messages
    )


class _SystemCheckModel(BaseModel):
    answer: str


def test_validation_retry_note_reaches_claude_ahead_of_the_conversation() -> None:
    """The retry appends a system message after the user turn; it must not stay there."""
    sent: list[list[BaseMessage]] = []

    class _Structured:
        def invoke(self, messages: list[BaseMessage]) -> _SystemCheckModel:
            sent.append(messages)
            if len(sent) == 1:
                _SystemCheckModel.model_validate({})
            return _SystemCheckModel(answer="ok")

    class _Claude(_Model):
        def with_structured_output(self, *_args: Any, **_kwargs: Any) -> _Structured:
            return _Structured()

    llm_invoke.safe_invoke_with_structured_output(
        _Claude("azure/anthropic/claude-opus-5-5"),  # type: ignore[arg-type]
        [SystemMessage(content="role"), HumanMessage(content="question")],
        _SystemCheckModel,
    )

    roles = [m.type for m in sent[1]]
    assert roles == ["system", "system", "human"]


class _Gateway(_Endpoint):
    """A Claude client whose structured calls follow a script, recording each.

    Each entry is an exception to raise or a value to return; ``calls`` keeps
    the keyword arguments and messages of every call.
    """

    def __init__(self, script: list[Any]) -> None:
        super().__init__("claude-haiku-4-5", "https://gw/v1")
        self.script = list(script)
        self.calls: list[tuple[dict, list[BaseMessage]]] = []

    def with_structured_output(self, _schema: Any, **kwargs: Any) -> Any:
        gateway = self

        class _Structured:
            def invoke(self, messages: list[BaseMessage]) -> Any:
                gateway.calls.append((kwargs, messages))
                step = gateway.script.pop(0)
                if isinstance(step, Exception):
                    raise step
                return step

        return _Structured()


def test_a_refused_tool_choice_is_learned_and_the_call_retried_without_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(llm_invoke.time, "sleep", lambda _s: None)
    gateway = _Gateway(
        [
            RuntimeError(
                "Error code: 400 - The additional field tool_choice/type conflicts "
                "with the existing field toolConfig.toolChoice.tool."
            ),
            _SystemCheckModel(answer="ok"),
        ]
    )

    result = llm_invoke.safe_invoke_with_structured_output(
        gateway,  # type: ignore[arg-type]
        [HumanMessage(content="question")],
        _SystemCheckModel,
    )

    assert result.answer == "ok"
    assert "tool_choice" not in gateway.calls[0][0]
    assert gateway.calls[1][0]["tool_choice"] is None
    assert "https://gw/v1" in llm_invoke._TOOL_CHOICE_REFUSED


def test_an_unforced_prose_reply_is_retried_with_a_reminder_to_call_the_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(llm_invoke.time, "sleep", lambda _s: None)
    monkeypatch.setattr(llm_invoke, "_TOOL_CHOICE_REFUSED", {"https://gw/v1"})
    gateway = _Gateway([None, None, _SystemCheckModel(answer="ok")])

    llm_invoke.safe_invoke_with_structured_output(
        gateway,  # type: ignore[arg-type]
        [HumanMessage(content="question")],
        _SystemCheckModel,
    )

    reminders = [
        m for m in gateway.calls[-1][1] if "Reply only by calling" in str(m.content)
    ]
    assert len(reminders) == 1  # added once, not once per retry
    assert "`_SystemCheckModel`" in reminders[0].content


def test_other_errors_mentioning_nothing_of_tool_choice_are_not_learned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _Gateway([RuntimeError("Error code: 400 - bad request")])

    with pytest.raises(RuntimeError):
        llm_invoke.safe_invoke_with_structured_output(
            gateway,  # type: ignore[arg-type]
            [HumanMessage(content="question")],
            _SystemCheckModel,
        )

    assert llm_invoke._TOOL_CHOICE_REFUSED == set()


def _bound() -> int | None:
    """Capacity of the bound currently in force, or None when unbounded."""
    guard = llm_invoke._INFLIGHT
    return None if guard is None else guard._initial_value  # type: ignore[attr-defined]


def test_limit_inflight_applies_and_releases_a_bound() -> None:
    assert _bound() is None
    with llm_invoke.limit_inflight(6):
        assert _bound() == 6
    assert _bound() is None


def test_overlapping_blocks_do_not_leak_a_bound() -> None:
    """Two blocks that overlap without nesting exit in non-stack order.

    A save/restore of one global has each block put back the value it captured,
    which drops the bound of a block still running and then leaves a stale bound
    installed with nothing active. Both are silent, and the second permanently
    re-imposes the ceiling this module exists to avoid.
    """
    a_inside = threading.Event()
    b_inside = threading.Event()
    seen_by_b: list[int | None] = []

    def first() -> None:
        with llm_invoke.limit_inflight(6):
            a_inside.set()
            b_inside.wait(5)  # leave only once B is also inside

    def second() -> None:
        a_inside.wait(5)
        with llm_invoke.limit_inflight(6):
            b_inside.set()
            time.sleep(0.2)  # outlive A
            seen_by_b.append(_bound())

    threads = [threading.Thread(target=first), threading.Thread(target=second)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)

    assert seen_by_b == [6], "B lost its bound when A exited"
    assert _bound() is None, "a bound survived with no block active"


def test_the_most_restrictive_overlapping_bound_wins() -> None:
    with llm_invoke.limit_inflight(8):
        assert _bound() == 8
        with llm_invoke.limit_inflight(2):
            assert _bound() == 2
        # Leaving the tighter block must not leave the process unbounded.
        assert _bound() == 8
    assert _bound() is None


def test_a_non_positive_limit_leaves_another_blocks_bound_alone() -> None:
    """ "I need no bound" must not mean "remove someone else's"."""
    with llm_invoke.limit_inflight(4):
        with llm_invoke.limit_inflight(0):
            assert _bound() == 4
        assert _bound() == 4
    assert _bound() is None


def test_an_exception_inside_the_block_still_releases_the_bound() -> None:
    with contextlib.suppress(RuntimeError):
        with llm_invoke.limit_inflight(3):
            assert _bound() == 3
            raise RuntimeError("boom")
    assert _bound() is None


class _Schema:
    """Stand-in schema; the structured-invoke mock never validates it."""


class _Binding:
    """Stand-in for ``llm.bind()``, which wraps the client as ``bound``."""

    def __init__(self, bound: object) -> None:
        self.bound = bound


def test_non_reasoning_client_is_marked(monkeypatch: Any) -> None:
    sentinel = object()
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_API_KEY", "sk-test")
    monkeypatch.setattr(llm_invoke, "_build_client", lambda **_kwargs: sentinel)

    client = llm_invoke.get_non_reasoning_llm_client()

    assert client is sentinel
    assert llm_invoke._is_non_reasoning_client(client)
    assert llm_invoke._is_non_reasoning_client(_Binding(client))
    assert not llm_invoke._is_non_reasoning_client(object())
    assert not llm_invoke._is_non_reasoning_client(_Binding(object()))


def test_endless_bound_chain_is_not_followed_forever() -> None:
    """A ``MagicMock`` has a fresh ``bound`` on every access; the walk must stop."""
    assert not llm_invoke._is_non_reasoning_client(MagicMock())


def test_non_weakref_client_id_cannot_match_an_unrelated_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate = object()
    registered = object()
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_IDS", {id(candidate)})
    monkeypatch.setattr(
        llm_invoke,
        "_NON_REASONING_STRONG_REFS",
        {id(candidate): registered},
    )

    assert not llm_invoke._is_non_reasoning_client(candidate)


def test_structured_non_reasoning_call_falls_back_to_reasoning(
    monkeypatch: Any,
) -> None:
    primary = object()
    reasoning = object()
    llm_invoke._remember_non_reasoning(primary)
    calls: list[object] = []

    def invoke(llm: object, _messages: object, _schema: object) -> str:
        calls.append(llm)
        if llm is primary:
            raise RuntimeError("429 Too Many Requests")
        return "from-reasoning"

    monkeypatch.setattr(llm_invoke, "safe_invoke_with_structured_output", invoke)
    monkeypatch.setattr(llm_invoke, "get_llm_client", lambda **_kwargs: reasoning)

    result = llm_invoke.invoke_with_structured_output(primary, [], _Schema)

    assert result == "from-reasoning"
    assert calls == [primary, reasoning]


def test_bound_non_reasoning_client_falls_back(monkeypatch: Any) -> None:
    primary = object()
    reasoning = object()
    binding = _Binding(primary)
    llm_invoke._remember_non_reasoning(primary)
    calls: list[object] = []

    def invoke(llm: object, _messages: object, _schema: object) -> str:
        calls.append(llm)
        if llm is not reasoning:
            raise RuntimeError("down")
        return "ok"

    monkeypatch.setattr(llm_invoke, "safe_invoke_with_structured_output", invoke)
    monkeypatch.setattr(llm_invoke, "get_llm_client", lambda **_kwargs: reasoning)

    result = llm_invoke.invoke_with_structured_output(binding, [], _Schema)

    assert result == "ok"
    assert calls == [binding, reasoning]


def test_reasoning_fallback_client_is_reused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = object()
    second = object()
    reasoning = object()
    builds: list[object] = []
    llm_invoke._remember_non_reasoning(first)
    llm_invoke._remember_non_reasoning(second)
    monkeypatch.setattr(
        llm_invoke,
        "get_llm_client",
        lambda **_kwargs: builds.append(reasoning) or reasoning,
    )

    assert llm_invoke._reasoning_fallback_client(first) is reasoning
    assert llm_invoke._reasoning_fallback_client(second) is reasoning
    assert builds == [reasoning]


def test_structured_fallback_returns_none_when_reasoning_also_fails(
    monkeypatch: Any,
) -> None:
    primary = object()
    reasoning = object()
    llm_invoke._remember_non_reasoning(primary)
    calls: list[object] = []

    def invoke(llm: object, _messages: object, _schema: object) -> None:
        calls.append(llm)
        raise RuntimeError("429")

    monkeypatch.setattr(llm_invoke, "safe_invoke_with_structured_output", invoke)
    monkeypatch.setattr(llm_invoke, "get_llm_client", lambda **_kwargs: reasoning)
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_API_KEY", "sk-test")
    monkeypatch.setattr(llm_invoke, "_build_client", lambda **_kwargs: primary)

    result = llm_invoke.safe_invoke_structured_nr([], _Schema)

    assert result is None
    assert calls == [primary, reasoning]


def test_structured_nr_uses_reasoning_when_non_reasoning_client_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reasoning = object()
    calls: list[object] = []

    monkeypatch.setattr(
        llm_invoke,
        "get_non_reasoning_llm_client",
        lambda **_kwargs: (_ for _ in ()).throw(EnvironmentError("missing key")),
    )
    monkeypatch.setattr(llm_invoke, "get_llm_client", lambda **_kwargs: reasoning)
    monkeypatch.setattr(
        llm_invoke,
        "safe_invoke_with_structured_output",
        lambda llm, _messages, _schema: calls.append(llm) or "ok",
    )

    assert llm_invoke.safe_invoke_structured_nr([], _Schema) == "ok"
    assert calls == [reasoning]


def test_structured_nr_returns_none_when_neither_client_is_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(**_kwargs: object) -> object:
        raise EnvironmentError("missing key")

    monkeypatch.setattr(llm_invoke, "get_non_reasoning_llm_client", unavailable)
    monkeypatch.setattr(llm_invoke, "get_llm_client", unavailable)

    assert llm_invoke.safe_invoke_structured_nr([], _Schema) is None


def test_reasoning_structured_call_does_not_switch_models(monkeypatch: Any) -> None:
    reasoning = object()

    def invoke(_llm: object, _messages: object, _schema: object) -> None:
        raise RuntimeError("429")

    def fail_client(**_kwargs: object) -> object:
        raise AssertionError("reasoning call must not build a fallback client")

    monkeypatch.setattr(llm_invoke, "safe_invoke_with_structured_output", invoke)
    monkeypatch.setattr(llm_invoke, "get_llm_client", fail_client)

    assert llm_invoke.invoke_with_structured_output(reasoning, [], _Schema) is None


def test_text_non_reasoning_call_falls_back_once(monkeypatch: Any) -> None:
    primary = object()
    reasoning = object()
    llm_invoke._remember_non_reasoning(primary)
    calls: list[object] = []

    def once(llm: object, _prompt: str) -> str:
        calls.append(llm)
        if llm is primary:
            raise RuntimeError("connection error")
        return "ok"

    monkeypatch.setattr(llm_invoke, "_safe_invoke_text", once)
    monkeypatch.setattr(llm_invoke, "get_llm_client", lambda **_kwargs: reasoning)

    assert llm_invoke.safe_invoke_text(primary, "question") == "ok"
    assert calls == [primary, reasoning]


def test_text_nr_uses_reasoning_when_non_reasoning_client_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reasoning = object()
    calls: list[object] = []

    monkeypatch.setattr(
        llm_invoke,
        "get_non_reasoning_llm_client",
        lambda **_kwargs: (_ for _ in ()).throw(EnvironmentError("missing key")),
    )
    monkeypatch.setattr(llm_invoke, "get_llm_client", lambda **_kwargs: reasoning)
    monkeypatch.setattr(
        llm_invoke,
        "_safe_invoke_text",
        lambda llm, _prompt: calls.append(llm) or "ok",
    )

    assert llm_invoke.safe_invoke_text_nr("question") == "ok"
    assert calls == [reasoning]


def test_text_fallback_is_not_attempted_twice(monkeypatch: Any) -> None:
    primary = object()
    reasoning = object()
    calls: list[object] = []

    def once(llm: object, _prompt: str) -> str:
        calls.append(llm)
        raise RuntimeError("429")

    monkeypatch.setattr(llm_invoke, "_NON_REASONING_API_KEY", "sk-test")
    monkeypatch.setattr(llm_invoke, "_build_client", lambda **_kwargs: primary)
    monkeypatch.setattr(llm_invoke, "_safe_invoke_text", once)
    monkeypatch.setattr(llm_invoke, "get_llm_client", lambda **_kwargs: reasoning)

    try:
        llm_invoke.safe_invoke_text_nr("question")
    except RuntimeError as exc:
        assert "429" in str(exc)
    else:
        raise AssertionError("both models failing must raise")

    assert calls == [primary, reasoning]


def test_invoke_text_falls_back_for_a_non_reasoning_client(monkeypatch: Any) -> None:
    primary = object()
    reasoning = object()
    llm_invoke._remember_non_reasoning(primary)
    calls: list[object] = []

    def once(llm: object, _prompt: str) -> str:
        calls.append(llm)
        if llm is primary:
            raise RuntimeError("down")
        return "pql"

    monkeypatch.setattr(llm_invoke, "_invoke_text_once", once)
    monkeypatch.setattr(llm_invoke, "get_llm_client", lambda **_kwargs: reasoning)

    assert llm_invoke.invoke_text(primary, "predict") == "pql"
    assert calls == [primary, reasoning]


def test_missing_reasoning_client_keeps_the_original_failure(monkeypatch: Any) -> None:
    primary = object()
    llm_invoke._remember_non_reasoning(primary)

    def invoke(_llm: object, _messages: object, _schema: object) -> None:
        raise RuntimeError("429")

    def unavailable(**_kwargs: object) -> object:
        raise EnvironmentError("REASONING_API_KEY is not set")

    monkeypatch.setattr(llm_invoke, "safe_invoke_with_structured_output", invoke)
    monkeypatch.setattr(llm_invoke, "get_llm_client", unavailable)

    assert llm_invoke.invoke_with_structured_output(primary, [], _Schema) is None


def _client_for(base_url: str, model: str = "nvidia/nemotron-3.5-lightning-30b-a3b"):
    return llm_invoke._build_client(
        model=model,
        api_key="nvapi-test",
        base_url=base_url,
        temperature=0.0,
        max_tokens=64,
    )


def test_the_hosted_nvidia_api_asks_for_structured_output_through_response_format() -> (
    None
):
    """build.nvidia.com rejects the nvext.guided_json that ChatNVIDIA sends."""
    from langchain_openai import ChatOpenAI

    llm = _client_for("https://integrate.api.nvidia.com/v1")

    assert isinstance(llm, ChatOpenAI)
    bound = llm.with_structured_output(_Schema).first
    assert bound.kwargs["response_format"]["type"] == "json_schema"
    assert "nvext" not in bound.kwargs


def test_the_hosted_nvidia_api_keeps_the_requested_temperature() -> None:
    """Unlike gpt-5.x on the openai/ path, NVIDIA models accept a temperature."""
    assert _client_for("https://integrate.api.nvidia.com/v1").temperature == 0.0


def test_a_self_hosted_nim_stays_on_chatnvidia() -> None:
    from langchain_nvidia_ai_endpoints import ChatNVIDIA

    assert isinstance(_client_for("http://nim-llm:8000/v1"), ChatNVIDIA)


def test_a_lookalike_host_is_not_the_hosted_nvidia_api() -> None:
    assert not llm_invoke._is_hosted_nvidia_api(
        "https://integrate.api.nvidia.com.example.org/v1"
    )


_HOSTED = "https://integrate.api.nvidia.com/v1"


def test_the_non_reasoning_role_turns_thinking_off_on_the_hosted_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_API_KEY", "nvapi-test")
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_BASE_URL", _HOSTED)
    monkeypatch.setattr(
        llm_invoke, "_NON_REASONING_MODEL_NAME", "nvidia/nemotron-3.5-lightning-30b-a3b"
    )

    client = llm_invoke.get_non_reasoning_llm_client()

    assert client.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}


def test_the_reasoning_role_keeps_thinking_on_the_hosted_api() -> None:
    assert _client_for(_HOSTED).extra_body is None


def test_a_client_that_ran_out_of_tokens_gets_one_with_room_and_time() -> None:
    roomier = llm_invoke._with_more_room(_client_for(_HOSTED))

    assert roomier is not None
    assert roomier.max_tokens == llm_invoke._LENGTH_RETRY_MAX_TOKENS
    assert roomier.request_timeout == llm_invoke._LENGTH_RETRY_TIMEOUT_S
    assert roomier.openai_api_key.get_secret_value() == "nvapi-test"
    assert roomier.extra_body is None


def test_more_room_keeps_thinking_off_for_a_non_reasoning_client() -> None:
    quick = llm_invoke._build_client(
        model="nvidia/nemotron-3.5-lightning-30b-a3b",
        api_key="nvapi-test",
        base_url=_HOSTED,
        temperature=0.0,
        max_tokens=1024,
        thinking=False,
    )

    roomier = llm_invoke._with_more_room(quick)

    assert roomier is not None
    assert roomier.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}


def test_no_more_room_off_the_hosted_api_or_at_the_ceiling() -> None:
    assert llm_invoke._with_more_room(_client_for("http://nim-llm:8000/v1")) is None
    at_ceiling = llm_invoke._build_client(
        model="nvidia/nemotron-3.5-lightning-30b-a3b",
        api_key="nvapi-test",
        base_url=_HOSTED,
        temperature=0.0,
        max_tokens=llm_invoke._LENGTH_RETRY_MAX_TOKENS,
    )
    assert llm_invoke._with_more_room(at_ceiling) is None


class _OutOfTokens:
    """A client whose structured call always stops at the length limit."""

    def __init__(self) -> None:
        self.calls = 0

    def with_structured_output(self, _schema: Any, **_kwargs: Any) -> "_OutOfTokens":
        return self

    def invoke(self, _messages: Any) -> Any:
        self.calls += 1
        raise LengthFinishReasonError(completion=MagicMock())


class _Answers:
    def __init__(self, answer: Any) -> None:
        self.answer = answer
        self.calls = 0

    def with_structured_output(self, _schema: Any, **_kwargs: Any) -> "_Answers":
        return self

    def invoke(self, _messages: Any) -> Any:
        self.calls += 1
        return self.answer


class _Answer(BaseModel):
    ok: bool


def test_running_out_of_tokens_retries_once_on_a_client_with_room(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    short, roomy = _OutOfTokens(), _Answers(_Answer(ok=True))
    monkeypatch.setattr(llm_invoke, "_with_more_room", lambda llm: roomy)

    result = llm_invoke.safe_invoke_with_structured_output(
        short, [HumanMessage(content="q")], _Answer
    )

    assert result == _Answer(ok=True)
    assert (short.calls, roomy.calls) == (1, 1)


def test_running_out_of_tokens_with_no_room_to_give_still_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    short = _OutOfTokens()
    monkeypatch.setattr(llm_invoke, "_with_more_room", lambda llm: None)

    with pytest.raises(LengthFinishReasonError):
        llm_invoke.safe_invoke_with_structured_output(
            short, [HumanMessage(content="q")], _Answer
        )
    assert short.calls == 1


def test_a_thinking_cap_reaches_the_hosted_api_as_nvext() -> None:
    capped = llm_invoke._build_client(
        model="nvidia/nemotron-3.5-lightning-30b-a3b",
        api_key="nvapi-test",
        base_url=_HOSTED,
        temperature=0.0,
        max_tokens=8192,
        max_thinking_tokens=4096,
    )

    assert capped.extra_body == {"nvext": {"max_thinking_tokens": 4096}}


def test_thinking_off_wins_over_a_cap() -> None:
    assert llm_invoke._hosted_extra_body(False, 4096) == {
        "chat_template_kwargs": {"enable_thinking": False}
    }


def test_more_room_keeps_the_thinking_cap() -> None:
    capped = llm_invoke._build_client(
        model="nvidia/nemotron-3.5-lightning-30b-a3b",
        api_key="nvapi-test",
        base_url=_HOSTED,
        temperature=0.0,
        max_tokens=8192,
        max_thinking_tokens=4096,
    )

    roomier = llm_invoke._with_more_room(capped)

    assert roomier is not None
    assert roomier.extra_body == {"nvext": {"max_thinking_tokens": 4096}}


def test_running_out_of_tokens_logs_what_was_written(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    completion = MagicMock()
    completion.choices[0].message.content = '{"reasoning": "' + "again " * 200
    short = _OutOfTokens()
    short.invoke = MagicMock(side_effect=LengthFinishReasonError(completion=completion))
    monkeypatch.setattr(llm_invoke, "_with_more_room", lambda llm: None)

    with pytest.raises(LengthFinishReasonError):
        llm_invoke.safe_invoke_with_structured_output(
            short, [HumanMessage(content="q")], _Answer
        )

    assert "again again" in caplog.text
    assert "1215 chars" in caplog.text


def test_a_repetition_loop_is_recognised() -> None:
    """Both loops seen on the intent check: whitespace, and a short fragment."""
    assert llm_invoke._is_repetition_loop('{ "reasoning": "fine' + " \n" * 150)
    assert llm_invoke._is_repetition_loop('{ "reasoning": "x' + "_1" * 150)
    assert llm_invoke._is_repetition_loop("so " + "the join is wrong; " * 20)


def test_ordinary_long_output_is_not_a_loop() -> None:
    prose = (
        '{"reasoning": "The query joins ORDERS to CUSTOMER on O_CUSTKEY, then '
        "CUSTOMER to NATION and NATION to REGION, filters 1995 order dates, sums "
        "extended price net of discount per line item and groups by region name, "
        'which matches the question.", "is_valid": true, "join_issues": []}'
    )
    assert len(prose) > llm_invoke._LOOP_TAIL_CHARS
    assert not llm_invoke._is_repetition_loop(prose)
    assert not llm_invoke._is_repetition_loop("   ")
    assert not llm_invoke._is_repetition_loop(None)


def test_a_whitespace_loop_is_not_given_a_bigger_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """More room only buys more whitespace; fail fast so the fallback can run."""
    completion = MagicMock()
    completion.choices[0].message.content = '{ "reasoning": "ok' + " \n" * 150
    short = _OutOfTokens()
    short.invoke = MagicMock(side_effect=LengthFinishReasonError(completion=completion))
    roomy = _Answers(_Answer(ok=True))
    monkeypatch.setattr(llm_invoke, "_with_more_room", lambda llm: roomy)

    with pytest.raises(LengthFinishReasonError):
        llm_invoke.safe_invoke_with_structured_output(
            short, [HumanMessage(content="q")], _Answer
        )
    assert roomy.calls == 0


def test_a_listed_openai_compatible_gateway_uses_chatopenai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LiteLLM-style names carry no prefix; ChatNVIDIA's nvext breaks Anthropic."""
    from langchain_openai import ChatOpenAI

    monkeypatch.setenv("OPENAI_COMPATIBLE_HOSTS", "gw.example.com, other.example")

    llm = _client_for("https://GW.example.com/v1", model="claude-haiku-4-5")

    assert isinstance(llm, ChatOpenAI)
    assert _structured_output_kwargs(llm) == {"method": "function_calling"}
    assert _endpoint_of(llm) == "https://GW.example.com/v1"


def test_an_unlisted_gateway_stays_on_chatnvidia(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langchain_nvidia_ai_endpoints import ChatNVIDIA

    monkeypatch.setenv("OPENAI_COMPATIBLE_HOSTS", "gw.example.com")

    assert isinstance(
        _client_for("https://unlisted.example.com/v1", model="claude-haiku-4-5"),
        ChatNVIDIA,
    )
