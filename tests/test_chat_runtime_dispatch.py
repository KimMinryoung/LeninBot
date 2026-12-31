import contextlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from telegram import chat_runtime


@pytest.mark.asyncio
async def test_claude_branch_calls_the_claude_tool_loop():
    # The 2026-09-25 split left the Claude branch calling this module's own
    # chat_with_tools wrapper, which rejects `client=` (TypeError on every
    # Claude chat/task). The branch must reach llm.claude_loop.
    loop = AsyncMock(return_value="ok")
    with patch("llm.claude_loop.chat_with_tools", loop), \
         patch("tool_gateway.inference.resolve_inference_extra", return_value={}), \
         patch("tool_gateway.security.caller_scope", lambda _ctx: contextlib.nullcontext()):
        out = await chat_runtime._dispatch_chat_provider(
            [{"role": "user", "content": "hi"}],
            effective_provider="claude",
            profile=SimpleNamespace(model_id="claude-sonnet-5-5"),
            loop_kwargs={"max_tokens": 4096},
            call_inference_policy=None,
            is_orchestrator=True,
            runtime_kind="chat",
            deepseek_thinking_override=None,
            budget_tracker=None,
            on_progress=None,
            gw_ctx=None,
        )
    assert out == "ok"
    kwargs = loop.await_args.kwargs
    assert kwargs["model"] == "claude-sonnet-5-5"
    assert "client" in kwargs



def test_claude_wire_tools_drop_top_level_combinators_but_validation_keeps_them():
    # The Messages API 400s on a top-level anyOf (knowledge_graph_search's
    # query-or-entity rule); local validation must still enforce it.
    from llm.claude_loop import _ClaudeProtocolAdapter
    from runtime_tools.registry import TOOLS

    adapter = _ClaudeProtocolAdapter(
        client=None, model="claude-sonnet-5-5", tools=TOOLS, tool_handlers={},
        system_prompt="s", max_tokens=1024, max_input_tokens=None,
        recover_input_via_tools=False, on_progress=None, log_event=None,
        thinking=None, output_config=None, provider_idle_timeout_sec=None,
    )
    for tool in adapter.cached_tools:
        assert not {"anyOf", "oneOf", "allOf"} & set(tool["input_schema"]), tool["name"]
    kg = next(t for t in adapter.tool_definitions if t["name"] == "knowledge_graph_search")
    assert "anyOf" in kg["input_schema"]


async def _dispatch_claude(claude_loop, deepseek_loop, stop_reason=None):
    with patch("llm.claude_loop.chat_with_tools", claude_loop), \
         patch("tool_gateway.inference.resolve_inference_extra", return_value={}), \
         patch("tool_gateway.security.caller_scope", lambda _ctx: contextlib.nullcontext()), \
         patch.object(chat_runtime, "deepseek_tool_available", return_value=True), \
         patch.object(chat_runtime, "deepseek_tool_loop",
                      return_value=(deepseek_loop, object(), {})), \
         patch("llm.provider_failover.resolve_deepseek_failover_model",
               AsyncMock(return_value=None)), \
         patch("llm.provider_failover.claude_stop_reason", return_value=stop_reason):
        return await chat_runtime._dispatch_chat_provider(
            [{"role": "user", "content": "hi"}],
            effective_provider="claude",
            profile=SimpleNamespace(model_id="claude-opus-5-6"),
            loop_kwargs={"max_tokens": 16384, "budget_usd": 1.0},
            call_inference_policy=None,
            is_orchestrator=True,
            runtime_kind="chat",
            deepseek_thinking_override=None,
            budget_tracker=None,
            on_progress=None,
            gw_ctx=None,
        )


@pytest.mark.asyncio
async def test_claude_turn_moves_to_deepseek_when_the_daily_cap_is_spent():
    claude = AsyncMock(side_effect=RuntimeError(
        "LLM call denied: daily claude budget $6.50 exhausted ($6.52)"))
    deepseek = AsyncMock(return_value="from deepseek")
    assert await _dispatch_claude(claude, deepseek) == "from deepseek"
    assert deepseek.await_args.kwargs["model"] == "deepseek-flash"


@pytest.mark.asyncio
async def test_claude_turn_starts_on_deepseek_once_the_cap_is_known_spent():
    claude = AsyncMock(return_value="from claude")
    deepseek = AsyncMock(return_value="from deepseek")
    out = await _dispatch_claude(claude, deepseek, stop_reason="daily claude budget spent")
    assert out == "from deepseek"
    claude.assert_not_awaited()


@pytest.mark.asyncio
async def test_claude_request_errors_are_not_retried_on_deepseek():
    claude = AsyncMock(side_effect=ValueError("tool_choice not supported"))
    deepseek = AsyncMock(return_value="from deepseek")
    with pytest.raises(ValueError):
        await _dispatch_claude(claude, deepseek)
    deepseek.assert_not_awaited()
