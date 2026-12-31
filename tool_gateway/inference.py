"""Central inference envelopes for LeninBot agent tool loops."""

from __future__ import annotations

from dataclasses import dataclass


# 800k since 2026-12-31 (operator decision; 160k before): Claude Opus/Sonnet 5.6
# and DeepSeek Flash take 1M-token prompts, so compaction should not start at a
# sixth of the window. Agents on smaller-window or tiered-price models set
# their own max_input_tokens.
DEFAULT_AGENT_MAX_INPUT_TOKENS = 800000
DEFAULT_AGENT_MAX_OUTPUT_TOKENS = 32000
DEFAULT_AGENT_MAX_OUTPUT_CONTINUATIONS = 2
DEFAULT_AGENT_THINKING_POLICY = "tool_loop"
DEFAULT_AGENT_THINKING_BUDGET_TOKENS = 8192

# Only deterministic/read-only calls may be repeated after their bulky result
# is checkpointed. Side-effecting tools must never be suggested for replay.
REPLAY_SAFE_TOOLS = frozenset({
    "check_inbox",
    "check_wallet",
    "commulingo_people",
    "convert_document",
    "fetch_url",
    "fetch_x_post",
    "get_finance_data",
    "knowledge_graph_search",
    "list_agent_tools",
    "list_directory",
    "read_document",
    "read_file",
    "read_manuscript",
    "read_research_notes",
    "read_self",
    "recall_experience",
    "search_documents",
    "search_files",
    "search_manuscript",
    "vector_search",
    "read_corpus_passage",
    "web_search",
})


@dataclass(frozen=True)
class AgentInferencePolicy:
    max_input_tokens: int
    max_output_tokens: int
    max_rounds: int
    budget_usd: float
    max_output_continuations: int = DEFAULT_AGENT_MAX_OUTPUT_CONTINUATIONS
    thinking_policy: str = DEFAULT_AGENT_THINKING_POLICY
    thinking_budget_tokens: int = DEFAULT_AGENT_THINKING_BUDGET_TOKENS


def resolve_agent_inference_policy(spec) -> AgentInferencePolicy:
    """Resolve one AgentSpec into the provider-loop policy envelope."""
    return AgentInferencePolicy(
        max_input_tokens=int(spec.max_input_tokens),
        max_output_tokens=int(spec.max_output_tokens),
        max_rounds=int(spec.max_rounds),
        budget_usd=float(spec.budget_usd),
        max_output_continuations=int(spec.max_output_continuations),
        thinking_policy=str(spec.thinking_policy),
        thinking_budget_tokens=int(spec.thinking_budget_tokens),
    )


def is_replay_safe_tool(tool_name: str | None) -> bool:
    return bool(tool_name and tool_name in REPLAY_SAFE_TOOLS)


def resolve_inference_extra(
    policy: AgentInferencePolicy, provider: str, model: str | None = None,
) -> dict:
    """Resolve provider-specific reasoning controls from the central policy."""
    mode = policy.thinking_policy
    if provider == "deepseek":
        if mode == "tool_loop":
            import bot_config
            return bot_config._get_deepseek_tool_thinking_params()
        if mode == "thinking":
            import bot_config
            return bot_config._get_deepseek_thinking_params()
        if mode == "disabled":
            return {"thinking": {"type": "disabled"}}
        return {}

    if provider == "claude":
        # Current Claude models (Fable 5.2, Opus/Sonnet 5.6, Haiku 5.5) reject
        # budget_tokens and think adaptively when the field is omitted.
        if mode == "thinking":
            return {"thinking": {"type": "adaptive"}}
        if mode in {"tool_loop", "disabled"} and model:
            from llm.provider_registry import claude_thinking_off, model_caps
            off = claude_thinking_off(model)
            if off:
                return {"thinking": off}
            # Opus 5.5/5.6 and Sonnet 5.6 always think; effort is the only control, and
            # `disabled` asks for the least thinking the model offers.
            effort = model_caps(model).loop_effort
            if effort:
                return {"output_config": {"effort": "low" if mode == "disabled" else effort}}
        return {}

    if provider == "openai":
        if mode == "thinking":
            return {"extra_body": {"reasoning_effort": "high"}}
        if mode in {"tool_loop", "disabled"}:
            return {"extra_body": {"reasoning_effort": "none"}}
        return {}

    return {}
