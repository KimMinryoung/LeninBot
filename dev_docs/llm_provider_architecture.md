# LLM Provider Architecture

최종 확인 기준: 2026-09-23 코드 트리와 새 모델의 프록시 실호출. Claude high 티어(Opus 5.6)와 Claude→DeepSeek 전환은 2026-12-31 코드 기준.

LeninBot은 provider와 모델 티어를 런타임 설정으로 해석한다. Telegram chat, background task, autonomous loop, public web chat은 서로 다른 provider 설정을 가질 수 있다.

## Config Sources

| Source | Owner | Purpose |
|---|---|---|
| `config.json` | `bot_config.py` | mutable runtime config saved by Telegram `/config` |
| `config/agent_runtime.json` | `agents/runtime_config.py` | per-agent provider/model/budget/round/input-output/continuation/thinking/tool overlay |
| `llm/provider_registry.py` | provider loops + `bot_config.py` | canonical model IDs, tier keys, display names, pricing, Kimi request/fallback options |
| systemd credentials / env | `secrets_loader.py` | API keys and provider endpoint secrets |

`bot_config.py` defaults are authoritative when `config.json` is missing a key.

OpenAI 호환 tool 변환은 모든 중첩 객체의 필수 필드·닫힌 속성을 확인한 뒤 strict를 켠다.
`uniqueItems`를 포함한 schema는 provider의 strict 제한 때문에 non-strict로 전달한다.
원래 schema와 로컬 중복 검증은 유지한다. CommuLingo 작성의 제출·무편집 도구는 별도 strict wire 변환과 역변환을 거쳐 명시적 strict=true를 전달한다. 선택 속성의 생략과 실제 null 값은 구분한다.

CommuLingo 작성 기본값은 GPT-6 Luna + reasoning none이며 OpenAI strict 제출 경로를 사용한다.
운영 `config/agent_runtime.json`은 Git 추적 대상이 아니므로 기본 AgentSpec·추적되는 `.example`과 별도로 갱신한다. 독립 검토는 DeepSeek을 유지한다.

## Provider Paths

```
Claude
  bot_config._claude
  -> llm.claude_loop.chat_with_tools()
  -> Anthropic Messages API
  failover (Telegram chat/task, telegram.chat_runtime._dispatch_chat_provider):
    -> a turn starts on DeepSeek Flash when the gateway's daily Claude cap
       is spent or a credit refusal paused Claude within the last hour
       (llm.provider_failover.claude_stop_reason)
    -> a running turn is rerun on DeepSeek Flash on the same two refusals
       or a transient provider error (is_claude_failover_error); request
       and tool errors are re-raised
    -> the DeepSeek turn keeps its own OpenAI failover

OpenAI
  bot_config._openai_client
  -> llm.openai_tool_loop.chat_with_tools(client=...)
  -> OpenAI Chat Completions API

Kimi
  bot_config._kimi_client
  -> llm.openai_tool_loop.chat_with_tools(client=...)
  -> Moonshot OpenAI-compatible Chat Completions API

DeepSeek
  bot_config._deepseek_anthropic_client
  -> llm.claude_loop.chat_with_tools(client=...)
  -> DeepSeek Anthropic-compatible Messages API
  failover (Telegram chat/task, telegram.chat_runtime.chat_with_tools):
    llm.provider_failover.run_with_provider_failover
    -> on a transient provider error only, rerun the turn with
       bot_config._openai_client + OpenAI medium tier (Terra)
       via llm.openai_tool_loop.chat_with_tools(provider_label="openai:failover")
    -> no failover when the OpenAI client is missing; config, budget and
       tool errors are re-raised instead of spending twice

DeepSeek web chat / browser automation
  bot_config._deepseek_anthropic_client
  -> llm.claude_loop.chat_with_tools(client=..., thinking={"type": "disabled"})
  -> DeepSeek Anthropic-compatible Messages API

DeepSeek roleplay bot (leninbot-roleplay.service)
  bot_config._deepseek_anthropic_client
  -> llm.claude_loop.chat_with_tools(client=..., thinking={"type": "enabled"}, output_config={"effort": "high"})
  -> DeepSeek Anthropic-compatible Messages API

Personal fiction writer (/writer)
  writer.models._client()
  -> llm.claude_loop.chat_with_tools(client=..., model="claude-fable-5-2", writer tools)
  -> Anthropic Messages API or provider-compatible Messages endpoint (gateway frontier tier)

```

2026-08-04부터 모든 루프 라운드와 registry 원샷 호출은 LLM 게이트웨이(`llm/gateway.py`)를 지난다. 2026-08-05에는 graphiti Gemini, browser-use 매 step, Telegram vision까지 계측을 확장했다. 모든 provider 실키는 key-injection proxy에만 있고 소비 서비스는 proxy readiness 뒤 시작한다. 계측 지점과 정책은 `llm_gateway.md`.

OpenAI-compatible providers share `llm/openai_tool_loop.py`. Claude uses `llm/claude_loop.py` because Anthropic tool-use message structure is different. Since 2026-08-04 both modules are protocol adapters over the single loop engine `llm.agent_loop.run_tool_loop`, which owns the shared control flow (round loop, cancel checks, budget accounting/warnings, tool-batch execution and the missing-result safety net, terminal-tool short-circuit, length continuation, forced-final with finalization tools and the followup-skip heuristic). Provider mechanics — message shapes, streaming/idle guards, cost math, protocol recovery — stay per-module, so control-flow fixes now land once instead of being mirrored by hand. Tool arguments must decode to an object on normal and forced-final rounds; malformed arguments receive an error tool-result and are never executed. OpenAI-compatible malformed argument diagnostics record the JSON error category, argument length and error position without logging draft text; `malformed_json_calls` and `malformed_json_reasons` accumulate in the budget tracker across normal and forced-final responses. Kimi K3 uses `MOONSHOT_API_KEY`, defaults to `https://api.moonshot.ai/v1`, and sends model ID `kimi-k3`. K3 always reasons and currently accepts only `reasoning_effort=max`; the Kimi path preserves the API's `reasoning_content` in replayed assistant messages across tool and continuation rounds while keeping it out of the user-facing answer, as required by Moonshot's multi-turn/tool-call protocol. Budget accounting uses Moonshot's launch pricing ($3/M cache-miss input, $0.30/M cache-hit input, $15/M output). The official API reference is [Kimi API Quickstart](https://platform.kimi.ai/docs/api/quickstart).

(Kimi content-filter 시 DeepSeek으로 요청 단위 스위칭하던 폴백 계약은 2026-08-04 제거됨 — Kimi 미사용 상태에서 루프 복잡도만 키우고 있었다. Kimi의 `reasoning_effort=max`, `max_tokens`, reasoning replay 옵션은 여전히 `llm.provider_registry.kimi_openai_tool_options()`가 소유하며 Telegram, public web chat, A2A가 같은 설정을 사용한다.)
Since 2026-09-25 every DeepSeek **tool loop** — Telegram chat, background tasks, the hourly autonomous project loop, A2A (`leninbot-a2a-api.service`), public web chat, browser worker tasks, the roleplay bot, the DeepSeek writer models and any CommuLingo binding explicitly configured for DeepSeek — takes its loop, client and options from `bot_config.deepseek_tool_loop()`, which uses DeepSeek's OpenAI-compatible endpoint (`_deepseek_client` + `llm.openai_tool_loop`, thinking in `extra_body`, `max_tokens`, no `parallel_tool_calls`, `preserve_reasoning_content` when thinking is on). The Anthropic-compatible endpoint returned `input: {}` for long tool arguments (2,600-2,900 output tokens) with no raw text to recover. `DEEPSEEK_TOOL_LOOP_PROTOCOL=anthropic` restores the previous `claude_loop` path everywhere. browser-use automation (`browser/use_agent.py`) is not one of our tool loops and still uses its own `ChatAnthropic` adapter; one-shot `messages.create` scripts are unchanged. Agent/task DeepSeek paths resolve `thinking_policy=tool_loop` through `tool_gateway.inference`; the current `DEEPSEEK_TOOL_THINKING_MODE` default is off, and operators can enable it centrally without per-call overrides. `llm/claude_loop.py` preserves `thinking` and `redacted_thinking` assistant content blocks in replayed tool-call turns so DeepSeek receives the reasoning payload it requires on follow-up requests. Public web chat and browser automation deliberately keep DeepSeek Flash in non-thinking mode (`thinking={"type": "disabled"}`): web chat does it for lower latency, while browser automation does it because browser-use relies on forced structured tool calls and DeepSeek does not support that path with thinking enabled. DeepSeek Flash now accepts image content through its Anthropic-compatible Messages endpoint (verified through the local proxy with an image input). The installed browser-use 0.12.5 still forces `use_vision=False` for DeepSeek, so this integration runs a non-vision DOM/tool controller first and retries with the configured Google/OpenAI vision fallback only if that attempt fails. Browser-use `history.is_successful()` supplies the final success flag; a completed but unsuccessful `done` action is not treated as success.

The roleplay bot (`leninbot-roleplay.service`, `roleplay/bot.py`) is a separate runtime, not the Cyber-Lenin orchestrator, and does not read `config.json`'s `provider`/`chat_model` keys. It pins the DeepSeek provider/model while routing through the proxy: `bot_config.deepseek_tool_loop()` (OpenAI-compatible endpoint), model `deepseek-flash` (via `_resolve_deepseek_model("deepseek_flash")`), with thinking **enabled** (`reasoning_effort=high`). Thinking is on for answer quality; `preserve_reasoning_content=True` keeps the reasoning in `reasoning_content` for replay and out of the user-facing reply. The bot ignores the global `DEEPSEEK_THINKING_MODE` env and sets its thinking inline.

The personal fiction writer (`/writer`, `api_routes/writer.py`, `services/novel_writer_api.py`, `writer/`) is separate from normal provider selection but not from gateway enforcement. Its role-level inference envelopes are centralized in `writer.config.WRITER_CALL_POLICIES` (input/output ceilings, rounds, output continuations, thinking policy); the heavy `main` and `revision` roles use 950k input (writer-owned) and the shared 32k gateway output default, while `diagnosis`, `line_edit`, and `research` retain smaller explicit role limits; input overflow uses durable summaries plus chapter-boundary anchor replay rather than silent truncation. It uses the shared `llm.claude_loop.chat_with_tools` path with `model="claude-fable-5-2"` by default and can route explicitly selected DeepSeek or Kimi K3 writer models: Kimi through its Anthropic-compatible client, DeepSeek through `writer.models.writer_chat`, which sends it to the OpenAI-compatible loop (system blocks joined into one prompt, thinking moved to `extra_body`). The Claude writer client uses the proxy's shared `anthropic` route and `ANTHROPIC_API_KEY`. Kimi Writer uses the proxy's Moonshot Anthropic-compatible route, model `kimi-k3`, and K3's default thinking. The dedicated process is `novel-writer-api.service` and starts after the proxy is ready.

코드의 `local` 선택지는 호환 경로로 남아 있다. 현재 운영 대상으로 사용하지 않는다(2026-09-07 사용자 확인).

Roleplay output recovery (2026-09-11): `ROLEPLAY_MAX_TOKENS` defaults to 32768 because reasoning and visible text share the output allowance. The bot enables `continue_on_length` with at most one continuation. The Anthropic adapter asks for brief reasoning and a concise answer when truncation leaves only thinking blocks; partial visible answers use the existing continuation path. Recovery preserves thinking privacy. Empty/fallback replies are not saved as assistant history, and existing exact `EMPTY_RESPONSE_FALLBACK` rows are excluded when loading context (the stored rows remain intact). Changing Python defaults requires restarting `leninbot-roleplay.service`; an explicit environment override still takes precedence.

## Runtime Config Keys

공용 tool-loop 반환값에는 최종 답변과 그 continuation만 포함한다. 도구 호출 전
코멘터리는 `budget_tracker.progress_text`에 별도로 남고 `final_response`와 사용자
답변에 합쳐지지 않는다. OpenAI 호환 provider의 reasoning 전용 필드는 공개하지
않으며 프로토콜 replay는 유지한다. content 맨 앞의 think/thinking/analysis 블록과
닫히지 않은 추론 prefix도 답변에서 제외한다. 일반 답변 안의 인용된 태그는 유지한다.

| Key | Values | Applies to |
|---|---|---|
| `provider` | `claude`, `openai`, `deepseek`, `kimi`, `local` | Telegram chat |
| `chat_model` | `high`, `medium`, `low` | Telegram chat tier |
| `task_provider` | `default`, `claude`, `openai`, `deepseek`, `kimi`, `local` | delegated/background tasks |
| `task_model` | `high`, `medium`, `low` | task tier |
| `webchat_provider` | `claude`, `openai`, `deepseek`, `kimi` | public web chat, API restart required |
| `webchat_model` | `high`, `medium`, `low` | public web chat tier |
| `autonomous_provider` | `default`, `claude`, `openai`, `deepseek`, `kimi`, `local` | hourly autonomous loop |
| `autonomous_model` | `high`, `medium`, `low` | autonomous tier |

`task_provider=default` inherits `provider`. `autonomous_provider=default` inherits the resolved task provider. Public web chat deliberately does not allow `local`.

Browser automation runs inside the separate `leninbot-browser.service` process. `browse_web` defaults to `mode=computer`, using OpenAI Responses' native `computer` tool in a fresh headless Playwright Chromium context: GPT-6 Luna (`tier:low`) by default or GPT-6.1 Sol (`tier:high`). The tool caller may supply `start_url` or a URL in the task; without one, it starts at Google Search. The action loop captures screenshots and executes mouse/keyboard requests automatically, limits model calls and run time, and returns a completion flag only when the model explicitly writes `STATUS: COMPLETED`. This mode does not use saved browser cookies or the browser-use vision fallback. It controls a browser page; full desktop apps do not yet have an action executor. The existing LLM proxy and audited OpenAI client carry all Responses calls. The older DeepSeek browser-use path remains available with explicit `mode=agent`. The outer Browser Agent worker still uses its own provider setting in `config/agent_runtime.json`.

Browser-use `mode=agent` has its own environment overrides:

| Env | Default | Meaning |
|---|---|---|
| `BROWSER_USE_PROVIDER` | `deepseek` | Primary browser-use provider; supported values are `deepseek`, `google`, and `openai`. Claude/Anthropic is deliberately mapped back to DeepSeek for cost control. |
| `BROWSER_USE_MODEL` | provider default | Optional primary browser-use model override. |
| `BROWSER_USE_VISION` | `auto` | `auto` disables screenshots for DeepSeek and enables them for Google/OpenAI; explicit true/false values override this. |
| `BROWSER_USE_VISION_FALLBACK` | `auto` | Enables one retry with a vision-capable provider after a failed DeepSeek non-vision browser-use attempt; set to `off` to disable. |
| `BROWSER_USE_VISION_FALLBACK_PROVIDER` | `google` | Vision retry provider; supported values are `google` and `openai`. |
| `BROWSER_USE_VISION_FALLBACK_MODEL` | provider default | Optional vision fallback model override. |

DeepSeek general/roleplay thinking is controlled by the following environment variables. Delegated-agent `thinking_policy=tool_loop` instead uses `DEEPSEEK_TOOL_THINKING_MODE` and `DEEPSEEK_TOOL_THINKING_EFFORT`; an explicit per-agent `thinking_policy` of `thinking`, `disabled`, or `model_default` overrides that tool-loop choice through the gateway. Browser is explicitly `disabled` in `config/agent_runtime.json` because forced structured browser calls do not support the thinking path.

DeepSeek Anthropic-compatible thinking is controlled by environment variables:

| Env | Default | Meaning |
|---|---|---|
| `DEEPSEEK_THINKING_MODE` | `thinking` | `thinking` enables DeepSeek thinking; `thinking_max` forces max effort; `disabled`/`non-thinking` disables it |
| `DEEPSEEK_THINKING_EFFORT` | `high` | `high` or `max`; invalid values fall back to `high` |

## Tier Resolution

| Tier | Claude | OpenAI | DeepSeek | Kimi | Local |
|---|---|---|---|---|---|
| `high` | `claude-opus-5-6` alias | `gpt-6.1-sol` | `deepseek-flash` | `kimi-k3` | local backend model |
| `medium` | `claude-sonnet-5-6` alias | `gpt-6.1-sol` | `deepseek-flash` | `kimi-k3` | local backend model |
| `low` | `claude-haiku-5-5` alias | `gpt-6-luna` | `deepseek-flash` | `kimi-k3` | local backend model |

Claude aliases are resolved lazily through Anthropic Models API and cached in-process. OpenAI, DeepSeek, Kimi, and local model IDs resolve synchronously from `llm/provider_registry.py` or local backend config. GPT-6.1 Sol covers high and medium, and Luna covers low; historical `gpt56*` and `gpt-6-sol` selections resolve to GPT-6.1 Sol. GPT-6 agent tool loops (`is_gpt6_model`, including `gpt-6.1-*`) use Responses API, which supports reasoning with function calls; the loop replays returned reasoning items with tool outputs. GPT-6.1 Sol and Astra have no `none`/`minimal` reasoning effort, so the loop lifts those to `low` (`openai_reasoning_effort`), and they serve function calls only through Responses: browser-use, which drives tools via Chat Completions with `reasoning_effort=none`, falls back to Luna for them and the proxy refuses such requests. Kimi currently has one model in all three tiers, so the tier changes budget/display grouping but not the upstream model ID.

Direct proxy clients select a provider route and send `model="tier:high|medium|low"`; Claude/OpenAI also accept `tier:frontier`. Gemini image-generation models listed in `provider_registry.GEMINI_IMAGE_MODELS` (they share the `generateContent` path with text) pass the proxy's model gate unchanged; other unregistered IDs are still refused (2026-12-31). Gemini's registry tiers are Pro 3.1 Preview (high), Flash 3.8 (medium), and Flash-Lite 3.5 (low). Claude's frontier tier is Fable 5.2, its medium tier Sonnet 5.5 (non-default sampling, forced `tool_choice` and prefill return 400; `thinking: disabled` also 400s, and its off switch is `{"type": "between_tools"}` at effort high or below — the proxy converts `disabled` to it, refuses it at `xhigh`/`max`, and refuses `disabled` outright for Opus 5.5/5.6 and Fable 5.1/5.2; agent policies `disabled`/`tool_loop` map per model through `claude_thinking_off`), and its low tier Haiku 5.5 (adaptive thinking on by default; `temperature`/`top_p`/`top_k`, `budget_tokens`, and assistant prefill return 400; prompts over 100K tokens bill at $0.50/$2.50 instead of $0.10/$0.50, which the cost estimators apply), while Writer keeps its separate `fable`/`fable_fast` effort choices. Claude's high tier is Opus 5.6 (2026-12-31; `claude-opus-5-5` requests resolve to it). Its medium tier is Sonnet 5.6 (2026-12-31; `claude-sonnet-5-5` requests resolve to it), which, unlike Sonnet 5.5, has no thinking off switch: the proxy refuses `thinking: disabled` for it, the `between_tools` conversion described below no longer applies to any tier target, and agent loops state `medium` effort as on Opus. It requires 30-day data retention on the organization, always thinks, and returns a 400 when a replayed thinking block follows a rewritten history, where the 5.5 models may pass stale reasoning through. The Claude loop therefore sends `thinking.block_binding.prefix_mismatch_behavior: "drop_block"` (beta `thinking-binding-controls-2026-08-01`) from the first staged compaction of a call to its end, for every model whose capability row sets `preserved_thinking`; calls that never compact send nothing extra, and `cache_control` moves do not count as edits ([prefix checks](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks)). Agent policies `tool_loop` and `disabled` state effort on Opus 5.5/5.6 (`loop_effort`, `medium`; `disabled` sends `low`) because effort is their only thinking control. Claude chat/webchat runs get at least 16,384 output tokens (`runtime_profile.CLAUDE_MIN_OUTPUT_TOKENS`), since thinking counts toward `max_tokens`. A classifier refusal ends the turn with `stop_reason=refusal` in the budget tracker; server-side `fallbacks` is not sent. `llm.provider_registry.CURRENT_TEXT_MODELS` is the one maintained catalog for those tier targets. Request-shape rules that differ by model (Claude's thinking-off value and its effort ceiling, GPT-6 Responses routing, `none` effort, Chat Completions tools) live in one `MODEL_CAPABILITIES` row per model, which the proxy, tool loops, agent policy and browser-use read through `model_caps()`; a release adds a catalog entry, a capability row, a price and a display name, and `test_every_current_model_is_fully_registered` names whichever is missing. Prompts over 272K tokens on GPT-6 Astra/Sol bill 2x input and 1.5x output, and Anthropic cache writes are priced per TTL (1-hour 2x input, 5-minute 1.25x). [Provider IDs are pinned snapshots](https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions), so a future release requires updating this catalog; the gateway rejects unregistered text IDs instead of silently calling an older version. Embedding, image, and other non-text endpoints retain their own model selections.

과금 계산의 모델별 요율·캐시·장문 구간은 `llm/provider_registry.py`가 소유한다. 문서에 프로모션 가격표를 복제하지 않는다. 외부 최신 가격 검증과 저장소 계산 정책 확인은 별개다.

DeepSeek V4.1 Flash는 2026-09-10 갱신된 사용자 제공 이메일 공지와 운영 프록시의 upstream `/deepseek/models` 응답을 근거로 적용했다. 실제 모델 목록은 `deepseek-flash`, `deepseek-v4-pro`이며 정식 Flash ID는 `deepseek-flash`다. 이후 [공식 출시 공지](https://api-docs.deepseek.com/updates/#deepseek-v41-flash-release)에서도 ID와 출시를 확인했다. 사용자 요청에 따라 DeepSeek의 모든 티어와 기존 `deepseek_pro`/`deepseek_flash` 선택 별칭을 `deepseek-flash`로 해석한다. 에이전트의 저장된 Pro 별칭도 즉시 Flash를 사용하며, 원샷 번역·브라우저·Writer의 직접 모델 ID도 바꿨다. 모델 티어·별칭 해석은 `provider_registry.resolve_deepseek_model()`이 소유하며 bot_config와 브라우저 두 경로가 공유한다. 옛 `deepseek-v4-pro` ID도 실행 시 Flash로 정규화하며 과거 ID의 비용 행은 보존한다. 현재 에이전트·주기 작업 설정은 `deepseek_flash`를 사용하고, 옛 `deepseek_pro`는 저장값 호환에만 남긴다. Writer는 Flash 항목 하나만 표시하며 옛 Pro 선택은 읽기/설정/실행 경계에서 Flash 선택으로 정규화한다.

요금은 Flash가 2026-09-10 04:00 UTC부터 새 단가·평일 피크 규칙을 사용한다. 실제 `deepseek-v4-pro` 요청의 비용 추정은 2026-09-14 04:00 UTC까지 기존 단가를 유지하고 그 이후 Flash 요금을 적용한다. 평일 피크 규칙은 공식 요금표에 따라 9월 10일 전환부터 두 모델 모두에 적용하며, Pro 단가 전환일과 분리한다. 과거 V4 ID의 비용 계산은 보존한다. 런타임 Python 모델 매핑은 서비스 재시작, 원샷 JSON은 다음 resolve 때 반영한다.

Kimi non-secret and secret settings:

| Setting | Default | Meaning |
|---|---|---|
| `MOONSHOT_API_KEY` | unset | Moonshot API token; client stays disabled until present |
| `MOONSHOT_BASE_URL` | `https://api.moonshot.ai/v1` | OpenAI-compatible API root |
| `MOONSHOT_ANTHROPIC_BASE_URL` | `https://api.moonshot.ai/anthropic` | Anthropic-compatible API root used by Novel Writer |
| `KIMI_MIN_OUTPUT_TOKENS` | `16384` | Minimum chat/web completion budget; K3 reasoning and visible output share this ceiling |

After adding the credential and restarting the relevant service, choose `kimi` through Telegram `/provider` or set `provider`, `task_provider`, `autonomous_provider`, or `webchat_provider` in runtime config. No live API call is made while the key is absent.

## Agent Overrides

Each `AgentSpec` may set `provider` and `model`. `None` means follow task config. Its inference envelope is resolved centrally by `tool_gateway.inference`: `max_input_tokens`, `max_output_tokens`, `max_output_continuations`, `thinking_policy`, `thinking_budget_tokens`, `max_rounds`, and `budget_usd`. Provider wrappers receive that single resolved policy rather than choosing token or thinking settings independently. `thinking` maps to DeepSeek thinking mode, Claude extended thinking with the configured budget, and GPT `reasoning_effort=high`; `disabled` maps to explicit non-thinking behavior where the provider supports it, while `model_default` omits provider reasoning controls. Current example overlay (`config/agent_runtime.json.example`) pins:

| Agent | Default override |
|---|---|
| `programmer` | `provider="codex"`; Codex CLI owns the actual code execution tool loop |
| `autonomous_project` | DeepSeek Pro, lower budget, publication finalization tools |
| `commulingo_curator` | DeepSeek Pro for Korean people/glossary document creation and enrichment |
| `browser`, `scout`, `stasova`, `diary` | DeepSeek by default |
| `analyst`, `diplomat`, `visualizer` | inherit task config unless overridden |

The operational programmer override in `config/agent_runtime.json` pins
`provider="codex"` and `model="gpt-6-astra"`. Agent lookup reloads this overlay
on file changes. The Codex model selector respects this override before its
adapter default; already-running Codex processes keep their launch model. The generic
Codex adapter default is used only when an agent has no explicit model.

`AgentSpec.effective_provider()` renders `codex`, `moon`, and `local` prompts as local/Markdown format. Claude gets XML-style rendering; OpenAI-compatible providers get Markdown rendering through `llm/prompt_renderer.py`.

The browser worker accepts tier names, legacy model aliases such as `deepseek_flash`, and official API model IDs, but normalizes them before sending requests upstream. `config/agent_runtime.json` should prefer official API IDs. Browser-use calls the provider through the LLM proxy and `_AuditedBrowserChatMixin` applies policy/usage audit to every agent step. Native computer mode uses `AuditedAsyncOpenAI.responses.create` through that same proxy.

## Model Context Injection

`get_current_model_selection(kind, provider_override=None)` returns provider, tier, alias, model ID, display name, and resolution status for `chat`, `task`, `autonomous`, and `webchat`. Telegram and task prompts inject this metadata so the model sees the actual runtime model selection.

Use `scripts/model_runtime_audit.py` to print the current surface-level and per-agent provider/model/budget/input-output/continuation/thinking policy. Add `--json` for a full machine-readable snapshot.

Do not hardcode model names in prompts or docs beyond describing current maps. Use `bot_config.py` as source of truth.

## Public Web Answer Finalization

Public web chat applies one provider-independent finalization step after the
Anthropic/OpenAI-compatible loop returns and before it persists or emits the
terminal `answer` event. It normalizes successful web-search/page-fetch citations
to body footnotes with URL-only definitions and drops citations to URLs that did
not appear in this run's successful tool output. It also fails closed on requests
to mutate stored/public content because the public persona tool profiles are
read-only. The common prompt contract lives in `services/web_personas.py`; the
enforcement and URL extraction live in `services/web_chat_text.py`, alongside
pure history, feedback, regeneration and tool-trace formatting.
`services/web_chat_store.py` owns history/feedback queries and persistence;
`services/web_chat.py` retains persona tools, provider invocation and the
server-owned background/SSE lifecycle.

The handler's `_invoke_web_model` shares OpenAI/Kimi call options while retaining
Kimi-specific reasoning settings and the DeepSeek Anthropic-to-OpenAI failover
path. String and dictionary responses are normalized once into the same public
completion fields. Citation selection and rendering use the same parser, so
Markdown destinations (including URLs with parentheses) keep their exact source
association even when they occur beyond the first three retrieval results.

## Error Recovery and Tool Conversion

OpenAI 호환 응답은 `stop`/`length`/`tool_calls`/`function_call` 종료 사유를 받아야
완료다. 스트림 EOF를 기본 `stop`으로 간주하지 않는다. 종료 사유가 없거나 그 밖의
값(DeepSeek `insufficient_system_resource`, `content_filter` 등)이면 `_api_call`이
`IncompleteProviderResponseError`(전송 오류 계열)를 올려 같은 모델 요청을 제한적으로
재시도하고, 소진되면 provider failover로 넘어간다. 미완성 tool delta는 실행하지 않는다.
provider가 `stop`을 보내고도 문장 중간에서 멈춘 경우는 감지하지 않는다.
스트림 연결은 정상·오류 종료 모두 닫는다. 모델 응답별 request ID, 종료 사유,
출력 한도, 실제 출력 토큰 수를 로그에 기록하여 전송 중단과 `length`를 구분한다.
`length`/`max_tokens` 이어받기는 원래 공백을 보존하고 응답 조각 사이에 임의의
개행을 넣지 않는다. 따라서 단어 중간에 끊긴 응답도 같은 답변으로 연결된다.

For delegated agents, both Anthropic and OpenAI-compatible loops enforce the gateway input ceiling. When tool output growth crosses it, `llm/context_compaction.py` compacts the request in stages and stops as soon as it fits:

1. Large results (>800 chars) from explicitly replay-safe read-only tools become replay checkpoints; the preceding tool call keeps its exact name and arguments, so the complete source can be retrieved again.
2. Other large results, except the newest round's, are cut to a 600-character head with a marker giving the original length and stating that re-running the call will not recover the rest. Side-effecting results never get a replay instruction.
3. The oldest whole tool rounds are removed, keeping the newest two intact, and a deterministic structural digest of the removed rounds (tool name, argument excerpt, status, result excerpt, assistant text excerpt) is appended to the first user message. The digest is generated from the removed protocol blocks, not by a model, and tells the model that listed side-effect calls already ran.

Cuts land on round boundaries, so every remaining `tool_use`/`tool_calls` keeps its result. Only when all three stages still exceed the ceiling does the call fail with the ceiling error. A call that must answer in text (forced final without finalization tools, the follow-up after one) keeps the unchanged `tools` list and sends `tool_choice: none` on Claude models with preserved thinking: leaving `tools` out is an edit to the prefix their thinking blocks are checked against and returns 400 on Fable 5.2 and Opus/Sonnet 5.6.

Both loops apply the result to their working message list, so later rounds build on the compacted history. The Anthropic loop (`_fit_history` in `llm/claude_loop.py`) compacts once the request passes the ceiling and then aims at 75% of it (`COMPACTION_TARGET_RATIO`): the following rounds append to an unchanged prefix and read it from the prompt cache until the headroom is used up. Until 2026-12-31 it compacted a per-request copy down to the ceiling itself, which moved the rewrite boundary every round and re-wrote most of the cached history each time (an Opus diary run paid $0.62–0.67 a round instead of $0.20–0.28). The OpenAI loop compacts to the ceiling without headroom.

The ceiling check uses `estimate_text_tokens` (CJK ≈ 1 token/char, other ≈ 4 chars/token) scaled by a per-call `InputTokenCalibrator` (`llm/tool_loop_common.py`). After each response the adapter compares the raw estimate it sent with the provider's reported input (`input_tokens + cache_creation_input_tokens + cache_read_input_tokens` for Anthropic, `prompt_tokens`/`input_tokens` for OpenAI-compatible), smooths the ratio (EMA 0.5, clamped 0.6–4.0, requests under 1,000 raw tokens ignored), and scales later estimates by it. The first request of a call is uncalibrated. Output-length stops continue from the exact cutoff up to the configured bounded continuation count.

Provider-facing tool definitions are compacted before API calls: long human-readable `description` strings in tool definitions and nested schemas are shortened, while tool names, schema keys, types, enums, defaults, and required fields are preserved. This reduces prompt overhead without changing execution capabilities.

`llm/openai_tool_loop.py` converts Anthropic-style tool definitions to function tools and normalizes malformed tool-call messages. GPT-6 uses Responses API with stateless replay of encrypted reasoning items, function calls, and function outputs; older OpenAI-compatible providers keep Chat Completions. It also handles:

- tool-call/result pairing validation
- text-only recovery only for positively identified tool protocol 400s before any
  side-effect succeeds; general 400/auth/schema errors are not rewritten or replayed
- no model replay after a successful side-effect if a later protocol/transport error
  occurs; the loop returns the completed-work fallback report instead
- malformed/non-object function arguments as synthetic errors, never `{}` handler calls
- result truncation for large tool output, with a larger cap for pagination-capable read tools (`fetch_url`, `read_file`, `read_document`, `read_self`) so their own offset/next-hint contracts remain usable
- forced final response after budget/round exhaustion

`llm/claude_loop.py` owns the Anthropic-native equivalent and pricing/cost accounting for Claude calls and non-web DeepSeek agent-harness calls. The round/forced-final control flow of both loops is the shared engine `llm.agent_loop.run_tool_loop` (see above); `tests/test_claude_loop_rounds.py`, `tests/test_openai_loop_rounds.py`, and `tests/test_agent_loop_engine.py` pin its contracts. DeepSeek OpenAI-compatible DSML argument spillover is treated as provider serialization leakage, not as an autonomous publication policy or content gate.

Both Anthropic-native Claude calls and Anthropic-compatible DeepSeek calls retry transient provider failures at the API-call boundary: connection/timeouts, 408/409/429, 5xx, and 529 are retried up to three attempts with a short backoff. Non-transient protocol/auth/schema errors are not retried. Streaming callers can opt into a provider idle timeout; `/writer` uses it so a DeepSeek stream that returns HTTP 200 but then produces no text/final event is converted into a transient timeout and retried server-side. For streaming callers such as `/writer`, retry progress can be surfaced as `provider_retry`; final `done` still comes from the successful response, and already-executed local tools are not duplicated because retries happen before each model response is processed.

## Read-only effective configuration audit

`ops/model_runtime.py` owns the allowlisted snapshot used by
`scripts/model_runtime_audit.py` and operator MCP `get_effective_runtime_config`.
`llm.runtime_profile.runtime_limits` is shared with execution for token/round/budget
defaults. The snapshot includes source chains and explicitly labels current-process
interpretation; running service application is unknown without live attestation.
