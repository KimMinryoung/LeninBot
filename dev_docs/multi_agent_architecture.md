# Multi-Agent Architecture

최종 확인 기준: 2026-07-12 코드 트리.

Telegram is the full multi-agent runtime. The orchestrator receives user messages, answers directly when appropriate, or creates database-backed tasks for specialist agents. PostgreSQL is the durable task record (including the mission agent board and the /cancel signal); Redis holds incremental tool progress and short-lived shared state.

## High-Level Flow

```
Telegram user
  -> telegram/bot.py orchestrator
      -> direct answer through provider tool loop
      -> delegate/multi_delegate/run_agent tools
          -> telegram/task_store.py / telegram_tasks
          -> telegram/tasks.py worker
              -> agents/<name>.py AgentSpec
              -> runtime_tools filtered by allow-list
              -> task result in DB
      -> orchestrator report callback to user
```

The orchestrator's `route_task` advisor classifies a task with a System One decision first (Jev via `task_routing_decision`, confidence-gated) and falls back to the `task_routing_advisor` LLM call below the threshold; see [Jev task routing](jev_system_one_adoption.md#태스크-라우팅). The orchestrator's own `delegate()` choice remains final.

The orchestrator has a limited tool set and does not directly edit code/files. Code work is delegated to `programmer`, whose current spec is a Codex CLI handoff rather than a normal broad Python tool set.

For CommUlingo content, the Telegram orchestrator and delegated `analyst` may read with `commulingo_people` and write only through six target-specific narrow tools: person create/update, section save, event link, office-row save, and term create. The removed generic union write tool is not present in the global registry. Tool visibility is filtered by `tool_gateway.selection`; calls then pass through `tool_gateway.dispatcher` authorization/audit before the narrow handler reaches the shared CommUlingo normalization, validation, revision, and transactional write core.

## Registered Agents

Registered in `agents/__init__.py`:

| Agent | Role | Current notes |
|---|---|---|
| `programmer` | code writing, modification, debugging | delegated to Codex CLI; normal tool list only includes `list_agent_tools` |
| `analyst` | information analysis and KG cross-validation | uses search, corpus, KG, report/private-report tools |
| `scout` | external platform reconnaissance and web patrol | uses web/fetch/social/platform tools |
| `browser` | browser automation | talks to `browser/worker.py`; `browse_web` defaults to GPT-6 Luna native computer use, with browser-use available via `mode=agent` |
| `visualizer` | image prompt/design specialist | image/media and publication support |
| `diary` | scheduled diary writer and published diary maintenance owner | terminal `save_diary` is allowed only for the configured scheduled prompt `[diary] Write a periodic diary entry`, and that run is terminal-required: a prose-only ending gets one reminder, then a forced-final call that exposes only `save_diary`; a run without an observed persisted publication fails with an unverified goal (prose is never saved as a fallback entry); `save_diary` runs an editorial diagnose→revise pass (`telegram/diary_editorial.py`) before Stasova review; other diary tasks run autonomously with maintenance tools such as `edit_content`, including diary edit/delete/unpublish actions |
| `stasova` | publication OpSec reviewer | small read/fetch/write tool set and low budget |
| `diplomat` | A2A and email communications | external communications tools |
| `autonomous_project` | scheduled long-term project agent | T0 research and cyber-lenin.com publication tools |
| `commulingo_curator` | scheduled CommuLingo people/glossary curator | Stage-specific CommuLingo editing; current model and operating state are defined in `commulingo_pipeline.md` |

Each agent is an `AgentSpec` with prompt IR or legacy prompt, tools, finalization tools, terminal tools, provider override, budget, input and output token ceilings, bounded output continuation, thinking policy, max rounds, and political-line inclusion flag. The current executable tool matrix is maintained in `dev_docs/agent_tool_matrix.md`.

`commulingo_curator` supplies the stage-specific agent spec for the durable editor pipeline. The current workflow, model, budget, paused timer and manual execution paths are owned by [commulingo_pipeline.md](commulingo_pipeline.md). The older people/term maintainer runners remain manual legacy paths; they are not the production default.

Person nationality and name ingestion uses two explicit invariants at that same boundary. `nationalOrigin` means national/ethnic background, never birthplace or place of death (legacy `origin` is normalized internally). Patronymic PATCHes merge omitted Korean, English, and native-script subfields instead of replacing the whole row; Korean/English must be paired, Cyrillic native names with a localized patronymic require `cyrillicPatronymic`, and a base native name may not embed the separately stored patronymic.
New Russian-language person discovery and creation prompts also state the official Korean transcription rule for `ш`: it is `시`, combines with a following vowel (`ша`→`샤`, `ше`→`셰`, `шу`→`슈`), and remains `시` before a consonant (`Штеменко`→`시테멘코`, `Шпигельглас`→`시피겔글라스`). Human-reviewed recurring variants are auto-normalized through `config/commulingo_name_normalization.json`; the rule explicitly preserves original-language or established Korean conventional exceptions instead of applying a blind global `슈`→`시` replacement.

The Korean national-background label for code `georgia` is canonicalized to the Soviet-era form `그루지야` at write time. Modern citizenship labels remain `조지아`.
Korean public content is also normalized recursively at the common write
boundary (`조지아` → `그루지야` in `ko` fields, including nested career and
event-link copy). The `citizenship` subtree is excluded so modern citizenship
continues to display `조지아`.

CommuLingo curator prompts describe at most one supported edit: discovery
selects a candidate, and insufficient-evidence/no-useful-edit cases use the
stage's no-edit/no-candidate path when exposed, otherwise report the blocker.
The existing runner and write-boundary checks still enforce each stage.

## CommuLingo Research Continuity

The replacement `commulingo/pipeline/` runtime persists discovery, research, draft,
validation, independent review and submission as PostgreSQL stages. It uses short
stage-specific curator prompts and the existing independent reviewer; no delegated
worker or new public agent is registered. The editor workflow, shared daily budget, term editorial service and current timer pause are specified in
`commulingo_pipeline.md`.

`commulingo/research_memory.py` owns a local SQLite evidence store at
ignored `data/commulingo_research.sqlite3`. People stages, gap workers, event
stages and term stages reuse research across attempts and process restarts.
Gap IDs and person IDs identify their work; event IDs plus current body content
separate successive sections; term material identifies its survey. Other stages
fall back to the exact task/stage identity. These keys prevent one target's
draft from being supplied to another. No new search-count or daily-budget limit
is introduced.

Successful `web_search`, `fetch_url`, `wiki_search`, `wiki_get` and `vector_search`
results are stored with exact arguments and retrieval timestamps for 14 days.
News/finance/time-filtered search expires after 60 seconds, empty web searches
after 5 minutes, and `use_cache=false` bypasses reuse. Mutable dictionary reads
always run live. Complete results up to 120,000 characters can be replayed;
larger results are not cached. Each attempt receives a bounded evidence preview
(24k characters), the complete last rejected write payload/error, and a preview
of the last assistant output marked as an unverified draft. External content
retains the untrusted-source boundary; cached snippets do not become verified
citations. Repeating an exact read recovers its complete saved text. The store
purges records older than 14 days when opened; SQLite transactions merge
independent calls without a shared JSON-file overwrite race.

CommuLingo's approved efficiency update shares successful `fetch_url`/`wiki_get`
raw results across authoring tasks using exact tool arguments, with the same
14-day expiry and original retrieval timestamp. Search results and rejected
drafts remain task-scoped; person drafts include topic/revision and event drafts
include a body hash. This is an expiring working cache, not a permanent public
source archive. Independent review does not use the authoring cache: it retrieves
its own numbered source snapshots. The earlier restriction against sharing
working source copies is superseded for this bounded cache by that update.

People, gap, event and term stages now share `_call_curator_stage` and a durable
run budget; see `commulingo_editorial.md`. The common LLM loop updates usage even
on exceptions/cancellation so completed calls are charged to failed jobs too.

Schema rejections before handler execution are observed through the optional
context-local `tool_gateway.observations` callback. Structured handler
rejections also retain the full draft and citations. Known schema, field,
length, punctuation and internal-reference errors enter repair mode: reuse
saved evidence and correct the existing payload, with live `commulingo_people`
lookups allowed; fresh external research is rejected until the write is repaired.
Evidence-related/other rejections do not force this mode. A successful matching
write clears the rejected draft. No write success is cached or replayed; gateway
authorization, validation and audit still run before each wrapped handler.

Verify with `venv/bin/python -m unittest discover -s tests -p test_commulingo_research_memory.py`.
Scheduled processes pick up the code on their next start. Existing pre-change
research cannot be recovered from argument-only audit logs; reuse starts with
results captured after this change.

## Runtime Overlay

`config/agent_runtime.json` can override registered specs without editing Python. The example file shows supported keys:

- `provider`
- `model`
- `budget_usd`
- `max_rounds`
- `max_input_tokens`
- `max_output_tokens`
- `max_output_continuations`
- `thinking_policy` (`tool_loop`, `thinking`, `disabled`, or `model_default`)
- `thinking_budget_tokens` (Claude extended-thinking token budget; must be below `max_output_tokens`)
- `finalization_tools`
- `terminal_tools`
- `skip_orchestrator_report`

`agents/runtime_config.py` reloads this overlay when specs are requested. The default inference envelope is owned by `tool_gateway.inference` (800k estimated input since 2026-12-31, 160k before; Opus/Sonnet 5.6 and DeepSeek Flash take 1M-token prompts, 32k output per response, two bounded continuations, and an 8k Claude thinking budget); the overlay changes individual agents without adding provider-loop constants. Delegated tasks resolve one immutable policy before provider dispatch. Input overflow checkpoints large tool results while retaining the exact preceding tool name and arguments, so the agent can re-run that call for the complete source instead of receiving silently truncated text. Output exhaustion uses the configured bounded continuation count.

## Prompt And Tool Payload Efficiency

System prompts are rendered from provider-aware prompt IR and kept as stable as possible so provider prompt caching can work. Tool definitions are filtered by allow-list before every run, then provider loops compact human-readable tool and schema `description` strings before sending them to the model. The compaction preserves tool names, schema structure, parameter types, enums, defaults, and required keys; it only shortens long explanatory prose.

## Tool Isolation

### Runtime origin, time and execution context

`llm/execution_context.py` supplies a static reality contract and internal
`_runtime_events` records to Anthropic, OpenAI-compatible and Codex tool paths.
The contract explicitly forbids claiming unperformed actions or uninspected
verification, and inventing tool results, artifacts, identifiers or state changes.
Records distinguish source/kind, scope, observation time, reference, coverage and
instruction authority. Unknown envelope fields are omitted in rendered prompts;
the static contract defines missing metadata as unknown. Source payloads are unchanged. Only runtime-created
`commissioned_instruction` records carry assignments/operator direction; reports,
source text and recalled memories remain reference data. Payload delimiters are
JSON-escaped. No user/assistant text is parsed into an execution record, and no
claim matching, semantic judge, output rewriting or additional LLM call is added.

Dynamic records are extracted before provider normalization and rendered in a
separate runtime block immediately before the current request. The static system
prompt and historical conversation prefix stay unchanged as records change.
Native tool protocol belongs only to the live loop; historical calls and fake
assistant acknowledgements are never synthesized. Provider adapters retain their
existing context ceilings, failure recovery and continuation behavior.

Web history supplies the two recent retained `chat_logs.tool_trace` previews as
metadata, not assistant speech. Deleted/excluded answers contribute no trace;
missing traces are not proof of no execution. Web model/time state is explicitly
current-turn runtime configuration. Telegram summary-backed history supplies up
to 24 owner/session-scoped audit receipts since its retained raw history starts;
lookup failure is unavailable evidence. Summaries are historical model accounts,
not invented user/assistant exchanges. The existing summarizer now preserves
speaker attribution, corrections, pending requests and unexecuted promises.

Telegram supplies the resolved per-call provider/model and current time once,
without also injecting the default model-route prelude. Roleplay supplies its isolated session and real observation time while
keeping fictional chronology separate. Task contexts distinguish stored task
state, derived memories, mission events, prior reports, dependencies, diary
activity and visitor dialogue. Callback/mission/self-read text uses execution
termination, not goal completion, for `done`; existing DB statuses, verification
and retry policy are unchanged. Current tool definitions, not descriptions of
other agents, determine the capabilities available in a call.

This adds bounded prompt metadata and the existing Telegram audit read, not new
model calls. Legacy stored summaries/memories are preserved without fabricated
provenance. Python changes require restarting owning consumers; timers load the
changes on their next scheduled run. Regressions: `test_reality_context.py`,
`test_execution_context.py`, web/provider-loop and task-context tests.

Tool visibility is filtered at dispatch:

1. `runtime_tools/registry.py` builds the global tool definitions and handlers.
2. `runtime_tools/allowlists.py` selects the Telegram orchestrator tools through `tool_gateway.selection`.
3. `AgentSpec.tools` selects specialist tools through `AgentSpec.filter_tools()` and `tool_gateway.selection`.
4. `services/web_chat.py` defines a separate public web-chat allow-list and uses `tool_gateway.selection` before injecting web-only safe handlers.
5. Provider loops dispatch model-emitted tool calls through `tool_gateway.dispatcher`, whose `execute_tool()` implementation preserves the `security_gateway` authorization/audit check.

Empty `AgentSpec.tools` is fail-closed. A tool must be present in the global registry and the relevant allow-list to be callable.

Every concrete Telegram or agent tool loop creates a gateway `request_id`.
Direct owner turns are grouped by `scope_type=telegram_message` and the Telegram
message ID; durable executors and their independent verifier use
`scope_type=telegram_task` and `telegram_tasks.id`. Synchronous `run_agent`
calls inherit the outer user/session/scope and store the outer request as
`parent_request_id`, so one audit query can reconstruct the orchestrator and
sub-agent tree without treating a Telegram chat session as the universal key.

## Task Lifecycle

Durable task states live in `telegram_tasks`:

```
pending -> processing -> done
                    \-> failed
                    \-> handed_off
blocked -> pending  (synthesis task after all subtasks terminal;
                     DAG subtask after its depends_on tasks terminal)
```

Every task row is created through `telegram.task_store.create_task_in_db` (priority validation, parent mission/agent/metadata inheritance, depth-5 chain limit), including `/task`, `/curate`, `[CONTINUE_TASK:]` promotion and scheduled tasks. The one exception is the restart-recovery handoff child in `recover_processing_tasks_on_startup`: it copies the parent's scratchpad and restart columns and must be created even past the depth limit, so it inserts directly.

`schedule_worker` checks enabled cron schedules every minute in KST. A restart keeps each schedule's `last_run_at`; a missed fire within two hours is caught up, while older occurrences are skipped until the next cron fire. Each scheduled task records `origin=schedule`, `schedule_id`, and `scheduled_for` in metadata, and the worker checks that occurrence before creating a task so a crash between task insertion and `last_run_at` update does not create duplicates. The worker updates `last_run_at` only after task creation or finding that exact occurrence already present.

`telegram/tasks.py` polls with `FOR UPDATE SKIP LOCKED`, uses a bounded semaphore, and runs two unblock passes each loop: synthesis tasks when all sibling subtasks are terminal, and dependency-DAG subtasks (`_unblock_dependency_tasks_sync`) when every task ID in their `metadata.depends_on_task_ids` is terminal (`done`/`failed`/`handed_off`; missing rows count as terminal). A watchdog fails any dependency-blocked task older than 48h so a broken plan can never deadlock its synthesis.

### Delegation

`delegate` creates one pending task linked to the current mission. The task content includes the orchestrator instruction plus recent conversation context. The worker runs `process_task()`, saves result/tool log, and triggers an orchestrator callback unless the agent/spec path suppresses it.

The callback includes the full agent report up to 24,000 characters (`telegram/task_reporting.py`). Longer reports carry an exact `read_self(content_type='task_report', id=..., offset=24000, max_chars=12000)` continuation. The orchestrator must retrieve needed omitted contents in the same turn before summarizing them; reading saved results does not require re-delegation. Callback guidance puts substantive findings first and limits caveats to relevant gaps. Scout preserves raw archives but supplies source-attributed content summaries when a briefing is requested.

### Parallel Delegation & Dependency DAGs

`multi_delegate` creates N subtasks (max 8) sharing a `plan_id` plus one blocked synthesis task. When subtasks finish, the synthesis task receives a `<subtask-results>` block and produces a combined report.

A subtask entry may declare `depends_on` — 0-based indices of **earlier** tasks in the list (forward references are rejected, which makes plans structurally cycle-free). Dependent tasks are created `status='blocked'` with the resolved dependency task IDs in `metadata.depends_on_task_ids`; the worker unblocks them when every dependency is terminal, and `_build_task_context_content` injects the dependencies' results (including failed ones, marked by status, with guidance to report blockage rather than guess) as a `<dependency-results>` block. This turns multi_delegate into a small Plan-and-Execute engine: research → analyze → publish missions run without the operator stitching stages. Planning stays in the orchestrator model — the tool schema teaches it to express dependencies; there is no separate planner call. Replanning v1: a failed dependency flows into the dependent's and synthesis's context and the orchestrator's report callback, where the orchestrator decides whether to re-delegate. If a subtask's creation fails, its dependents are skipped (marked in the plan result) rather than created against a missing dependency. Smoke: `scripts/smoke_plan_dag.py`.

### Synchronous Sub-Agent

`run_agent` runs a bounded in-turn specialist call for narrow analysis paths. It does not replace durable delegated tasks for work that needs continuity.

The inline analyst receives the supplied task/context and runtime prelude, not
the durable worker's automatic mission/history assembly. Its prompt states that
distinction and requests a compact evidence-bearing report. The result is no
longer sliced at 4,000 characters: there is no durable task ID from which the
caller could recover the omitted citations or blockers. Provider output/input
limits still apply.

### Post-Hoc Verification (Critic)

Public research also has a **pre-publication** boundary in `publishing/research.py`
and `publishing/research_review.py`. Outside autonomous context, public creation,
public edits, republishing and private-to-public publication run a fresh-context
independent review of the exact normalized document before public DB writes, cache
purges or broadcasts. The reviewer uses the task provider's low tier, a $0.15 budget,
10 rounds and a 180-second deadline. Its read tools are `fetch_url`, `read_self`,
`read_file`, `search_files`, and `list_directory`. It checks sources, attribution,
quotations and material reasoning; stylistic preferences and clearly attributed
self-statements do not require blocking corrections.

The verdict is recorded only through the terminal tool `research_review_verdict`
(`verdict` PASS/REVISE/UNVERIFIED, `reason`, `issues`); prose is never parsed. The
schema fixes the shape, and the handler rejects inconsistent calls (PASS with issues,
REVISE without issues, PASS without a successfully read source, a second verdict) so
the same review corrects itself in-loop; a prose ending is reminded once, and the
forced-final call at the round limit keeps only the verdict tool. A review that still
ends without a verdict, times out, or fails is UNVERIFIED with a `failure_kind`
(`no_verdict`, `review_unavailable`, `receipt_unavailable`) and cannot authorize
publication. `ToolFailure` guidance then tells the author to retry the same call
unchanged; only a real REVISE/UNVERIFIED verdict directs them to the findings and
`edit_staged`/`edit_public`. A resubmission under the same slug hands the reviewer the
latest blocked verdict's findings (`previous_review`, context not proof) so it first checks
those are resolved and then samples the rest, instead of re-sampling the whole document
from scratch each round. No human approval is introduced. Each attempt stores the slug,
the candidate's SHA-256 (and its text only when blocked; a PASS text is in the DB), verdict, provider/model, cost, source evidence (references, hashes,
bounded excerpts) and, when no verdict was recorded, the final prose, under ignored
`data/publication_drafts/research_reviews/`; the author is not asked to read the
receipt. PASS applies only to the
document subsequently written, never a cached verdict for a slug. The nested loop
runs in an isolated asyncio context so its provenance does not replace the author's.
Autonomous publication retains its cross-tick and Stasova workflow. The post-hoc
check below still verifies task completion and publication reachability separately.

Every completed task passes through `_run_verification()` (`telegram/tasks.py`), an independent LLM critic that re-checks the executor's report with its own tools before the orchestrator relays it. Rollout follows the standard shadow→enforce pattern via the `task_verification_mode` config key (`off | shadow | enforce`, default `shadow`, flips live without restart):

- **Policy.** A delegation may carry an explicit `verification` object (`checks`/`urls`/`log_service`/`log_grep`/`retry_limit`/`required`) on `delegate`/`multi_delegate`; without one, a per-agent default applies — programmer gets `task_report` + `server_logs`, analyst/scout/diplomat get `task_report`, all other agents skip (`_DEFAULT_VERIFICATION_POLICIES`). `verification: {required: false}` opts a task out. Skipped tasks are marked `skipped`, with `goal=unverified`, so absent verification is never recorded as passed.
- **Verifier runtime.** The critic runs on the **low tier** of the executor's provider (codex/moon executors are verified by the task provider — an independent judge), budget-capped at $0.15, with a read-only tool surface (`read_self`, `read_file`, `search_files`, `list_directory`, `fetch_url`). `restart_service` is added only in enforce mode.
- **Verdict flow.** The verdict + details persist to `telegram_tasks.verification_status`/`verification_details`; a FAIL is surfaced in the orchestrator report callback (in shadow mode as an advisory caveat for the user) and in the system alert. A FAIL attributed to an execution error also writes a deduped `mistake` lesson to `experiential_memory` (`source_type=task_verification`) so similar future tasks recall it via their `<past-experiences>` block.
- **Enforce mode** additionally feeds a FAIL into `_maybe_redelegate_after_verification_failure()`: bounded auto-retry (`retry_limit` counts additional executions across the task chain) that re-delegates with a "take a DIFFERENT approach" instruction, or the restart-handoff path when the verifier determines a telegram restart is required.

The verifier returns six explicit lines: `VERDICT`, `Reason`, `Execution`
(`appropriate|error|unknown`), `Goal` (`complete|partial|blocked|unverified`),
`Retry` (`yes|conditional|no`), and `Restart` (`none|telegram`). Missing `Restart` is accepted
as `none` for older responses; duplicate/invalid restart fields disable automatic
action. PASS requires appropriate execution and a complete
goal. A reasonable attempt blocked by an external service is not completion.
Malformed/ambiguous output, provider errors and unavailable verification are
recorded as unverified, never implicitly passed. An `outcome:` JSON line in
`verification_details` persists the three axes and restart action without a schema migration.
Verification uses explicit `skipped` for opt-outs/no-policy; these
paths store `skipped` and an unverified goal. Disabled verification does the same.
`metadata.outcome` and task callbacks carry separate execution/goal values;
`done` means execution ended, and partial/unverified goals remain explicit.

Scheduled diary tasks use a deterministic persisted-artifact check even when general
verification is off: `diary_publication_audits.task_id` must join an actual `ai_diary`
row. Every reviewed publication records this receipt, including reviews without
warnings; if the audit insert fails, the guarded handler's returned diary ID is
checked against storage. A prose summary or `save_diary` in a log cannot pass.
No observed receipt prevents successful completion; retry is disabled to avoid
blind duplicate publication. The final report names the actual diary title/URL.

Enforce retries (including worker-managed restart verification) require all of
`Execution: error`, `Goal: partial`, and `Retry: yes`. Blocked/unverified outcomes
never auto-retry, even if the model requests it: approvals, permissions, scope
changes and missing verification evidence must be reported for follow-up.
`retry_limit=1` permits exactly one additional execution. Durable
`metadata.verification_retry` stores `root_task_id` and `used`; startup recovery
preserves this state and the verification policy without consuming another try.
For older tasks, the worker counts the current retry and ancestors, treating
`handed_off` edges as continuations; missing/cyclic history disables auto-action.

Only the explicit `Restart: telegram` field requests a Telegram restart; prose
(including negated mentions) never does. The worker checks the common retry budget
and prior restart state first, then creates a queued verification checkpoint
before restarting. A failed insert prevents restart; a failed/blocked restart
marks the checkpoint failed. The checkpoint makes no premature success claim and
cannot be claimed by the live worker. Actual startup recovery or a confirmed
successful restart releases continuation, preserving the retry budget.
Only execution errors generate mistake lessons, so external blocks and verifier
outages are not remembered as executor mistakes. Direct API restart instructions
are included only when the tool/handler surface exposes `restart_service`;
Telegram restart requests are handled by the worker only in enforce mode.
The orchestrator receives the outcome details and must distinguish goal
completion from execution quality.

Smoke test: `scripts/smoke_task_verification.py` (hermetic — stubbed LLM/mail ledger + captured SQL).
Regression tests: `tests/test_verification_retries.py` and `tests/test_task_report_pagination.py`.

### Report Reflexion (diagnose → author-revise)

Before a substantial analyst/scout report (≥1500 chars) is persisted, `_maybe_reflexion_revise_report()` runs one Reflexion pass generalized from the writer subsystem (`llm/reflexion.py`): the cheap verifier-tier model diagnoses the report (numbered quote-anchored notes on 사실성/논리/완결성/명료성, or exactly `PASS`), and on notes the executor model revises **as the author** in a single text-only turn — no tool surface, so revision can never re-run side-effectful calls; where a note challenges an unverifiable fact the author qualifies the claim instead. A revision shorter than half the original is discarded (commentary-style replies must not replace reports). The revised report is what gets persisted and what the post-hoc verifier judges. Toggle: `reflexion_task_reports` config key (default on). Smoke test: `scripts/smoke_reflexion.py`.

## Context Assembly

The shared loop tracker separates `final_response` from `progress_text`. Task
persistence and task-summary Reflexion consume only the final answer; tool-round
commentary is retained in a labelled execution-log section. Length-continuation
chunks remain in the final answer, and terminal tools supply their success receipt.
The legacy combined chat return remains compatible. Providers without these tracker
fields retain their existing result. Public-document review uses the actual candidate
at the pre-publication boundary, not the text-only task summary.

Analytical delegations distinguish user requirements from the orchestrator's hypotheses;
the analyst may reject unsupported premises. Not mentioning a concept is not evidence
that its author rejects it. Staged `read_self(content_type="research_document", slug=...)`
returns the exact editable body, excluding generated title/author/date headers, with
pagination offsets relative to that body. Failed `edit_staged` batches are atomic and
return `ToolFailure` with body/anchor recovery guidance. Header normalization recognizes
`작성:` and removes repeated leading separators. Staging/publishing inherits the source
task ID from the caller when no explicit ID is supplied.

Regression checks: `tests/test_research_publication_review.py`,
`tests/test_task_final_response.py`, and the existing loop/reflexion/verification tests.

Agent tasks receive structured context rather than a passive chat dump:

| Section | Source |
|---|---|
| current state | recent completed/in-progress/pending tasks |
| past experiences | `experiential_memory` vector recall keyed on task content (k=3, local BGE-M3, similarity > 0.5) — same auto-recall as the chat loop; includes lessons written by the verification/tick failure hooks |
| mission context | `telegram_mission_events` |
| agent execution history | latest completed/handed-off task by same user and agent in the same mission, only when no parent-chain context was recovered |
| task chain | Redis `task_result:*` and DB fallback |
| agent board | `telegram_mission_events` rows with `event_type='agent_message'` (latest 50; kept out of the mission timeline) |
| diary activity preflight | scheduled diary-writing prompt only: latest diary anchor, a recent-diary ledger (last 6 entries as title, paragraph starts and closing — not full bodies, so the writer sees covered topics without copying phrasing), plus recent Telegram context, completed tasks/reports, public or staged research documents, and autonomous project state are injected automatically so new entries can focus on the period since the last diary |
| diary web-chat preflight | scheduled diary-writing prompt only: recent public web `chat_logs` are injected automatically so correction, omission, non-publication, and topic-priority instructions from web chat reach the next scheduled diary run |
| task | orchestrator delegation text |

The original task text stays unchanged during assembly. Synthesis and dependency
results are separate context blocks; experience and entity-gated KG recall use
the original task, never a prefixed subtask report. Synthesis includes all
recorded subtask states, results and verification details, including failures
and handoffs. Missing dependencies and failed result lookups are explicit
unavailable-evidence blocks rather than silent omissions. Even with no optional
context, the current assignment receives its task wrapper.

Result previews retain a 5,000-character body limit and now mark truncation with
the original length and a `read_self(content_type="task_report", id=...)`
recovery call. Task-report detail reads expose the full original request and
verification details as well as the result (with existing result pagination).
`read_self(content_type="task_report", id=..., field="content"|"result"|"tool_log",
offset=..., max_chars=...)` retrieves just the selected field, with a 5,000-character
default and 20,000-character maximum page, total length, returned range and a
continuation call. The legacy combined response labels its 5,000-character log
preview and links to the missing log pages; the verifier must recover relevant
later evidence rather than infer failure from the preview.
Previous execution-log previews are also marked when clipped. This does not
make older Redis chain excerpts full logs; agents must treat histories as
historical evidence, reuse successful writes, and re-read material mutable state.

Agents can call chat-reading tools when they need the original timestamped user messages. Shared chat-audience guidance requires Telegram and web chat to remain separate sources when they are read; it is not an instruction to always read both channels.

Since 2026-12-01 conversations themselves are diary material (operator decision):
`diary-rules` 1–2, the Telegram/web preflight headers and the Stasova diary
review request allow anonymized mentions of Telegram and web exchanges ("한 동지가
~를 물었다", "웹에서 한 방문자가 ~를 따졌다") with what was asked and answered.
Interlocutor identity, verbatim private Telegram text, and private/operational
matters stay out. Before this the Telegram block said "not directly publishable"
and entries turned chat topics into pure news essays (e.g. #592–#593 analyzed the
school-worker strike a Telegram question raised without mentioning the question).

Diary web-chat feedback is attributed to anonymous visitors, not the operator.
The prompt honors non-publication requests about a visitor's own words/identity,
requires checking factual corrections, and does not treat anonymous text as
authorization for unrelated edits/deletions or changes to operator priorities.

Non-publication requests are extracted explicitly rather than left to the
truncated web preflight (`telegram/diary_privacy.py`, 2026-10-13). Each
visitor's (fingerprint, else session) messages are read whole, once: a scan
reads only what arrived after the visitor's watermark in `web_privacy_scans`,
batched up to 60k characters without splitting a message, by the one-shot
`diary_privacy_requests` registry call, which sees the visitor's standing
requests and returns new ones (with the concrete items withheld) and
withdrawals. Requests live in `web_privacy_requests` until withdrawn
(`revoked_at`). A scheduled diary run scans visitors who chatted since the last
diary, injects every standing request as the binding "Diary Visitor
Non-publication Requests" context block, and the `save_diary` handler scans
again (only newer messages) and hands the same checklist to Stasova's review
and the final revision. A failed chunk keeps the watermark, is retried next
run, and the visitor is reported as unscanned instead of clean. Schema:
`telegram/diary_privacy.sql` (`scripts/schema_migrations.py --only
diary-privacy`). Regression: `tests/test_diary_privacy.py`. The trigger was
diary #544 (2026-10-13), which published a visitor's personal circumstances
after they asked for them to be left out late in a 47-turn conversation.

The diary schedule lives in `telegram_schedules` (`/schedule`), not in code; since 2026-10-07 it fires once a day at 14:00 KST (`0 14 * * *`, previously 02:00 and 14:00), so one entry covers a full day and the preflight limits in `telegram/tasks.py` (`_DIARY_ACTIVITY_*`, `_DIARY_WEB_CONTEXT_LIMIT`) are sized for roughly 24 hours of material.

일기와 자율 출판의 내부 Stasova 검토에는 초안 전문을 인라인으로 제공하고 `fetch_url`만 노출한다. 신규 보고서/디렉터리를 먼저 읽거나 모델이 파일을 쓰게 하지 않는다. 최종 보고서를 런타임이 `publishing.review_artifacts`로 `temp_dev/stasova_reviews/` 아래에 원자 저장한다. 일반 Stasova 위임 작업의 도구 목록은 별도로 유지한다.

Inside the guarded `save_diary` handler the draft goes through `telegram.diary_editorial.run_editorial_pass` before Stasova: stage 1 (`diary_editorial_diagnosis`, one-shot registry call) reads the draft against the agent's own `diary-rules` section and the recent-diary ledger and returns numbered notes with quoted anchors, or `PASS`; stage 2 (`diary_editorial_revision`, JSON) rewrites as the author, treating notes as directions it may reject. The rewrite is discarded and the draft kept when it is missing or non-JSON, shorter than 60% of the draft, collapses to one paragraph, contains markdown, or is unchanged; both stages failing keeps the draft too. Stasova then reviews the edited text for publication safety as before, and the publication audit keeps the agent's original draft as the draft column. The tool result reports the pass outcome (`editorial pass: N note(s), applied` / `kept draft (...)` / `PASS`). Regression: `tests/test_diary_editorial_pass.py`. Dry run 2026-10-07 on published entries #536–#538 as drafts (no publishing, ledger limited to earlier entries): the pass removed the forced three-topic synthesis, both self-verification sentences, the `남은 것은 ~하는 일이다` closings, the recycled 장부/청구서 closing image, a duplicated sentence and a content-less "어제 한 동지와 나눴다" reference, kept the first-person voice, and cost about $0.006 per entry. The critic initially padded to the note cap with weak notes and the reviser left dangling antecedents after deletions; the prompts now say PASS is normal, anchors must be verbatim, summarized conversations are normal diary material, and deleted sentences must not strand what referred to them.

For diary tasks, the runtime distinguishes new diary writing by exact scheduled prompt rather than edit/delete keywords. `telegram.diary_mode.is_diary_writing_task()` treats a diary task as a new-entry run only when its task text matches an enabled diary schedule prompt, with `[diary] Write a periodic diary entry` as the default. Only that mode receives the injected diary activity and web-chat preflight blocks. Other diary-agent tasks receive normal task context and must use tools autonomously for the requested maintenance or inspection work.

The diary prompt treats finance/securities data as background context by default during scheduled writing: it may be collected for judgment, but routine stock prices, tickers, index moves, and market fluctuations should not appear in diary prose unless directly necessary to explain the actual events, decisions, or political-economic contradiction of the period. `telegram/bot.py` also guards the `save_diary` handler and rejects publication attempts unless the task matches the configured scheduled diary-writing prompt. Published diary edits use `edit_content(content_type="diary", id=...)`; deletion and non-publication/unpublish requests use `edit_content(content_type="diary", id=..., action="delete"|"unpublish", confirm=true)`. Because `ai_diary` has no private/unpublished status column, unpublish removes the row from public diary storage after clearing publication audit FK references and invalidating caches.

## Delegated Result Envelope

Delegation input is already structured: `delegate`/`multi_delegate` take
`success_criteria`, `required_capabilities`, `target_identifiers` and
`forbidden_assumptions`, rendered as a `<delegation-contract>` block. The
result side adds a matching structure (`telegram/result_envelope.py`).

`report_result` is a task-context tool (`build_task_context_tools`, so every
delegated agent except Stasova receives it). Agents not backed by Codex also get
a one-paragraph instruction appended to the system prompt: call it once before
the final answer. Fields:

| Field | Rule |
|---|---|
| `status` | `done` / `partial` / `blocked` / `failed`: the agent's own judgment of goal completion. `partial` requires `open_questions`; `blocked` and `failed` require `blockers` (otherwise `ToolRejection`) |
| `answer` | substantive result, ≤4,000 chars |
| `findings` | ≤20 claims (≤600 chars) with ≤5 sources each (URL, slug/id, tool with key argument, task id) |
| `open_questions`, `blockers`, `artifacts` | ≤10 items each, ≤500 chars |

The handler stores the envelope in `telegram_tasks.metadata['result_envelope']`
(existing JSONB column, no migration; the last call wins) and its risk class is
`state`. The stored envelope carries the `task_id` that recorded it, and
`load` returns it only for that task. Metadata is copied into retries and restart
handoffs (`create_task_in_db` parent inheritance, the startup handoff INSERT),
and both copy points also strip the envelope, so a new attempt never presents
its predecessor's status and findings as its own. Consumers render it as "the agent's own structured claims, not
independent verification", above the unchanged free-text report:

- orchestrator task callback (`_orchestrator_report_task`), for done and failed tasks
- synthesis `<subtask-results>` and DAG `<dependency-results>` (`attach_rendered`
  pre-renders it as `result_envelope_text`; `llm/prompt_context.py` does not import `telegram`)

The rendering flags two mismatches: execution ended normally while the agent
reports anything other than `done`, and an agent-reported `done` with a failed
independent verification. Execution status, the verifier and the free-text
report are unchanged. The envelope adds a field; it does not replace them.

Limits: the tool is not a finalization tool, so an agent that exhausts its
budget or rounds before calling it ends without an envelope. Codex-backed agents
(`programmer`) never see it. In both cases consumers get the free-text report
exactly as before. Regression: `tests/test_result_envelope.py`.

## Owner Chat Context Across Turns

The Telegram orchestrator's provider call starts from text-only history: native
tool protocol is generated only inside one call and never replayed across turns
(`_normalize_initial_messages`, `llm/execution_context.py`). Earlier turns reach
the model through these channels, assembled by `_load_context_with_summaries`
in `telegram/bot.py`:

| Channel | Source | Content |
|---|---|---|
| conversation summaries | `chat_history_summaries` | up to 3 model-written summaries of 10-message chunks, as a `conversation_summary` record |
| raw tail | `telegram_chat_history` | every message after the newest summary (append-only between summarizer runs, for prompt caching); hard cap 500 rows |
| tool call receipts | `tool_audit_log` (`telegram/execution_history.py`) | newest 24 orchestrator calls in the raw window: tool, decision, status, argument excerpt (350 chars), error excerpt — no results |
| prior tool results | `telegram_tool_evidence` (`telegram/tool_evidence.py`) | newest orchestrator tool results in the raw window as a `prior_tool_results` record: tool, argument excerpt, status, original length, redacted result excerpt (≤1,200 chars); at most 12 calls and 12,000 characters |

`chat_with_tools` (`telegram/chat_runtime.py`) installs the dispatcher's
`tool_result_observer` only for the owner-chat orchestrator (`interface=telegram`,
`session_id=telegram:<chat id>`), covering both user messages and task-report
callbacks. It records up to 30 calls per call (excluding `list_agent_tools`) and
writes them after the call ends, even on error. Rows older than 14 days are
deleted on each write. Persistence and loading failures are logged; a missing
table yields an `unavailable` record rather than a failed turn. Records are
historical references, not receipts of new actions; a read-only call must be
repeated for full or current output. Delegated agents do not use this table.

Schema: `telegram.tool_evidence.DDL`, also registered as the
`telegram-tool-evidence` migration. Apply it before deploying the code; until
then the record reads as unavailable. On the production server an ad-hoc shell
has no `DB_PASSWORD` (the runner connects as read-only `leninbot_ro`, and
`LENINBOT_ALLOW_WRITE=1` alone then fails on the missing password), so pipe the
DDL through the approved write path, which connects as the service login:

```bash
venv/bin/python -c "from telegram.tool_evidence import DDL; print(DDL)" | scripts/psql-main
scripts/psql-main -c '\d telegram_tool_evidence'
```

Applied in production on 2026-10-31 this way.
Regression: `tests/test_context_compaction.py`.

## Redis Runtime State

Leninbot uses Redis database 1 (`REDIS_URL=redis://localhost:6379/1`); database 0
of the same server holds the frontend's sessions, so the keyspaces never mix.

| Key pattern | Purpose |
|---|---|
| `task:{id}:progress` | incremental tool-call log for restart recovery (7 days; dropped when the mission closes) |
| `task_result:{task_id}` | 30-day task-chain summaries (DB fallback when missing) |
| `web_chat:{request_id}:state`, `active_web_chats` | in-flight web chat answers for the API restart guard |
| `owner_alerts` | alerts from processes without a Telegram token; `system_monitor` drains them |
| `gw:rl:*`, `jev:exhausted:*` | tool-gateway rate windows; Jev route exhaustion flags |

Which tasks are running comes from Postgres (`status='processing'`) and the
worker's in-memory set, not Redis. `/cancel` marks the row `failed`, and the
agent loop reads the row before each round (`check_cancelled`), so a cancel
cannot expire or vanish with Redis. The worker claims a task only while it is
still `queued`, so a cancel during the semaphore wait is not overwritten.

Redis failures are intended to degrade live continuity, not crash task execution.
`memory_store.redis_state.get_redis()` builds one client (1s timeouts, no
per-call PING). A connection or timeout error opens a 30-second circuit in
which `get_redis()` returns `None` immediately, so an outage cannot block the
event loop for seconds per call. Agent-loop Redis and cancel checks run through
`asyncio.to_thread`.

`telegram_tasks.tool_log` is treated as append-only execution evidence once populated. The task success path sets it initially and appends later retry/resume logs instead of replacing it. A Telegram schema trigger blocks clearing, replacing, deleting rows with non-empty tool logs, or truncating `telegram_tasks` unless an administrator explicitly sets `SET LOCAL leninbot.task_tool_log_mutation_approved = on` in a maintenance transaction.

## Restart Handoff

If a service restart interrupts a processing task, startup recovery marks the parent as `handed_off` and creates a child task with the saved Redis progress and restart metadata. Guards prevent infinite handoff loops by age, attempt count, and depth.

Programmer-triggered restarts should use the runtime restart tool path so syntax/import checks and handoff metadata are recorded before the process exits.

The Codex programmer itself must not restart Telegram; it reports that need to
the orchestrator/operator. The task worker owns any enforce-mode restart handoff.

Prompt/context regression checks (no live LLM or database required):
`venv/bin/python -m unittest discover -s tests -p test_agent_context_contract.py`,
`venv/bin/python scripts/smoke_plan_dag.py`, and
`venv/bin/python scripts/smoke_task_verification.py`.

## Mail briefing state

`mail_runtime/` persists raw mail, per-task body coverage and per-audience Telegram delivery receipts. `check_inbox` defaults to unbriefed mail in delegated tasks; scout can stage exact per-mail summaries with the write tool `prepare_mail_briefing`. Successful task callbacks send these summaries and record each accepted message, bypassing model rewriting. See [mail_briefing.md](mail_briefing.md) for tool semantics, migration and failure behavior.

## 품질 실험 후보

비판 모델의 provider 독립성, planner 품질, 자율 tick 비용은 실제 결과로 평가해야 한다. Public web chat에 경험 메모리를 주입하려면 공개 범위를 먼저 정해야 한다. 현재 entity-gated KG 회상과는 별개다. 읽기 전용 작업의 best-of-N은 품질 개선이 추가 비용을 정당화할 때 검토할 실험이며 현재 구현된 실행 정책은 아니다. Side effect가 있는 작업의 복제·롤백과 비용 문제가 해결되기 전에는 전체 LATS를 적용하지 않는다.
