# API Reference

최종 확인 기준: 2026-08-05 코드 트리.

`services/api.py` exposes the main internal FastAPI service for public web chat and shared admin JSON routes. Production listens on `172.17.0.1:8000` behind the frontend/Nginx boundary. Writer, email, and A2A now have dedicated FastAPI entrypoints and systemd services: `services/novel_writer_api.py` on `:8001`, `services/email_api.py` on `:8002`, and `services/a2a_api.py` on `:8003`. Extracted route modules are service boundaries only when included by one of those dedicated entrypoints; otherwise they are code-ownership modules inside `leninbot-api.service`.

## Authentication

Admin endpoints require:

```
X-Admin-Key: <ADMIN_API_KEY>
```

Missing or invalid key returns `403`. If the server has no `ADMIN_API_KEY`, admin endpoints return `503`.

Some public web-chat requests may include frontend proxy headers such as `X-User-Fingerprints`; these are accepted only when the proxy secret path marks the request trusted in `services/api.py`.

Inbound A2A is served by `leninbot-a2a-api.service` and controlled by non-secret env `A2A_ENABLED`. When false, `/.well-known/agent-card.json` returns `503` and `/a2a` returns a JSON-RPC error with HTTP `503` before any LLM call. The enabled endpoint remains unauthenticated and therefore read-only: its profiles expose only read/fetch capabilities, and `security_gateway` independently rejects write/publish/send/pay/execute/admin classes for the A2A interface. Because each `SendMessage` runs a paid tool loop, `/a2a` also allows `A2A_RATE_LIMIT` (5) requests per client IP (nginx `X-Real-IP`) per `A2A_RATE_WINDOW_SECONDS` (3600) and `A2A_MAX_CONCURRENT` (2) runs at once, answering HTTP `429`/`503` JSON-RPC errors beyond that; a non-object JSON body is a `-32600` error.

## Service vs Module Boundaries

| Scope | Service/process | Port | Code owner | Boundary type |
|---|---|---|---|---|
| Main API | `leninbot-api.service` (`uvicorn services.api:app`) | `8000` | `services/api.py`, `api_routes/admin_users.py`, `api_routes/chat_history.py`, `api_routes/private_reports.py`, `api_routes/task_reports.py`, `api_routes/x402_demo.py` | main web chat and shared JSON API |
| Writer API | `novel-writer-api.service` (`uvicorn services.novel_writer_api:app`) | `8001` | `services/novel_writer_api.py`, `api_routes/writer.py`, `writer/` | separate service/process |
| Email API | `leninbot-email-api.service` (`uvicorn services.email_api:app`) | `8002` | `services/email_api.py`, `api_routes/email.py`, `services/email_bridge.py` | separate admin email bridge API |
| Email poller | `leninbot-email-poller.timer` -> `leninbot-email-poller.service` | n/a | `scripts/email_poll_once.py`, `services/email_bridge.py` | periodic IMAP polling worker |
| A2A API | `leninbot-a2a-api.service` (`uvicorn services.a2a_api:app`) | `8003` | `services/a2a_api.py`, `services/a2a_handler.py` | separate public A2A service/process |
| Frontend admin shell | frontend Express container | `3000` internally | `/home/grass/frontend/routes/admin.js`, `views/admin/private-reports.ejs` | UI shell; uses `/api/proxy/private-reports` for JSON |


## Local Paid Web Gateway

`leninbot-web-gateway.service` serves only loopback on `127.0.0.1:8111`, separately from the main API. `GET /health`, `POST /search`, `POST /extract`, and `GET /usage` are internal endpoints, never frontend/Nginx routes. Request schemas, the local trust boundary, key custody and the $10/UTC-day budget are documented in [web_research.md](web_research.md).

## Public Endpoints

| Method | Path | Description |
|---|---|---|
| `GET`, `HEAD` | `/` | health check |
| `GET`, `HEAD` | `/health` | health check |
| `GET`, `HEAD` | `/api/health` | health check alias |
| `POST` | `/chat` | public web chat SSE stream |
| `POST` | `/chat/feedback` | store rating/tone feedback for a web chat answer |
| `POST` | `/chat/messages/{message_id}/deactivate` | soft-delete one user or assistant side of a stored web-chat exchange |
| `GET` | `/personas` | selectable public web-chat persona catalog |
| `GET` | `/history` | chat history for the fingerprint/proxy identity; trusted frontend proxy required (403 otherwise) |
| `GET` | `/sessions` | session list for the fingerprint/proxy identity; trusted frontend proxy required (403 otherwise) |
| `GET` | `/x402-demo/quote` | x402 demo quote route from `api_routes/x402_demo.py` |

Route ownership inside `leninbot-api.service` is split by module, but still runs in one process on port `8000`: `api_routes/admin_users.py` owns `/admin/users*`; `api_routes/chat_history.py` owns `/logs`, `/history`, `/sessions`, and `/session/{session_id}`; `api_routes/task_reports.py` owns `/reports*`; `api_routes/private_reports.py` owns `/private-reports*`; and `api_routes/x402_demo.py` owns `/x402-demo/quote`. `services/api.py` itself owns `/chat`, `/chat/feedback`, and `/personas`. The `/admin/private-reports` browser shell is served by the frontend; FastAPI only serves the private report JSON endpoints. `/email/*` is served by `leninbot-email-api.service`; `/.well-known/agent-card.json` and `/a2a` are served by `leninbot-a2a-api.service`.

## Dedicated A2A Endpoints

These routes are served by `leninbot-a2a-api.service` on `172.17.0.1:8003`. The public frontend proxies `/.well-known/agent-card.json` and `/a2a` to this service, preserving the external URL.

| Method | Path | Description |
|---|---|---|
| `GET` | `/.well-known/agent-card.json` | public A2A discovery card |
| `POST` | `/a2a` | A2A JSON-RPC endpoint |

A2A `geopolitical-analysis` can search and read the knowledge graph but does not
mutate it. Structured KG updates are reserved for trusted internal execution paths.

### `POST /chat`

Internal ownership: `services/web_chat.py` owns persona tools, provider calls and
the background/SSE lifecycle. `services/web_chat_store.py` owns chat-history and
feedback SQL, chat logging, regeneration updates, ID reservation and schema setup.
`services/web_chat_text.py` owns pure history rendering/trimming, feedback and
regeneration prompts, tool traces/usage summaries and answer finalization. API
feedback handlers and schema migrations import directly from these owners.

Within the handler, `_prepare_web_chat` resolves prompt inputs,
`_invoke_web_model` adapts provider calls and normalizes completion metadata, and
`_persist_web_answer` requires a saved message ID before a run can emit `answer`.
A new answer and consumption of its pending written feedback commit in one SQL
statement; failure leaves both uncommitted and emits the existing `error` event
instead of a successful completion with a null ID. Regeneration update failures
also emit `error`. This applies to detached runs as well; it does not add a durable
retry queue for database outages.

Session history uses one scoped query for the initial anchor and recent window,
deduplicates their overlap and orders by `(created_at, id)` for stable timestamp
ties. Accounts supersede fingerprints, and an empty/unowned session never falls
back to another session's history.

Request:

```json
{
  "message": "질문 텍스트",
  "session_id": "browser-session-id",
  "fingerprint": "browser-fingerprint",
  "persona": "cyber-lenin",
  "regenerate_from_id": 123,
  "tone_feedback": "more_in_character",
  "feedback_note": "더 차갑고 단정적으로"
}
```

Web chat is rate-limited per fingerprint (`WEBCHAT_RATE_LIMIT`, 20 per `WEBCHAT_RATE_WINDOW_SECONDS`) and always also per client IP at three times that limit, so rotating fingerprints does not bypass it. The client IP comes from the trusted proxy's `X-Real-IP` (nginx overwrites it), falling back to the rightmost `X-Forwarded-For` hop; the leftmost hop is client-controlled. Limits are enforced in `ChatRequest`: message 1-8000 chars, session ID 1-128 chars, fingerprint max 256 chars, persona max 64 chars. Unknown persona IDs fall back server-side to `cyber-lenin`. `regenerate_from_id`, `tone_feedback`, and `feedback_note` are optional; when `regenerate_from_id` is present, the server verifies that the target `chat_logs.id` belongs to the same fingerprint/session/persona, excludes that prior answer from the regenerated prompt history, regenerates that user turn, updates the same `chat_logs` row with the new answer, and returns the same `message_id`.

`POST /chat/messages/{message_id}/deactivate` accepts `part` (`user` or `assistant`), `fingerprint`, `session_id`, and `persona` through the trusted frontend proxy. It sets the corresponding `chat_logs.user_query_active` or `chat_logs.bot_answer_active` flag to false without deleting stored text. Inactive sides are omitted from browser history responses and represented as `[지워진 턴]` in LLM and agent chat-history context.

Selectable personas are defined in `services/web_personas.py`. Current public personas include `cyber-lenin`, `gramsci`, and `yezhov`; admin-only personas are omitted from `/personas` unless the request has a valid `X-Admin-Key`. Persona-specific chat history and feedback are scoped by the `persona` value. Gramsci's primary writings are expected to be retrieved through `vector_search(layer="core_theory", author="Gramsci")`; for Gramsci theory/concept triggers the server also performs a preflight vector lookup and injects a bounded grounding block into the current turn. His persona-only dossier under `identity/web_personas/gramsci/knowledge` is supplemental reading protocol and answer-structure material. Web chat exposes that dossier only through the active persona-bound `read_persona_context` tool, so other personas cannot read that namespace.

Response is `text/event-stream`. Event payloads are JSON:

```text
data: {"type":"run_started","request_id":"..."}
data: {"type":"log","node":"...","content":"..."}
data: {"type":"answer","request_id":"...","message_id":123,"regenerated_from_id":null,"content":"..."}
data: {"type":"error","request_id":"...","content":"..."}
```

Web chat 생성 작업은 서버 측 background task가 소유하고, 최초 `POST /chat`
SSE 연결은 관찰자 역할만 한다. 스트림은 `request_id`가 있는 `run_started`
이벤트로 시작하며 최종 `answer`/`error` 이벤트에도 같은 식별자를 넣어 로그를
연결한다. 작업 시작 뒤 브라우저·frontend proxy·edge 연결이 끊겨도 API는 LLM
호출을 취소하지 않고 완료 결과를 `chat_logs`에 저장한다. Public frontend는
session/persona 범위의 `/history`를 polling하여 새 답변을 복구한다. Detached run이
진행 중일 때 같은 `session_id`의 새 `/chat` 요청은 거절하며, 해당 run도 global
active-request limit에 포함한다. 이 registry는 in-process이므로 API 서비스가
재시작되면 진행 중 run은 여전히 취소된다. Web chat의 `vector_search`와 Gramsci
preflight 검색은 각각 `WEBCHAT_VECTOR_SEARCH_TIMEOUT_SECONDS`(기본 45초)의
상한을 적용하고, timeout 시 다른 근거로 답하거나 검색 한계를 밝히도록 모델에
결과를 돌려준다.

Web 답변은 생성 즉시 저장·전달한다. 별도 LLM 품질 검토는 없다. SSE는 도구·상태
진행과 함께 `text_delta`를 `chunk`로 실시간 전송하고, 최종 `answer` 이벤트의
본문이 스트리밍된 내용을 대체한다. 도구 호출·provider 재시도·failover로 새 생성이
시작되면 `chunk_reset`을 보내 클라이언트가 이전 조각을 지우게 하므로 끊긴 초안과
재생성 답변이 겹치지 않는다. 길이 이어받기는 같은 답변이라 초기화하지 않는다.
`thinking` 이벤트는 보내지 않는다. provider 길이 제한은 도구 루프가 끊긴 지점부터
최대 두 번 이어받고, 그래도 잘린 답변은 `answer.truncated=true`로 전달한다(경고 문구는
프론트엔드가 이 값으로 한 번만 표시한다). 최종 텍스트가 비면 루프의 대체 문구가 답변이 된다.
사전 KG/Gramsci 검색도 모델 호출과 같은 request/chat ID의 webchat caller로 실행한다.

Public `fetch_url` calls validate HTTP(S) scheme, a narrow safe-port set, every
resolved destination address, redirects, Playwright subrequests, and diagnostic
probes. Loopback, private, link-local, reserved, and mixed public/private DNS
destinations are rejected before a local connection is opened.

Concurrency and rate controls:

- one active request per `session_id`
- per-client sliding window from `WEBCHAT_RATE_LIMIT` and `WEBCHAT_RATE_WINDOW_SECONDS`
- global active request cap from `WEBCHAT_GLOBAL_ACTIVE_LIMIT`
- per-vector-search timeout from `WEBCHAT_VECTOR_SEARCH_TIMEOUT_SECONDS` (default 45)

### `GET /personas`

Returns the persona picker catalog for web chat:

```json
{
  "personas": [
    {"id": "cyber-lenin", "display_name": "사이버-레닌", "description": "...", "default": true, "admin_only": false},
    {"id": "gramsci", "display_name": "안토니오 그람시", "description": "...", "default": false, "admin_only": false}
  ],
  "default": "cyber-lenin"
}
```

Admin-only personas are included only for valid admin requests.

### `POST /chat/feedback`

Stores explicit feedback for a completed web-chat answer. The frontend should use `message_id` from the final `/chat` SSE `answer` event. Feedback is scoped by fingerprint/session/persona. Manual `note` text is folded into the next normal `/chat` turn once, then marked consumed so free-form corrections do not keep reappearing. Dropdown `tone_feedback` is not injected as per-turn chat context; recent dropdown selections are aggregated into a standing response policy for that persona/session. Feedback passed inline with `regenerate_from_id` is applied only to that regeneration request, while any saved dropdown value still contributes to the ongoing policy aggregate.

Request:

```json
{
  "message_id": 123,
  "session_id": "browser-session-id",
  "fingerprint": "browser-fingerprint",
  "persona": "yezhov",
  "rating": 4,
  "tone_feedback": "more_in_character",
  "note": "더 위압적으로"
}
```

`tone_feedback` is optional and must be one of: `shorter`, `longer`, `warmer`, `colder`, `more_direct`, `more_in_character`, `less_formal`, `more_cited`. At least one of `rating`, `tone_feedback`, or `note` is required.

### `GET /history`

Query:

| Param | Required | Notes |
|---|---|---|
| `fingerprint` | conditional | anonymous browser identity |
| `session_id` | no | restrict to one session |
| `limit` | no | 1-200, default 50 |

Returns `{"history": [...]}` with sanitized `user_query`, `bot_answer`, and `created_at`.

`/history` and `/sessions` require the `X-Webchat-Proxy-Secret` header the frontend proxy injects (2026-11-12): the frontend normally answers both from its own `chat_logs` copy and falls through here only on a DB failure, so a direct caller holding just a fingerprint gets 403.

### `GET /sessions`

Query:

| Param | Required | Notes |
|---|---|---|
| `fingerprint` | conditional | anonymous browser identity |
| `limit` | no | 1-200, default 50 |

Returns session IDs, first/last timestamps, message count, and a first-message preview.

## Personal Writer Endpoints

`/writer` is owned by `api_routes/writer.py` and served by the dedicated writer process (`novel-writer-api.service`, port 8001). `services/api.py` does not include writer routes. Through the public frontend, use `/writer`; the frontend requires the existing admin login and proxies `/api/proxy/writer` to the dedicated writer service with backend credentials injected server-side. Direct backend calls to the data and generation routes require `X-Writer-Key` or `X-Admin-Key`. This workspace is separate from `/chat`, `services/web_chat.py`, selectable personas, and `webchat_model`. It uses the `writer/` package, stores writer state in writer-specific PostgreSQL tables, and defaults to Anthropic Messages API with `model="claude-fable-5-2"` while also exposing configured DeepSeek writer model choices.

Apply the explicit migration before first use or after schema changes:

```bash
venv/bin/python scripts/schema_migrations.py --only writer-tables
```

| Method | Path | Description |
|---|---|---|
| `GET` | `/writer/projects` | list writer projects plus Fable pricing metadata and manuscript character counts; `?status=deleted` lists the trash |
| `POST` | `/writer/projects` | create a writer project and its empty manuscript |
| `GET` | `/writer/projects/{project_id}` | project metadata and ordered message log |
| `PATCH` | `/writer/projects/{project_id}` | update title, premise, and style notes |
| `DELETE` | `/writer/projects/{project_id}` | soft delete: moves the project to trash (`status='deleted'`, data intact); `?permanent=true` hard-deletes the project, manuscript, chunks, revisions, messages, and documents |
| `POST` | `/writer/projects/{project_id}/restore` | restore a trashed project to active |
| `GET` | `/writer/projects/{project_id}/manuscript` | fetch the canonical manuscript body |
| `PUT` | `/writer/projects/{project_id}/manuscript` | replace the canonical manuscript body and rebuild searchable chunks |
| `GET` | `/writer/projects/{project_id}/manuscript/search` | search indexed manuscript chunks with `q` and optional `limit` |
| `POST` | `/writer/projects/{project_id}/manuscript/append` | append text to the manuscript and rebuild chunks |
| `POST` | `/writer/projects/{project_id}/manuscript/replace` | replace a character range in the manuscript and rebuild chunks |
| `GET` | `/writer/projects/{project_id}/manuscript/revisions` | list manuscript revision metadata |
| `GET` | `/writer/projects/{project_id}/documents` | list background documents (id, title, kind, char count) |
| `POST` | `/writer/projects/{project_id}/documents` | create or overwrite a background document by title (upsert) |
| `GET` | `/writer/projects/{project_id}/documents/{document_id}` | fetch one background document with content |
| `PUT` | `/writer/projects/{project_id}/documents/{document_id}` | update title, kind, and content of a document |
| `DELETE` | `/writer/projects/{project_id}/documents/{document_id}` | delete a background document |
| `GET` | `/writer/projects/{project_id}/stream` | reattach SSE to a live background writer run (`no_active_run` when idle) |
| `PUT` | `/writer/settings` | persist the admin's model choice (`{"model": "<choice key>"}`); returned as `selected_model` on the project list |
| `POST` | `/writer/projects/{project_id}/messages` | stream a Claude Fable 5.2 answer as SSE |

Project request:

```json
{
  "title": "Novel title",
  "premise": "Core situation and continuity",
  "style_notes": "Voice, POV, tense, constraints"
}
```

Manuscript save request:

```json
{
  "body": "Full manuscript text...",
  "note": "manual save"
}
```

Manuscript append request:

```json
{
  "text": "New scene text...",
  "note": "append assistant reply"
}
```

Manuscript replace request:

```json
{
  "start": 1200,
  "end": 1840,
  "replacement": "Revised passage...",
  "note": "replace selected passage"
}
```

Background document request (`POST`/`PUT`):

```json
{
  "title": "Characters",
  "kind": "character",
  "content": "Reference notes kept separate from the manuscript..."
}
```

Documents are per-project reference material (worldbuilding, character sheets, outline, research) stored in `writer_documents`, unique by `(project_id, title)`; `POST` upserts by title. A document inventory (titles, kinds, sizes) is injected into the model's manuscript-context system block, and the model reads them with the `read_document`/`search_documents` tools and maintains them with `save_document`. Documents with kind `pinned` (up to 2, 6000 chars each) are injected in full every turn; the prompt instructs the model to maintain a pinned 'Story so far' synopsis so long-novel continuity does not require re-reading the manuscript.

Model selection: the admin's choice persists server-side in `writer_settings` (`PUT /writer/settings`, loaded as `selected_model` on the project list) and is used when a message request omits `model`. Choices: `fable` (Claude Fable 5.2, adaptive thinking, effort high), `fable_fast` (effort low), `deepseek_pro`, `deepseek_flash`, and `kimi_k3` (Kimi K3 through Moonshot's Anthropic-compatible endpoint, default thinking). Conversation history sent to the model is budgeted to ~30k chars (newest first, minimum 8 messages).

Message request:

```json
{
  "prompt": "Revise the selected passage so the narrator sounds colder.",
  "selection_start": 1200,
  "selection_end": 1840
}
```

`selection_start` and `selection_end` are optional character offsets into the canonical manuscript. When present, the selected range is supplied to the model alongside a bounded recent manuscript tail. Writer sends project instructions and manuscript context as separate 1-hour prompt-cache system blocks so repeated turns against unchanged context can produce `cache_read_input_tokens`; the UI shows cache read/write token counts from the final usage metadata. The visible UI does not expose `max_tokens`; `writer/config.py` owns the server-side default. The writer loop allows up to 16 model/tool rounds for continuity searches, edit retries, and final append/replace calls. The message route streams `text/event-stream` payloads: `user_saved`, `text_delta`, `budget`, `tool`, `provider_retry`, `ping`, `done`, and `error`. `provider_retry` reports a transient Anthropic/DeepSeek connection retry; `ping` is an empty keepalive event emitted while waiting on long model/tool calls. Writer generation is owned by a server-side background task registered in an in-process run registry; the browser SSE connection is only an observer. The run starts before the first SSE byte is sent, so an immediate client drop cannot prevent it. If the browser/proxy disconnects before the final event, the background task continues and persists successful manuscript edits plus final assistant/error metadata; the UI first reattaches to the live run via `GET /writer/projects/{project_id}/stream` (which replays a `run_status` event carrying `text_snapshot` — everything streamed so far — then follows live), and only falls back to polling project messages when no active run exists. A page reload also auto-reattaches to a still-running generation. If the server restarts mid-run, the cancelled run persists an explanatory assistant `error` message noting that tool edits applied before the restart are saved. For writer calls, a provider stream that accepts the request but produces no text/final event for 70 seconds is treated as a transient provider stall and retried by the server before surfacing an `error`; if no model/tool progress reaches the browser for 240 seconds, the stream returns an explanatory `error` event while the server-side writer run remains active. Writer tool calls run under the `system:writer` security-gateway caller; the allowed surface is the `system.writer` tool profile in `tool_gateway/profiles.py`, enforced by `writer.tools.build_writer_tools`, with explicit risk classes: `search_manuscript`, `read_manuscript`, `read_document`, and `search_documents` are `read`, while `append_to_manuscript`, `replace_in_manuscript`, and `save_document` are `write`. `read_manuscript` returns any character-offset slice of the saved manuscript (default: last 5000 chars, max 20000 per call). `search_manuscript` and `replace_in_manuscript` fall back to whitespace/quote-insensitive matching when a verbatim match fails, and their failure messages steer the model toward short distinctive queries instead of long quoted paragraphs. `done` includes `model`, `stop_reason`, token usage when provided by Anthropic, estimated USD cost, `manuscript_text`, `commentary_text`, and `display_text`. The model is instructed to edit the manuscript through writer tools when the request asks for an edit, and to use `<commentary>` only for questions, rationale, continuity notes, and clarification questions. Fable refusals arrive as successful streams whose final `stop_reason` can be `refusal`.

## Admin Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/logs` | raw chat log admin list |
| `GET` | `/admin/users` | list public/admin web accounts with fingerprint/passkey/chat counts |
| `GET` | `/admin/users/{user_id}` | one account detail with linked fingerprints and safe passkey metadata |
| `PATCH` | `/admin/users/{user_id}` | rename an account |
| `POST` | `/admin/users/{source_user_id}/merge` | merge a regular source account into a target account |
| `DELETE` | `/admin/users/{user_id}` | delete a regular account after username confirmation; chat logs remain fingerprint-retained |
| `GET` | `/reports` | completed non-programmer task reports |
| `GET` | `/reports/{report_id}` | one completed task report |
| `GET` | `/private-reports` | private report list |
| `GET` | `/private-reports/{report_ref}` | private report detail by ID or slug |
| `POST` | `/private-reports` | create/update private report |
| `POST` | `/private-reports/{slug}/publish` | publish private report into public research documents |
| `DELETE` | `/session/{session_id}` | delete chat logs for a session |
| `POST` | `/email/poll` | run one email polling cycle |
| `GET` | `/email/inbound` | list inbound email records |
| `GET` | `/email/pending` | list outbound approvals pending |
| `GET` | `/email/messages/{message_id}` | email detail plus reply prompt input for inbound |
| `POST` | `/email/drafts` | queue outbound reply draft |
| `POST` | `/email/messages/{message_id}/approval` | approve/send, save draft, or reject outbound email |
| `POST` | `/email/messages/{message_id}/internal-approve` | mark inbound email approved for internal delivery |
| `GET` | `/email/internal-approved` | list inbound emails approved for internal delivery |
| `POST` | `/email/messages/{message_id}/internal-deliver` | deliver approved inbound email to internal input path |

### Archival Translation

2026-09-07 확인. `services/api.py`에 포함된 `api_routes/archival_translation.py`가 소유하며 위 admin 인증을 사용한다.

| Method | Path | Result |
|---|---|---|
| `GET` | `/admin/archival-translation/specs` | 등록 스펙과 캐시·출력 상태를 담은 `{"specs": [...]}` |
| `POST` | `/admin/archival-translation/plan` | 모델 호출 없이 슬라이싱·청킹·견적. 내부 `_` 필드를 제외한 JSON |
| `POST` | `/admin/archival-translation/run` | 번역 진행·완료를 `application/x-ndjson`으로 스트리밍 |

두 POST는 같은 요청 모델을 사용한다:

```json
{"specId": "nkvd-1937-documents", "limitChunks": 0, "concurrency": 5, "retries": 3}
```

`specId`는 필수이며 파일 경로나 URL을 받지 않는다. 나머지는 선택 필드로 `limitChunks`는 0~1000(기본 0), `concurrency`는 1~16(기본 5), `retries`는 총 시도 수 1~5(기본 3)다. 모델·출력 예산은 registry가 결정한다. `limitChunks > 0`이면 처리한 청크를 캐시하지만 최종 fragment은 쓰지 않는다.

`plan` 결과에는 문서·청크 수, `oversizedBlocks`, 모델·견적 등이 포함된다. `run`은 프로세스 내부 잠금으로 한 실행만 허용한다(경합 시 409). 사전 스펙/preflight 오류는 400, 요청 모델 위반은 422다. 스트림 시작 뒤의 예외는 `error` 이벤트로 전달되므로 HTTP 상태만으로 성공을 판단하지 않는다.

진행 이벤트는 `plan`, `cacheInvalid`, `retry`, `usage`, `chunk`, `chunkFailed`, TM 관련 이벤트, `done`/`error`다. `usage`는 사용량·지연·오류 종류를, `tmSelected`는 선택 상태·출처·세그먼트 ID를, `tmConflict`/`tmInvalid`는 재사용 보류를 알린다. `done`의 `failures`가 비었는지와 `output`을 함께 확인한다. 청크 실패 또는 부분 실행에서는 `output`이 null이며, 전체 성공 결과에는 `stats`, `reviewOutput`, 잔존 문자 보고 등이 포함된다. frozen 스펙의 실행은 거부한다.

LLM 키는 프록시가 주입한다. 공통 실행·검증·재시도, CLI 재조립, DB 마이그레이션 현황은 [Translation Pipeline](translation_pipeline.md)을 따른다.

### Private Report Request

`POST /private-reports`:

```json
{
  "title": "Report title",
  "slug": "stable-slug",
  "markdown_body": "# Markdown",
  "source_task_id": 123
}
```

`POST /private-reports/{slug}/publish`:

```json
{
  "title": "Optional public title",
  "body": "Optional replacement markdown"
}
```

## Email Bridge Endpoints

`/email/*` routes are served by `leninbot-email-api.service` on `172.17.0.1:8002`. Through the public frontend, admin sessions continue to use `/api/proxy/email/*`; the frontend injects the backend admin key server-side. `POST /email/poll` remains as a manual admin action, while periodic polling is owned by `leninbot-email-poller.timer`.

## Email Approval Actions

`POST /email/messages/{message_id}/approval` accepts:

| `action` | Effect |
|---|---|
| `approve_send` | send queued outbound email |
| `save_draft` | keep as draft without sending |
| `reject` | reject outbound email |

## CORS

Main API CORS origins are read from `WEBCHAT_CORS_ORIGINS` as a comma-separated env value. `EMAIL_CORS_ORIGINS` and `A2A_CORS_ORIGINS` can override the email and A2A service origins respectively; `CORS_ALLOW_ORIGINS` is accepted as a compatibility alias. Default:

- `https://cyber-lenin.com`
- `http://localhost:3000`

Update `.env` or the systemd environment when frontend deployment origins change; Python code should not need to change.
