# LLM 게이트웨이 (llm/gateway.py + llm_proxy/)

최종 확인: 2026-10-08 (GPT-6.1 Sol·Sonnet 5.5·Haiku 5.5로 티어 교체, 가격 확인).

모든 LLM API 호출이 지나는 단일 seam. 툴 보안 게이트웨이(`security_gateway/`)의
LLM 버전으로, 같은 패턴을 따른다: 단일 관문 + 이중 싱크 감사 + shadow→enforce 롤아웃.
두 절반으로 구성된다:

- **관찰/정책 절반** — `llm/gateway.py` (in-process): 호출 전 정책 체크, 호출 후
  토큰/비용 감사. LiteLLM proxy의 spend-log/예산 데이터 모델 차용.
- **강제 절반** — `llm_proxy/` (`leninbot-llm-proxy.service`, 127.0.0.1:8110):
  **키 주입·텍스트 모델 정규화 프록시**. 프로바이더 API 키는 이 서비스의 systemd
  credential에만 있고, 다른 서비스의 클라이언트는 placeholder 키(`via-llm-proxy`) +
  프록시 base_url로 구성된다. 텍스트 생성 요청의 모델 선택만 `tier:high|medium|low`(Claude/OpenAI는 `frontier`도 지원) 또는 등록된 이전 ID에서 현행 ID로 정규화한다. Gemini `batchGenerateContent` 제출도 같은 모델 정규화·정책 검사에 포함한다. 알 수 없는 텍스트 모델은 400으로 거절한다. 그 밖의 본문과 응답 스트림은 바이트 그대로 중계하며(`aiter_raw`), 인증 헤더만 교체한다. 키 제거는 완료됐다(아래
  "Enforcement — 키 제거 완료") — 키 없는 코드는 프로바이더를 직접 호출할 수 없다.

## Seam이 되는 지점

| 지점 | 커버 범위 |
|---|---|
| `llm.agent_loop.LoopState.add_cost` | 모든 툴-루프 라운드 (두 프로토콜 어댑터의 비용 이벤트가 이미 여기로 모임 — Claude·DeepSeek·Kimi Writer·GPT·Kimi·로컬) |
| `llm.agent_loop.run_tool_loop` 진입부 | 에이전트 턴당 1회 정책 체크 (`check_llm_call`) |
| `llm.call_registry.generate_sync` | 등록된 원샷 호출 전부 (gemini/deepseek/openai/claude/kimi executor) |
| `llm.instrumented_clients.AuditedGenAIClient` | graphiti-core가 소유하는 Gemini 추출·임베딩 SDK 호출 (임베딩 토큰은 SDK 미제공이라 `embed_content:estimated` 라벨의 보수적 추정치) |
| `browser.use_agent._AuditedBrowserChatMixin`, `browser.computer_use`, `telegram.commands.handle_photo` | browser-use 매 step, native OpenAI computer-use Responses 호출, Telegram vision 직접 호출 |

새 호출부를 만들 때: 루프면 `chat_with_tools`를, 원샷이면 registry `generate()`를
쓰고 모델은 ID 대신 `tier:low`처럼 지정한다. 레지스트리는 실행 전에 티어를 현행 ID로 해석한다. 직접 SDK 스크립트도 프록시 URL에 `model="tier:low"`를 보낼 수 있다. 기존 구형 ID는 동일 티어의 현재 ID로 정규화하며, GPT-6 Chat Completions 도구 호출은 Luna에서 `reasoning_effort=none`일 때만 통과시키고, 추론을 켰거나 Sol·Astra(Chat Completions 도구 미지원)이면 Responses API로 옮기도록 400을 반환한다. 그 밖의 직접 SDK 호출은 만들지 말 것.
`bot_config`의 SDK 객체는 애드혹 직접 사용도 놓치지 않도록 `AuditedAsyncAnthropic`/
`AuditedAsyncOpenAI`로 감싸지만, 툴 루프 요청은 `with_audit_owner(..., "loop")`로 소유자를
표시한다(2026-09-19부터 프록시는 `x-llm-caller`를 감사 행에만 쓰고 상류 제공자에게는 전달하지 않는다). 래퍼는 caller 헤더·DeepSeek thinking 기본값은 그대로 주입하면서 자체
`external_sdk` 정책/비용 행만 생략하고, `LoopState.add_cost`가 유일한 과금 행을 쓴다.
따라서 같은 비스트리밍 응답이 `external_sdk`와 `loop`에 중복 집계되지 않는다.

## API

```python
from llm.gateway import check_llm_call, record_llm_call, LLMGatewayDenied

check_llm_call(surface="loop|oneshot", caller=..., model=..., provider=None)
#   정책 위반 + enforce=true → LLMGatewayDenied. shadow에서는 would_deny 기록 후 통과.
#   내부 오류는 항상 fail-open (호출을 깨지 않는다).

record_llm_call(surface=..., caller=..., model=..., tokens_in=..., tokens_out=...,
                cache_read=..., cache_create=..., cost_usd=None, latency_ms=..., status="ok",
                token_semantics="anthropic|openai|gemini", estimate_cost=True)
#   cost_usd 미지정 시 provider_registry 가격표로 추정 (모르는 모델은 None — 날조 금지).
#   절대 raise하지 않는다.
```

## 감사 — 이중 싱크 (security_gateway/audit.py와 동일 구조)

1. `llm_gateway.audit` 로거의 `llm_call {json}` 라인 → journald (항상, 동기)
2. `llm_audit_log` PG 테이블 (메인 DB) — 백그라운드 워커 스레드, fire-and-forget.
   큐 2000건 초과분·싱크 실패분은 드롭 (로그만). `LENINBOT_LLM_AUDIT_DB=0`이면
   DB 싱크 생략 (유닛 테스트 러너가 설정).

### 감사 싱크 — 프록시가 유일한 DB 기록자 (2026-09-04)

이전에는 행을 만든 모든 프로세스가 직접 INSERT 했다. 그래서 서비스마다 전권 DB
비밀번호가 필요했고, 시크릿이 없는 애드혹 스크립트는 감사 행을 조용히 버렸다
(2026-09-03 재임베딩 스크립트가 그 예). 이제 `ops/audit_sink.py` 하나가 양쪽 장부
(`llm_audit_log`, `tool_audit_log`)의 컬럼 화이트리스트·캡·INSERT를 갖고, 기록
경로는 세 가지 모드로 갈린다 (`ops.audit_sink.mode()`):

| 모드 | 조건 | 동작 |
|---|---|---|
| `local` | `llm_proxy.app`가 import 시 `set_local_sink(True)` | 프록시 자신의 행은 직접 INSERT |
| `proxy` | 정책의 `proxy_base` 설정됨 (프로덕션 기본) | 워커가 최대 50행씩 `POST {proxy}/audit/{llm\|tool}` |
| `db` | proxy_base 없음 (테스트·독립 도구) | 예전처럼 직접 INSERT |

`LENINBOT_AUDIT_SINK=db|proxy`로 강제할 수 있다. 큐 포화나 sink 실패 시 행은
`data/audit_spool/`에 저장되고 워커가 다시 전송한다. 프록시의 DynamicUser는
`StateDirectory=leninbot-audit-spool`을 쓰며 환경변수
`LENINBOT_AUDIT_SPOOL_DIR=/var/lib/leninbot-audit-spool`로 경로를 지정한다.
2026-09-24 unit 원본을 `/etc/systemd/system/`에 설치하고 daemon-reload·재시작했다.
`systemctl show`에서 `StateDirectory=leninbot-audit-spool`, 모드 `0700`을 확인했고
`/health`는 `audit_sink: ok (role)`이다. 다른 호스트에서 unit 설정이 빠졌다면
쓰기 불가 경로를 감지해 서비스 전용 `PrivateTmp`로 폴백하지만, 이 경로는 unit
재시작 후 보존을 보장하지 않는다.
`venv/bin/python scripts/audit_spool_status.py`로 현재 계정의 미전송 행 수를 확인한다.
실제 유실은 spool 쓰기 실패 로그로 구분한다. sink 수락 직후 프로세스가 종료되면
재전송된 행이 중복될 수 있다.

프록시 쪽: `POST /audit/{kind}`는 본문 1 MB·200행 캡, 미지 컬럼은 400(스키마
드리프트는 테스트에서 드러나야지 null로 묻히면 안 된다), 문자열은 캡으로 잘라
저장, DB 장애는 503(클라이언트가 로그 남기고 spool 저장). `GET /audit/spend/today`는
클라이언트 프로세스의 예산 정책(`_today_spend`)이 읽는다 — 프록시가 권위 판정
지점이므로 클라이언트가 DB를 읽을 이유가 없어졌다. `/health`에 `audit_sink`
필드가 붙지만 상태 코드에는 영향 없다: DB 장애가 LLM 트래픽을 막으면 안 된다.

감사 롤 연결 풀은 `AUDIT_DB_POOL_MAX`(기본 3)개다. psycopg2 풀은 빈 연결이 없으면
기다리지 않고 `connection pool exhausted`를 던지므로, `_SinkConn`이 같은 수의
슬롯(`_sink_slots`)에서 최대 `SINK_POOL_WAIT_SECONDS`(10초) 기다린 뒤 연결을 받는다.
클라이언트의 `_today_spend`는 이벤트 루프 밖에서도 조회를 한 번에 하나만 한다
(`_spend_refresh_lock`): 캐시가 함께 낡은 워커 스레드들은 첫 조회의 답을 기다려 쓴다.
2026-12-20, 워커 8개짜리 `llm.adhoc` 배치에서 60초 캐시가 만료될 때마다 스레드들이
동시에 조회해 풀 3개를 넘겼고 `/audit/spend/today`가 503을 냈다(그 호출들은 예산
검사를 건너뛰었다; 감사 행 INSERT는 실패하지 않았다).

클라이언트 쪽: POST 타임아웃 3초, 연결 실패는 0.5초 후 1회 재시도(프록시
재시작 블립 흡수), 4xx는 재시도 없음. 실패 첫 회 WARNING, 반복은 DEBUG.
systemd 밖 프로세스(INVOCATION_ID 없음)가 낸 LLM 행은 `label`에 ` [adhoc]`이
붙어 비용 보고서에서 서비스와 구분된다.

**INSERT 전용 롤 (선택, 권장):** `.env`의 `AUDIT_DB_USER`와 credential
`AUDIT_DB_PASSWORD`가 있으면 프록시는 그 롤로 별도 커넥션 풀을 연다. 없으면
메인 DB 유저(`db_password`)로 INSERT 한다 — 동작은 같고 최소권한만 덜하다.
한 줄 설치: `sudo scripts/install_audit_sink_role.sh` (아래 네 단계를 순서대로 수행). 수동으로 하면 롤은 `schema_migrations.py --only audit-sink-role`이 만든다 (CREATE/ALTER ROLE +
두 표 INSERT + 시퀀스 + `llm_audit_log` SELECT(지출 합계용)). 순서: (1) sudo
`manage_secrets.py add AUDIT_DB_PASSWORD`, (2) `.env`에 `AUDIT_DB_USER=leninbot_audit`,
(3) 마이그레이션, (4) 유닛의 주석 처리된 `LoadCredentialEncrypted=audit_db_password`
해제 + daemon-reload + 프록시 재시작. 파일이 없는 LoadCredentialEncrypted는 유닛
시작을 실패시키므로 (1) 전에 (4)를 하면 안 된다.

읽기 쪽 운영 CLI(`scripts/security_gateway.py audit`, `llm_registry_cli`)는 여전히
DB 읽기 권한이 필요하다 — 싱크는 쓰기만 다룬다.

컬럼: ts, surface(loop|oneshot|external_sdk|browser_use|vision|proxy), caller(에이전트명/feature키), provider, model,
label(라운드 라벨), tokens_in/out, cache_read/create, cost_usd, latency_ms,
status(ok|error|denied|would_deny), error_excerpt.

토큰 의미론 주의: Anthropic 프로토콜은 tokens_in이 캐시 토큰을 **제외**하고,
OpenAI 호환과 Gemini는 prompt_tokens가 캐시 히트를 **포함**한다. DeepSeek/Kimi처럼
가격표가 프로토콜별로 겹치는 모델은 호출부가 `token_semantics`를 명시한다. Gemini
가격은 [Google AI Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing)의
2026-09-23 standard tier를 기준으로 `provider_registry.GEMINI_PRICING`에 둔다.

GPT-5.6과 GPT-6은 OpenAI 호환 의미론에서도 입력을 ordinary/cache-read/cache-write 세 종류로
나눈다. `usage.prompt_tokens_details.cache_write_tokens`를 `cache_create`에 보존하고,
ordinary input에서는 cache read와 write를 모두 뺀 뒤 각각 공식 단가로 다시 계산한다.
272K 입력 토큰을 초과하면 전체 요청에 long-context 단가(입력 2배·출력 1.5배)를
적용한다. GPT-6 Responses 응답의 `input_tokens_details.cached_tokens`도 같은 비용 계산에 대응한다. 공식 단가: [GPT-6.1 Sol](https://developers.openai.com/api/docs/models/gpt-6.1-sol), [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna), [Claude Opus 5.5](https://www.anthropic.com/claude-opus-5-5).

DeepSeek V4는 **시간대별 요금**이다: 2026-08-16 16:00 UTC(베이징 08-17 00:00)부터
평면 단가를 버리고 피크(UTC 01–04·06–10시)/오프피크(그 외, 피크의 절반) 티어로
바뀐다. 정적 표에 두지 않고 `provider_registry.deepseek_price_triple(model, now)`가
호출 시각으로 해석하며, `anthropic_pricing_table()`·`openai_compatible_pricing()`·
`gateway.estimate_cost_usd()`가 이를 경유한다. 컷오버 전은 옛 평면 단가. 큐레이터
실제 운영 모델과 실행 상태는 `commulingo_pipeline.md`를 따른다.
2026-09-10 04:00 UTC부터 `deepseek-flash`와 기존 Flash ID는 V4.1 Flash 요금으로
전환한다. 실제 Pro ID는 2026-09-14 04:00 UTC까지 기존 요금을 유지한다. 새 피크 규칙은 9월 10일부터 Pro를 포함해 월–금에만 적용하고 주말은 전 시간 오프피크다. 근거는
2026-09-10 사용자가 제공한 갱신 DeepSeek API 이메일 공지이며 공개 웹 검증과 구분한다.
이전 요금 구간은 유지한다. 모델 ID와 공급자 측 Pro 라우팅의 경계는
`llm_provider_architecture.md`를 따른다.
CommuLingo의 현행 작성 모델·운영 상태는 [commulingo_pipeline.md](commulingo_pipeline.md)가 소유한다. DeepSeek 시간대 단가는 DeepSeek으로 실행한 모든 호출에 적용된다.

## 정책 설정 계층 (mtime 핫리로드)

정책은 세 계층을 순서대로 병합한다.

1. `llm/gateway.py`의 코드 fallback
2. Git이 추적하는 `config/llm_gateway.defaults.json` — 권장 기본값과 배포 토폴로지
3. Git에서 제외한 `config/llm_gateway.local.json` — 해당 호스트의 가변 운영값

운영 CLI는 local 파일만 원자적으로 수정한다. 따라서 예산·차단 목록·kill switch를
바꿔도 작업트리가 더러워지지 않고, `git pull`이 호스트 정책을 덮어쓰지 않는다.
local 파일이 없거나 특정 key가 없으면 tracked default를 그대로 상속한다.

```json
{
  "enforce": true,                // false로 local override하면 shadow
  "block_all": false,             // kill switch
  "blocked_providers": [],
  "blocked_models": [],
  "daily_budget_usd": 100,        // UTC 일일 총액 캡 (2026-11-12 사용자 결정, 전역 백스톱)
  "daily_budget_per_provider": {} // {"claude": 20.0} 형태
}
```

예를 들어 한 호스트에서 일시적으로 shadow 모드와 일일 총액 cap만 적용하려면 local
파일은 아래 두 key만 가지면 된다.

```json
{
  "enforce": false,
  "daily_budget_usd": 25
}
```

- `daily_budget_per_provider.claude`는 Claude 월간 API 크레딧(결제 주기마다 지급, 이월 없음)을 하루 단위로 나눠 쓰기 위한 상한이다. Writer(Fable)와 프록시를 거치는 스크립트의 Claude 호출도 같은 상한에 합산된다. 상한에 닿으면 Telegram chat/task의 Claude 턴은 실패하지 않고 DeepSeek로 넘어간다([Provider 구조](llm_provider_architecture.md#provider-paths)). 그 밖의 Claude 호출부는 거부를 그대로 받는다.
- 예산 체크는 `llm_audit_log`의 당일 SUM(cost_usd) (60초 캐시). 이벤트 루프 스레드에서는 조회를 기다리지 않는다: 오래된 캐시(첫 채움 전에는 미확인=fail-open)를 쓰고 백그라운드 스레드가 갱신한다(2026-11-12). 프록시의 정책 판정도 같은 함수를 쓴다.
- **DB 조회 실패 시 fail-open** — 봇 가용성이 enforcement보다 우선.
- 롤아웃은 툴 게이트웨이와 동일: shadow로 데이터를 쌓고, would_deny가 오탐 없음이
  확인되면 enforce로 올린다. **2026-08-05 enforce 전환 완료** — 차단 리스트·예산은
  전부 비활성이라 현재 거부되는 호출은 없고, 정책을 설정하는 즉시 강제된다(핫리로드).
  전환 검증: 프록시 스모크(`GET /anthropic/v1/models` → 200 통과) + 감사 행 확인.

**판정 지점은 둘, 로직은 하나, 권위는 프록시** (2026-08-05). 판정 로직은
`evaluate_policy()` 한 곳이고, in-process `check_llm_call`(빠른 실패 + caller 태깅)과
**프록시**가 같은 함수를 부른다. 프록시 쪽 판정이 권위다 — 키가 프록시 건너편에만
있으므로 클라이언트가 이 판정을 건너뛸 방법이 없다. OpenAI/Anthropic은 요청 본문,
Gemini는 `models/{model}:method` URL 경로(퍼센트 인코딩 포함)에서 모델을 읽는다.
원본 바이트는 그대로 전달한다. 라우트명은 정책 프로바이더명으로 매핑한다
(anthropic→claude, moonshot→kimi). enforce 시
403 + `surface=proxy` 거부 행을 기록한다. 허용된 upstream 요청도 `surface=proxy`의
비과금 transport 행(`estimate_cost=False`)을 남겨 in-process 감사와 대조할 수 있다.
이 transport 행은 **스트림이 실제로 끝난 시점**에 쓴다(2026-08-14,
`relay_and_record`): 헤더 도착 시점에 쓰면 중간에 끊긴 스트림이 영원히 ok로
남고 latency_ms가 헤더까지의 시간만 재기 때문이다. 이제 status가 스트림의 실제
결말을 반영하고(업스트림 중단 `stream aborted: …`와 클라이언트 이탈
`client disconnected mid-stream`을 error_excerpt로 구분), latency_ms는 스트림
전체 시간이다. 헤더 도착·스트림 종료는 각각 journald 로그 라인도 남긴다.
종료 이벤트(`data: [DONE]`, `event: message_stop`, `event: response.completed`)를
이미 전달한 뒤의 클라이언트 이탈·취소는 ok로 기록한다(2026-10-01). SDK가 종료
이벤트에서 읽기를 멈추고 연결을 닫아 upstream 종료 대기 중인 relay가 취소되던
경우로, 응답은 완전히 전달됐는데 주 30여 건이 `stream aborted: CancelledError`로 남았다.

### 호출자 이름 없는 POST 거부 (2026-11-22)

프록시는 `x-llm-caller` 헤더가 비어 있는 provider POST를 400으로 거부하고
`surface=proxy`, `status=denied` 행을 남긴다(`llm_proxy.app.missing_caller_reason`).
GET(모델 목록, 배치 조회)은 비용이 없어 이름 없이 통과한다. 정책 키는
`require_caller`(기본 true, 핫리로드)이고, 끄려면 `config/llm_gateway.local.json`에
`"require_caller": false`를 둔다. 계기: 2026-11-22까지 30일 동안 호출자 없는 Opus
POST가 848건 있었고, 추적한 11-18분 34건은 frontend 세션이 쓴 임시 번역 스크립트가
프록시를 직접 부른 것이었다. 장부로는 누가 썼는지 알 수 없었다.

헤더는 다음이 붙인다. `AuditedAsyncAnthropic`/`AuditedAsyncOpenAI`는 감싼 SDK 객체의
기본 헤더에 caller를 넣어 `create` 외의 엔드포인트도 이름을 달고 나간다.
레지스트리 원샷 executor는 feature 키를, `genai.Client`를 직접 만드는 곳(KG graphiti,
사료 배치, 누락 임베딩 스크립트, 레지스트리 Gemini)은
`llm.instrumented_clients.genai_http_options(base, caller)`를, browser-use 채팅 객체는
`browser_use`를 쓴다. 새 임시 스크립트도 레지스트리나 `bot_config` 클라이언트를 쓰면
자동으로 붙는다. 헤더는 상류 제공자에게 전달하지 않는다.

## 운영 CLI

```bash
venv/bin/python scripts/llm_gateway_cli.py status        # 정책 + 오늘 스펜드 + 오늘 거부(denied/would_deny) 건수
venv/bin/python scripts/llm_gateway_cli.py spend --days 7  # 일별 합계 + 기간 총계 포함
venv/bin/python scripts/llm_gateway_cli.py tail -n 30
venv/bin/python scripts/llm_gateway_cli.py set daily_budget_usd 25   # local override, 핫리로드
venv/bin/python scripts/llm_gateway_cli.py unset daily_budget_usd    # tracked default 상속
```

DB 명령은 자격증명 필요: `DB_PASSWORD="$(cat /run/credentials/leninbot-api.service/db_password)"`.

## 테이블 생성

`scripts/schema_migrations.py --only llm-audit-log` (2026-08-04 프로덕션 적용 완료).

## 프록시 라우팅 (2026-08-04 가동)

effective policy의 `"proxy_base": "http://127.0.0.1:8110"`이 스위치다. 저장소의
권장값은 `config/llm_gateway.defaults.json`에 있고, 다른 배포 토폴로지가 필요한
호스트만 `config/llm_gateway.local.json`에서 override한다.
설정되면 (env의 명시적 base URL 오버라이드가 없는 한) 관리형 클라이언트 전부가
프록시 경유로 구성된다: bot_config의 6개 클라이언트(Claude·OpenAI·DeepSeek 양栈·
Kimi 양栈), registry 원샷 executor 5종(gemini 포함), writer 클라이언트, browser
워커/browser-use의 provider 챗, Telegram vision. `null`로 되돌리고 재시작하면 직접 호출로 복귀한다
(롤백 경로). 클라이언트 구성이 임포트 시점이라 반영은 서비스 재시작.

### DeepSeek thinking 기본값 주입 (2026-08-14)

DeepSeek V4는 요청이 아무 말도 안 하면 thinking ON이고, 추론이 max_tokens를 reply와
나눠 쓰므로 텍스트만 원한 호출이 예산 전부를 추론에 태우고 본문 없는 200을 받는다.
관리 경로는 전부 명시한다(래퍼 `thinking_off`, 루프 파라미터, registry 스펙 —
`research_markdown_translation`도 2026-08-14부터 명시적 enabled). 문제는 **애드혹
스크립트가 반복적으로 누락**하는 것 — AST 컨포먼스 테스트는 temp_dev/저장소 밖을
안 보고 런타임엔 아무것도 못 막는다. 그래서 키가 있는 유일한 지점인 프록시가
백스톱이다: deepseek 라우트의 completion 경로(`chat/completions`·`v1/messages`)로
온 JSON object 본문에 `thinking` 키가 없으면 `{"type": "disabled"}`를 주입한다
(`apply_deepseek_thinking_default`). 키가 있으면(값 불문) 바이트 그대로 통과 —
바이트 패스스루 원칙의 유일한 본문 예외이며, 주입 시 transport 감사 행 label에
` +think-off-default`가 붙고 journald 로그가 남는다. thinking ON이 필요한 애드혹
호출은 명시적으로 `thinking: {"type": "enabled"}`를 보내면 된다.

Registry executor는 `resolve_provider_connection()`으로 base URL과 credential을 동시에
해석한다. 따라서 keyless gateway mode의 placeholder가 정상 credential로 취급되고,
archival translation preflight도 로컬 provider key를 잘못 요구하지 않는다. 반대로 명시적
direct endpoint override에는 실제 provider key가 필요해 placeholder가 외부 endpoint로
전송되지 않는다.

라우트: `/{provider}/{path}` → upstream `/{path}`. provider는 anthropic / deepseek /
moonshot / openai / gemini / openrouter / typesafe다. KG와 Writer도 각각 공용 gemini/anthropic route와 key를
사용한다. `openrouter`(`openrouter_api_key`)와 `typesafe`(`typesafe_api_key`)는 2026-09-19 Jev System One
판정 경로로 추가했다(`llm_call_registry.md`의 `decide()`; 같은 날 16:39부터 `typesafe`가 운영 경로, `openrouter`는 예비). 두 credential은 정적 유닛이 아니라
`scripts/migrate_secrets_to_credstore.py`가 credstore에 있을 때만 `leninbot-llm-proxy` 드롭인에 마운트하고,
`PROVIDERS` 항목이 `optional: True`라 키가 없는 호스트에서는 그 라우트만 503을 내고(`decide()`는 None으로
폴백) `/health`는 200을 유지한다.
`/health`는 optional이 아닌 모든 route에 쓸 키가 있을 때만 200, 아니면 503이다.
proxy unit의 `ExecStartPost=wait_llm_proxy_ready.py`가 200까지 기다리므로 소비 unit의
`Wants/After=leninbot-llm-proxy.service`는 실제 readiness 뒤 시작을 보장한다.

### 잔액·비용 통합 조회

`scripts/llm-balances [--days 1..30] [--json]`과 owner 전용 Telegram 명령
`/llm_balance [1~30]`의 기본 기간은 30일이다. OpenAI/Claude는 Admin 키로 조회한
공식 사용 비용만 표시하며, 키 누락·조회 실패 때도 로컬 추정액으로 대체하지 않는다.
DeepSeek/Kimi는 공식 잔액과 봇 기록의 기간별 사용 비용 추정을 함께 표시한다.
Gemini/Local도 기존 로컬 추정 표시를 유지한다. 추정에는 기간·출처·호출 수를
명시하고 DB 조회 실패를 0달러로 표시하지 않는다. SQL에서 OpenAI/Claude를 제외하며,
이 두 provider의 JSON에는 `local_audit`를 넣지 않는다. 공식 값은 localhost
LLM proxy의 고정 billing route에서, 나머지 provider 추정은 읽기 전용 DB에서 조회한다.

Claude Cost API의 `amount`는 소수 센트 문자열이므로 프록시에서 100으로
나눠 USD로 정규화한다. OpenAI의 `amount.value`는 USD 그대로 사용한다.
근거: [Anthropic Usage and Cost API](https://platform.claude.com/docs/en/manage-claude/usage-cost-api#cost-api).

OpenAI Costs API는 사용 비용이며 API credit balance를 반환하지 않는다.
크레딧 잔액 자동 조회는 지원하지 않고 billing 대시보드로 안내한다.

Admin credential은 범용 `/{provider}/{path}` map에 등록하지 않는다. 로컬 전용
`/billing/{deepseek|kimi|openai|claude}`가 provider별 고정 GET 경로와 날짜 파라미터만
만들 수 있으므로, 비용 조회를 위해 넣은 조직 Admin 키로 다른 관리 API를 호출할 수
없다. Admin 키가 credstore에 없으면 구조화된 `credential_missing`을 반환하며
`/health` readiness에는 영향을 주지 않는다.

2026-09-12 조회에서 9월 9~10일의 Claude 로컬 감사액에 fake-client 테스트
기록이 섞인 것을 확인했다. 입력 10,000,000 / 출력 1,000,000 토큰인 예산 초과
fixture 11행이 합계 $495를 만들었으며 실제 청구 근거로 사용할 수 없다.
`tests/conftest.py`는 pytest 수집 전에 `LENINBOT_LLM_AUDIT_DB=0`을 설정하고,
세 loop 테스트 모듈도 unittest 단독 실행 시 동일하게 sink를 비활성화한다.
이 예방 변경은 기존 감사 행을 삭제하거나 보정하지 않는다.

## Enforcement — 키 제거 완료 (2026-08-05)

`scripts/remove_llm_provider_keys.sh`(root)로 13개 서비스에서 anthropic/deepseek/
moonshot/openai 키 credential을 주석 처리했다. **이제 실키는 leninbot-llm-proxy에만
있고, 키 없는 코드는 프로바이더를 직접 호출할 수 없다.** 검증: keyless 서비스 전부
정상 기동, KG init 성공, 웹챗 라이브 스트리밍이 프록시 로그(`POST
/deepseek/anthropic/v1/messages → 200`)와 `llm_audit_log` 라운드 행으로 확인됨.

- 사전 조치: `.env`의 `OPENAI_API_KEY=via-llm-proxy` + `OPENAI_BASE_URL=프록시`
  (graphiti-core 내부 reranker — env로 AsyncOpenAI를 만드는 경로 — 를 프록시로).
  프록시 자신은 credential 파일 직독이라 이 env에 오염되지 않는다.
- **롤백**: 각 파일 옆의 `.bak-llmkeys` 백업 복원 + `systemctl daemon-reload` + 재시작.
- LLM provider 키 보관소는 `leninbot-llm-proxy`다.
  `research-document-translation`도 현재는 registry와 프록시를 사용하는 소비자이며
  provider 키를 마운트하지 않는다(DB credential만 사용).
- **gemini도 편입 완료 (2026-08-05 2차)**: graphiti 추출·임베딩은 `client=`로
  프록시 경유 `genai.Client`를 주입받고, browser-use vision 폴백(ChatGoogle
  `http_options` / ChatOpenAI `base_url`)도 프록시 경유한다. ChatGoogle의
  Gemini 3.8 Flash 기본값은 `config.thinking_config.thinking_level=LOW`를 쓴다
  (설치된 browser-use 0.12.5는 3.8을 신규 모델로 판별하지 못해 생성 옵션으로 전달).
  gemini 키 제거 후
  keyless 상태에서 KG 스모크 ok=true + 프록시 로그의
  `POST /gemini/.../batchEmbedContents → 200`으로 검증. ad-hoc KG 스크립트도
  프록시 URL과 placeholder 키를 사용한다.

## Seam 밖에 남은 호출

새 일회성 스크립트는 seam 안에서 돈다: `llm.adhoc`이 registry executor를 거쳐 프록시로 나가므로 credential을 넘길 필요가 없다([llm_call_registry.md](llm_call_registry.md)의 "일회성 스크립트"). 아래는 그 이전에 만든 예외다.

- **수동 maintenance/일회성 스크립트** —
  `scripts/classify_untyped_entities.py`, `skills/kg-maintenance/scripts/*`는 운영 상주
  서비스가 아니며 operator가 명시적으로 provider credential을 전달해 실행하는 경로다.
  서비스 keyless 경계에는 포함되지 않는다. CommUlingo Wikipedia-evidence 사건 링크
  스크립트는 `commulingo_event_evidence_labels` registry executor로 이전되어 이 예외에서
  제외됐다.
- **Codex CLI 위임** (GPT Pro 구독 — 과금 자체가 API 밖)
- 로컬 임베딩 서버 (BGE-M3, :8100 — LLM 아님, 비용 없음. 프록시는 :8110)

Razvedchik의 독자 `cloud_llm.py`는 2026-08-05 삭제했다. 댓글·관찰·답글·디브리핑은
각각 registry executor feature로 이동해 다른 원샷 호출과 같은 정책·감사·프록시 경로를 쓴다.

## 테스트

`tests/test_llm_gateway.py`: provider 추론, 비용 추정(양쪽 토큰 의미론·GPT-5.6
cache-write/장문 티어·dated 모델 프리픽스·미지 모델 None), 정책
(shadow/enforce/예산/fail-open), LoopState seam 전달. 루프 계약 회귀와 SDK 래퍼의
단일 감사 소유권은 `test_*_loop_rounds.py`가 잡는다.
`tests/test_llm_balances.py`는 Admin 키 고정 경로, provider 응답 정규화, 공식 데이터 표시를 검증한다.

## 짧게 사는 프로세스의 감사 유실 (2026-08-06)

DB 싱크 워커는 daemon 스레드다. 오래 사는 서비스에서는 문제가 없지만, 배치
스크립트처럼 한 번 돌고 끝나는 프로세스는 워커가 큐를 비우기 전에 죽어서 행이
통째로 사라졌다. 프록시 쪽 행(`surface=proxy`)은 남으니 지출 자체는 보존되지만,
`caller`를 들고 있는 것은 in-process 행이라 CLI 실행만 비용 귀속이 빠졌다.

`gateway.flush_audit(timeout)`이 큐가 빌 때까지 기다린다. 워커가 처음 뜰 때
`atexit`에 자동으로 걸리므로 호출부가 따로 부를 필요는 없다. 대기 상한은
`LENINBOT_LLM_AUDIT_FLUSH_SECONDS`(기본 5초)이고, 시간을 넘기면 남은 행 수를
경고로 남기고 포기한다 — 종료 경로를 붙잡고 있는 것보다 낫다.

## 번역 상세 결과와 재호출 계측 (2026-09-07 확인)

`llm.call_registry.generate_detailed`는 text/error_kind/error/truncated/usage/attempts/latency_ms/retry_after를 반환한다. 기존 `generate_sync`는 이 결과의 text/None 호환 래퍼다. `profile=` 오버라이드를 사용하는 비교 실행도 같은 정책 검사와 감사 경로를 지난다. 내부 출력 예산 확대 시도는 버린 응답까지 각각 계측하며 상세 결과 usage는 합계다. 기존 요약 호출의 잘린 텍스트 반환 호환성은 유지하되 번역 공통 계층은 truncated를 거부한다. 영구 오류와 일시 오류 구분 및 번역 재시도 소유권은 `translation_runtime/`에 있다.

표준 사료·연구 Markdown·DB JSON 번역은 공통 실행 계층을 사용한다. DeepL 정적 페이지는 별도 HTTP 어댑터이며, 사료 `--probe`는 진단용 executor 직접 호출이라 상세 registry 감사와 구분한다. 모델 기본값·재시도 단계·타이머·실행 명령은 [Translation Pipeline](translation_pipeline.md)을 따른다.

### 루프 소비자별 토큰 계측

`LoopState`는 전달받은 `budget_tracker`에 응답별 `input_tokens`, `output_tokens`,
`cache_read_tokens`, `cache_create_tokens`, `llm_responses`, `observed_llm_cost_usd`를
누적한다. 입력 토큰은 프로토콜 간 비교를 위해 캐시를 포함하며, Anthropic 어댑터는
`token_semantics=anthropic`을 전달한다. 기존 감사 행의 제공자별 토큰 의미와 비용 계산은
그대로다. 새 계측은 provider fallback에서도 누적되고 예외 시 이미 받은 응답을 보존한다.
`observed_llm_cost_usd`는 부분 관측치일 수 있으므로 그 값만으로 미정산 예약을 해제하지 않는다.

## Operator MCP cost and budget report

`usage_and_budget_report` reuses `ops.llm_balances` official billing and local estimation
collectors. Local query failure yields unknown, not zero. `/audit/spend/today` supplies
live UTC budget accounting separately from the requested cost window; caps are interpreted
through this process's `load_policy`, with running proxy policy application marked unknown.
Remaining is a labelled calculation and null for uncapped/unavailable amounts. Provider
filtering never reduces the spend used for a global cap. See [MCP gateway](mcp_gateway.md).
