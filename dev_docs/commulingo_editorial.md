# CommuLingo 편집 저장 계약

자동 인물·용어 보강의 실행·복구·예산·공개 정책은 [파이프라인](commulingo_pipeline.md)을 따른다.
이 문서는 공통 저장 서비스와 직접 편집 도구의 계약을 설명한다.

## 저장 소유권과 RPC

인물·상세 절 저장은 frontend `data/commulingo/person-editorial-service.js`가 소유한다.
Python `commulingo/people.py`와 제안 승인 스크립트는
`commulingo/person_service.py`를 통해 같은 JS Admin 저장소를 호출한다.
직접 SQL fallback은 없다. 파이프라인의 용어·원자적 공개는 frontend
`editorial-pipeline-service.js`가 담당한다. 편집 쓰기는 공통 advisory lock으로 직렬화한다.
사건 카드·본문 절·사건 인물·직책 행 쓰기도 2026-10-05부터 frontend
`content-editorial-service.js`(MCP `editorial_store`의 history_event·history_event_section·
history_event_person·office_row 대상)가 검증·반영·제안 기록·리비전을 맡는다. `_run_edit`는
이 네 대상에 한해 작성자 정책 검사(`_validate`, 모델용 안내)만 먼저 하고(인물·인물 절·용어는
Python 쪽 검증 없이 JS 저장소로 바로 넘긴다. 옛 Python 검증기는 2026-11-12 삭제), 승인은 `scripts/commulingo_suggestions.py`가
같은 MCP로 한다. 읽기와 쓰기 전 검증은 `commulingo/reads.py`가 MCP 조회로 한다(2026-10-05).
사건 큐레이터의 curation gap 기록은 MCP `gap_file`이 중복 판정과 함께 맡는다. 운영자 일괄 정리
스크립트(줄표·표기 정규화·국적 백필 등)는 삭제했다: 대량 작업은 frontend에서 직접 한다.

CommuLingo는 별개 서비스다. 저장소 호출은 frontend가 소유한 관리자 MCP
(`http://127.0.0.1:3100/mcp`, frontend `dev_docs/commulingo-admin-mcp.md`)를
`commulingo/mcp_client.py`로 호출한다(2026-10-05, `docker exec` RPC 대체).
`person_service.call_person_service`는 `person_get`/`term_get`과 `editorial_store`,
`pipeline/service.call`은 `editorial_pipeline`, `apply_person_spec`은 `people_upsert`를 쓴다.
토큰은 `COMMULINGO_MCP_TOKEN`(credstore 또는 env), 없으면 `~/.config/commulingo-mcp/leninbot.token`.
MCP 장애 시 쓰기는 실패하고(`RuntimeError`), 도구 거부는 기존과 같은
`<code|status>: <message>` 형식의 `ValueError`다. 배포 중 연결 거부는 짧게 재시도한다.
opt-in 통합 테스트는 `COMMULINGO_MCP_URL`로 격리된 frontend MCP를 가리킨다.

## Revision·필드·근거

get_person은 같은 DB 스냅샷의 revision·인물·절 요약·근거·보강 상태를 반환한다.
KG 참고 정보는 best effort다. 기존 인물 수정은 fields.expectedRevision,
section_save는 최상위 expected_revision이 필수다. 충돌한 revision을 자동 갱신하지 않는다.
신규 등록은 aliases·career·scenes로 초기 목록을 작성하며 aliasEdits·careerEdits·sceneEdits는 수정 전용이다.

모든 쓰기에 sources가 필요하고 사실 필드에는 필드별 evidence가 필요하다.
정확한 사실 필드·분량·검증 규칙은 frontend `person-editorial-contract.json`이 원본이다.
Python도 같은 파일을 읽으며 테스트에서는 `COMMULINGO_PERSON_CONTRACT`로 바꿀 수 있다.
미확정 fate는 빈 kind와 한영 유보 라벨을 사용한다.

용어 설명은 `blurb`(무엇인지 말하는 한 문장)와 `definition`(그 뒤의 요약, blurb 문장을 되풀이하지 않음)
두 칸이다(frontend 마이그레이션 390, 2026-11-29). 전체 설명은 blurb + ' ' + definition이며, leninbot에서
둘을 잇고 blurb를 검사하는 곳은 `commulingo/term_text.py` 하나다(frontend `term-blurb.js`·`event-blurb.js`
`blurbProblem`의 거울). blurb는 한 줄·한 문장·의문문 아님·한국어 100자/영어 220자, 두 언어 모두 또는 둘 다 비움이고,
400/900자 상한은 둘을 합친 길이에 적용된다. 저장소는 blurb 없이 definition에 전체가 든 용어도 받지만,
leninbot 작성자(직접 도구 `_run_edit`, 파이프라인 editor)는 설명을 쓰거나 고칠 때 blurb를 남기고
definition에 blurb 문장을 되풀이하지 않아야 하며, 제출 전에 `term_description_problem`으로 이를 검사한다.
신규 용어 도구는 blurb를 필수로 받는다. blurb를 보내는 수정에는 definition 근거가 필요 없다(저장소와 같음).
KG 요약·Jev 용어 분류·검토 위험(대규모 축약)은 합친 설명을 본다.
파이프라인 editor의 `prose_budgets`도 합친 상한을 나눈다: definition 몫은 상한에서 저장된 blurb 길이(없으면 blurb 상한)와
이음 공백을 뺀 값이고, blurb는 자기 상한(100/220)을 받는다.

인물 도구의 evidence·expectedRevision·reviewFlags는 fields 안에, citations는 최상위에 둔다.
절 저장은 evidence·expected_revision을 최상위로 받는다. evidence.source_id의 S1은 citations[0],
S2는 citations[1]이다. Python은 이를 원래 출처 문자열로 변환하며 source와 충돌하면 거절한다.
evidence.source를 직접 쓰면 설명을 포함한 citations 항목 전체와 일치해야 한다.
이 요청별 S 라벨은 파이프라인의 불변 원문 문단 P 라벨과 별개다.

RPC 전 진단은 누락 근거·출처 불일치·변경하지 않은 필드의 근거를 함께 알려준다.
근거를 추론해 채우거나 revision을 갱신하지 않으며 JS 저장소의 최종 검증도 적용한다.
근거와 검토 checks에 수집 할당량은 없다. 각 항목의 원문·필드 지지 여부는 계속 검증한다.

## 자동 Editor의 작성 API

자동 Editor는 직접 저장 도구와 별개로 세션 전용 typed API를 사용한다.
`fields.<field>`에 실제 값을, `evidence.<field>`에 원문 문단을 인용하는 근거 목록을 받는다.
작은 초안은 한 번에 제출하고, 부분 수정은 바꿀 값이나 근거만 보낸다. 생략한 부분은 보존한다. 과제별 판단은 ID로 연결하고,
무편집 종료는 별도 도구로 받는다. 상세 형식은 [필드 단위 작성 API](commulingo_pipeline.md#필드-단위-작성-api와-체크포인트)를 따른다.
`author_draft.py`가 이를 기존 저장 계약으로 변환하므로 아래 직접 도구의 호출 형식,
frontend RPC·revision·독립 검토·원자적 공개 검증은 유지한다.

인물 상세 절의 직접 저장 도구는 신규 등록에서 slug를 받지 않는다. Python API 경계가
`commulingo_section_slug` 경량 원샷 호출로 한영 제목·본문에서 주제 slug를 생성한 뒤
공통 저장 서비스에 전달한다. 기존 절 수정은 `slug`를 지정하며 자동 생성하지 않는다.
정렬 키도 작성자가 인코딩하지 않는다. `start_year`(필수, 시기 없음은 null)와 `start_month`를
받아 서버가 `sortOrder`=YYYYMM을 만들고, null이면 신규는 마지막 절 뒤에 붙이고 수정은 위치를 유지한다.
모델 출력은 ASCII kebab 형식으로 접은 뒤 형식·인물 ID·기존 절 충돌을 검증한다. 호출 실패나
부적합한 결과는 영문 제목에서 결정적 slug(최대 48자, 충돌 시 `-2` 접미)로 대체하며, 저장을
막는 것은 기존 절과 같은 제목(`_dedup_key` 기준)뿐이다.

## 직접 도구의 제안과 검토

직접 편집 경로의 direct_apply=true도 출처 충돌·동일인 불명·삭제·대규모 축약은 pending으로 끝난다.
false이면 모든 인물 쓰기가 pending이다. pending은 정상 종료이며 실패로 재시도하지 않는다.
수동 제안 approve는 note와 최초 revision 검사가 필요하다. 버전 없는 과거 제안은 최신 조사로 다시 제출한다.
confidence만으로 승인하지 않는다.

`agents/commulingo_reviewer.py`는 작성자 문맥을 물려받지 않는 전용 AgentSpec이다.
검토자는 조사와 내부 `commulingo_review_decision`만 사용하며 저장·승인 API를 직접 호출하지 않는다.
이 도구는 소유자와 commulingo_reviewer 호출자만 허용한다.
검토 세션마다 `decision_tool(proposal)`이 현재 source_refs의 S1… ID와 원래 citation 문자열을
schema enum으로 제공한다. 잘못된 ID는 유효 선택지를 알려주고 거절하며 대체하지 않는다.
파이프라인 검토 문맥 도구는 현재 대상의 실제 필드 목록을 enum과 설명에 제시하고,
required_corrections는 현재 제안에 있는 /fields/... 경로를 안내한다.
원문 캐시 도구의 `{}`/`passages: []` 목록 조회는 유지한다. source_id와 passages를 함께
제출하거나 없는 ID/라벨을 보내면 `ToolRejection`과 유효 선택지를 반환한다. 잘못된 라벨을
source_id로 자동 대체하지 않는다. 기존 passage·독립 근거·인용 지지·revision 검증은 유지한다.
자동 editor 검토는 frontend 파이프라인이 일꾼(`commulingo_review`)에 맡겨 수행한다.

검토 checks는 citation_id(S1=source_refs[0]), 직접 조회한 P 문단 라벨, finding을 담는다.
check당 1~8개 라벨을 실제 citation/source/quote/finding으로 변환한다.
미등록 라벨은 해당 check의 수정 요청으로 반환하며 조용히 삭제하지 않는다.
작성자가 제공한 인용이나 검색 요약만으로 승인하지 않는다. 핵심 변경 사실과 검토 위험의 해소가 필요하다.
모든 출처를 하나씩 열거나 위키백과 밖 출처를 의무적으로 추가하지는 않는다.
자료 접근 불가·미해결 동일인은 내부 보류한다.

Telegram 수동 명령은 `/commulingo_review list|show|approve|reject`이며 승인·반려에 사유가 필요하다
(MCP `suggestions_list`·`editorial_store review`). 자동 검토 요청·재알림은 보내지 않는다.
기존 pending 제안의 수정·대체는 frontend 파이프라인의 원자적 공개(`editorial-pipeline-service.js` publish)를 따른다.

## 보강 상태와 분류

직접 도구의 no_edit는 주제별 reason/status/sources를 기록한다.
complete/not_applicable은 180일, sources_unavailable은 90일 후 재검토하며 새 근거가 주제를 다시 열 수 있다.
no_edit와 pending_review는 별도로 집계한다. 자동 과제 선정은 파이프라인 planner가 담당한다.
gap 요청의 처리는 frontend 파이프라인 planner가 맡는다.

국가 코드의 원본은 frontend `modern-country-codes.json`과 역사·지역 코드 집합이다.
Python 허용 목록과 국기·지도 등록을 함께 검증한다. 출신 배경은 출생지나 활동지가 아니라
문헌의 민족·가계·자기인식으로 판단하며 혼합 배경은 한영 라벨과 근거에 명시한다.
Jev의 그룹·관직·국가·출신·사망 유형·용어 분류 기준은 [Jev 연동](jev_system_one_adoption.md#분류-기준과-감사)에 모은다.

인물 일괄 등록·수정은 `apply_person_spec`(MCP `people_upsert`)이 배치 전체를 한 트랜잭션으로 검증·반영한다.

## 배포와 검증

frontend의 호스트 마운트 변경은 운영 변경이다. 공통 저장 계약 변경 시 Python과 frontend의 schema를 함께 맞춘다.
Python을 장기 import하는 서비스는 재시작이 필요하고 스케줄 프로세스는 다음 실행부터 새 코드를 읽는다.
롤백 때도 기존 근거·보강 상태·검토·대기열 테이블은 보존한다.

`tests/test_commulingo_evidence_diagnostics.py`는 DB 없이 제출 진단을 검사한다.
`scripts/smoke_commulingo_maintainer.py`는 현재 공통 작성·저장 계약을 검사한다.
`tests/test_commulingo_mcp_client.py`·`test_commulingo_mcp_writes.py`는 MCP 요청 변환과 작성기 경로를,
`tests/test_commulingo_person_rpc.py`의 실제 저장·충돌·승인 검사는 격리된 frontend MCP(`COMMULINGO_MCP_URL`)에서만 실행한다.
frontend `test-commulingo-editorial-db.js`는 근거·검토·롤백·상태 전이를 검사한다.
