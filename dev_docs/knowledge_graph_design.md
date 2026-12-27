# Knowledge Graph Design

최종 확인 기준: 2026-10-05 코드 트리. 운영 재대조·재시작 여부는 별도 검증한다.

Cyber-Lenin's knowledge graph is the **hub across the project's knowledge stores**: CommuLingo people/terms/events, published research and archival documents, and news/analysis facts written by agents all live in one Neo4j graph. Every mirrored node carries stable external ids, so the same real-world entity converges on one node regardless of which store or agent mentioned it first. The public runtime talks through `kg_runtime/`; Graphiti/Neo4j implementation details live under `graph_memory/`.

## Ownership Boundary

| Layer | Modules | Responsibility |
|---|---|---|
| Runtime facade | `kg_runtime/service_runtime.py` | singleton lifecycle, dedicated event loop, retry/cooldown, health checks |
| Identity | `kg_runtime/identity.py` | alias-key normalization, deterministic entity resolution, identity upsert, node merge, in-process `AliasIndex` |
| Runtime operations | `kg_runtime/search.py`, `writes.py`, `admin.py`, `scout_ingest.py`, `recall.py`, `doc_extract.py`, `metrics.py` | search/entity view/hydration, structured writes, admin, scout episode ingest, entity-gated recall, document extraction, health metrics |
| Sync jobs | `jobs/kg_sync.py`, `jobs/kg_sync_commulingo.py`, `jobs/kg_sync_documents.py` | nightly mirrors with `kg_sync_state` watermarks |
| Graph implementation | `graph_memory/service.py` | Graphiti initialization, Neo4j access, episode ingestion, hybrid search, post-episode cross-group merge |
| Schema | `graph_memory/entities.py`, `edges.py`, `config.py`, `conformance.py`, `structured_writer.py` | entity/edge models, type mapping, sync-only subsets, deterministic structured writes, integrity checks |
| Tool surface | `runtime_tools/registry.py` (`knowledge_graph_search`), `self_runtime/tools.py` (`write_kg_structured`, `retract_kg_fact`) | agent-facing read/write |

New code should import from `kg_runtime/*` unless it is changing the KG implementation itself.

## Runtime Model

Graphiti/Neo4j objects are sensitive to event-loop ownership. `kg_runtime/service_runtime.py` creates one persistent KG event loop thread and runs KG async operations on that loop:

- `get_kg_service()` lazily initializes `GraphMemoryService`
- `run_kg_task()` runs one async callable on the KG loop and blocks for the result
- `submit_kg_task()` submits work and returns a `Future`
- `collect_kg_futures()` waits for multiple submitted tasks
- transient connection failures mark the singleton unhealthy and apply a 120-second retry cooldown

`NAME_NORMALIZATION` (abbreviation → canonical, `graph_memory/config.py`) is applied to episode bodies and structured fact names by `graphiti_patches.normalize_entity_names_in_text`; since 2026-09-04 a short Latin key (≤4 letters: us, un, who, imf …) only expands when written in capitals — case-insensitive matching had produced "Kim Jong United Nations" and "telling an employee World Health Organization asked".

`graph_memory/service.py` uses the models registered in `config/llm_call_sites.json` (`kg_extraction_main`, `kg_extraction_small`, `kg_embedding`; see `dev_docs/llm_call_registry.md`). Embedding calls go through a bounded retry wrapper for transient `429`/`503` (`KG_EMBED_RETRY_DELAYS`, default `5,15,45`) and a client-side pacer (`KG_EMBED_MAX_RPS`, default 2 req/s, `0` disables). The structured writer pre-embeds nodes and facts in batches of 50 (`_embed_in_batches`) so a 200-fact sync batch costs a handful of embedding requests, not hundreds. KG uses the proxy-owned shared `GEMINI_API_KEY`. Hermetic smoke: `scripts/smoke_kg_embed_limiter.py`.

Direct Cypher (no Graphiti) goes through `kg_runtime.search._get_neo4j_sync_driver()`; `NEO4J_PASSWORD` comes from `secrets_loader.get_secret` (systemd credential), so ad-hoc runs export it from `/run/credentials/<unit>/neo4j_password`.

API startup eagerly initializes KG in a background thread and starts a periodic health check, but callers must still tolerate `get_kg_service()` returning `None`.

Robustness rules (2026-07-17):

- `GraphMemoryService.initialize()` runs entirely inside its async init lock and only publishes `_graphiti` after `build_indices_and_constraints()` (and `ensure_identity_indexes()`) succeed; on failure the Neo4j driver is closed before re-raising.
- `reset_kg_service()` does not stop the KG event loop; only the service singleton is discarded.
- Transient-error keyword lists contain no bare module names.

## Identity Layer (2026-09-03)

Individually reviewed homonyms live in `config/kg_identity_review.json`: each entry records
the original name/type, stable target UUID, source IDs, decision and source-link evidence.
`kg_runtime.identity_review` applies only these exact normalized name/type pairs when no
external ID is supplied; external IDs always retain priority. Missing or retyped reviewed
targets fail closed. This also prevents known Person/Role misclassifications of the
Cyber-Lenin system and the self-employed collective from recreating duplicate nodes.
Free-text post-episode merges use the same reviewed decisions.

`scripts/apply_kg_identity_review.py` is read-only by default. After a KG backup, `--execute`
applies pending decisions in one transaction, checks every transferred relation's properties,
preserves source IDs and old names as aliases, and re-embeds renamed names. `reviewed_name`
keeps the chosen display name during subsequent source-profile refreshes. Event and glossary
records that have separate source-owned links retain those roles with explicit names; the
same historical subject alone is not a reason to erase its source-record separation.
The review registry is loaded per process; long-running consumers need a restart to load
changed rules. The graph names and refreshed embeddings are immediately persistent.

Every Entity may carry `external_ids`, `aliases`, `alias_keys`, `name_ko`, `name_en`, `alias_text` (field-level detail in `knowledge_graph_schema.md` §1.1). They ride on `EntityNode.attributes`; graphiti saves attributes with `SET n = $entity_data` and the patched record loader (`graph_memory/graphiti_patches.py`) keeps unknown properties, so they survive graphiti re-saves. **Any graphiti upgrade must re-verify this round-trip.**

`kg_runtime.identity.resolve_entity_{sync,async}` is the single resolver for the structured writer and the sync jobs:

1. `external_id ∈ n.external_ids` — definitive, label ignored
2. normalized **strong** key (`normalize_alias_key`: NFKC, lowercase, punctuation/hyphens → space, `NAME_NORMALIZATION` as the final map) ∈ `alias_keys`, or exact/lowercase name — any `group_id`, **same label required**; a different-label hit is logged (`label_conflict`) and not reused
3. **weak** key (`weak_keys`: surname-like single-token aliases, `is_weak_alias`) — only when exactly one same-label node carries it; the incoming entity's own weak aliases are never used for lookup. Added after the first mirror run merged 40 namesake pairs (Fidel/Raúl Castro) through surname aliases.
4. `KG_RESOLVE_EMBEDDING_NN=1` (default off): name-embedding nearest neighbour on `entity_name_embedding`, cosine ≥ `KG_RESOLVE_EMBEDDING_NN_THRESHOLD` (0.92), same label

A side with an external id adopts an agent-made node (no external ids) only when that node's own name key is among the incoming name/alias keys; a match through the agent node's aliases alone creates a new node instead (2026-10-06: the CommuLingo term 미국 민주당 had been stacked onto the agent node 더불어민주당 through a shared alias). Within one write batch, source-owned sides (with an external id) are resolved first and every resolved or created node registers its name key (trusted sides: all strong keys); an untrusted side whose name key points at exactly one such label-compatible node reuses it before the database lookup. The database cannot see nodes assigned earlier in the same batch, so a document sync used to create a CommuLingo-linked node and an LLM node of the same name in the same microsecond (예쯔, 헬무트 클로츠, 아르툠 베숄리, 2026-10/11). When several label-compatible nodes share the name/key, exactly one source-owned node of the requested label wins; otherwise the hit stays `ambiguous`. Before 2026-11-07 every such tie created another node (헬무트 클로츠 ×3), and an agent node '레닌' carrying the alias '블라디미르 레닌' sent archival Lenin facts to a new '블라디미르 레닌' node. `upsert_identity_*` unions ids/aliases into an existing node (and fills an empty summary); `merge_entity_nodes_*` is the one merge implementation (edges moved with UUID/provenance/validity preserved, MENTIONS moved, summary filled, identity unioned, duplicate DETACH DELETEd) — `skills/kg-maintenance/scripts/merge_entities.py` and `kg_runtime.admin.kg_merge_entities` delegate to it. After every free-text episode, `post_episode_merge` folds new nodes into same-label nodes that share an alias key across groups (graphiti only searches resolution candidates inside the episode's own `group_id`, which is how one entity became five nodes).

**Trusted vs untrusted sides (2026-09-04).** A fact side is *trusted* only when it carries an `external_id` (CommuLingo rows, document manifest entries, Document nodes). An untrusted side — every LLM-extracted document fact, every agent `write_kg_structured` triple — is resolved **by name only** (its aliases are not lookup keys), may **never change an existing node's identity** (no alias/name_ko/name_en/summary union), and when it creates a new node its aliases pass `filter_untrusted_aliases` (no generic nouns, nothing another node already owns as name or strong key, no single-token Korean alias of ≤2 chars or Latin of ≤3). Why: on 2026-09-03 the first document extraction resolved a Soviet subject onto `United States` through an overlapping LLM alias and then unioned everything into it — the node ended up with 60 aliases (소련, 중국, 프랑스, 스탈린, CIA, 연준 …), every later '소련' mention attached to it, and the recall block answered "소련은 왜 무너졌지?" with tariff facts. `skills/kg-maintenance/scripts/repair_alias_pollution.py` (dry-run by default) strips the poisoned aliases, deletes every `doc_ref` edge and orphaned `documents`-group node, and repairs fact text mangled by the abbreviation map; `python -m jobs.kg_sync --source documents --full --force` then rebuilds the document layer under the new rules.

**Label compatibility.** `Person` and `Document` are strict labels (`identity.STRICT_LABELS`): a name/alias hit on a non-person node is reused whatever the extractor's type (a country typed Location, a treaty typed Policy, a non-document work typed Asset, a company typed Asset). Strict same-label matching gave the 2026-09-04 re-sync 160 `label_conflict` twins; `skills/kg-maintenance/scripts/merge_label_twins.py` (dry-run by default, multi-pass, explicit `EXCLUDE` pairs for abbreviation collisions such as WTO = Warsaw Treaty Organization) folded 318 of them into their canonical nodes (survivor: external id > Document > degree > age).

`GENERIC_ENTITY_NAMES` also blocks the common nouns that run handed out as aliases (정권, 노조, 회사, 선언, 음모, 여당, 대통령, http …). `BROAD_ENTITY_KEYS` (사회주의, 노동계급, 에너지, 전환, 비상, 하니 …) are real, searchable nodes that `AliasIndex.match(broad=False)` skips for recall and document mentions — a chat about 에너지 전환 정책 is not about the 정의당 faction 전환.

`AliasIndex` caches `alias_key → [(uuid, name, labels)]` in-process (one Cypher, 10-minute TTL); weak keys are indexed only when they point at exactly one entity ("레닌" yes, "카스트로" no). `match(text)` finds entities named in free text without any embedding call: Korean keys (≥2 chars) match as substrings because particles attach to names, Latin keys (≥4 chars) as whole tokens, longest match wins.

`group_id` is a domain tag on episodes and edges; entity resolution ignores it. Sync entities use `commulingo` / `documents` (`config.SYNC_GROUP_IDS`), which are **not** in the `write_kg_structured` enum.

**Alias matching rules** (`AliasIndex.match`, used by search auto-mode, document mentions and recall): Latin keys match as whole tokens (≥4 chars, or a full multi-word phrase); Korean keys must start a word and may only be followed by a particle/copula or the word end (`_KO_PARTICLES`) — so `우리가`/`리델리가` do not hit 리가, `선언했다` does not hit the weak alias 선언 of 공산당 선언, and `스탈린주의` does not hit 스탈린. Keys in `GENERIC_ENTITY_NAMES` are never indexed. Before 2026-09-03 Korean keys were plain substrings, and the web-chat recall block injected Riga into fantasy-worldbuilding chats.

## Schema Summary

Primary entity types: `Person`, `Organization`, `Location`, `Asset`, `Incident`, `Policy`, `Campaign`, `Concept`, `Role`, `Industry`, plus the sync-only `Document`.

Primary relation predicates: `Affiliation`, `PersonalRelation`, `OrgRelation`, `Funding`, `AssetTransfer`, `ThreatAction`, `Involvement`, `Presence`, `PolicyEffect`, `Participation`, `Statement`, `Causation`, plus the sync-only `Reference` (`reference_type` = about / mentions / collection / related_term / parent_term / person_term / event_term).

The edge compatibility map lives in `graph_memory/config.py` as `EDGE_TYPE_MAP` (unchanged, handed to the graphiti extractor). `Reference` pairs live separately in `REFERENCE_EDGE_PAIRS` / `sync_predicate_allowed()`. `SYNC_ONLY_ENTITY_TYPES` / `SYNC_ONLY_PREDICATES` are removed from the extractor schema (`service.EXTRACTION_ENTITY_TYPES` / `EXTRACTION_EDGE_TYPES`) and from `validate_fact` unless `allow_sync_predicates=True`. The conformance gate knows the same rule.

See `knowledge_graph_schema.md` for field-level schema details and the mirror mapping table.

## Write Paths

- **`write_kg_structured`** (agents): deterministic typed triples. Entities are resolved through the identity layer, so a fact about "Nikita Khrushchev" attaches to the CommuLingo node "니키타 흐루쇼프" via its `name_en` alias. Per-fact `attributes` (dict) are stored on the edge; both validity endpoints are validated, with `valid_at < invalid_at` when both exist. For agent writes the tool enables `cross_script_guard`: a new Person/Organization/Location whose name embedding is within `KG_CROSS_SCRIPT_TWIN_THRESHOLD` (0.80) of a same-label node in the other script (Hangul ↔ Latin) is rejected with that node's name, unless the fact sets `confirm_new_entities: true`; naming standard and rationale in `knowledge_graph_schema.md` §1.2. Entity merges add the duplicate's name as both `toLower` and `normalize_alias_key` keys, so a merged `Lee Jae-myung` resolves later. A predicate rejected for its pair but allowed in the reverse direction is reported with a swap hint, so agents flip subject/object instead of falling back to a wildcard (`Causation`). The tool result carries `result_metadata` `write_status`/`facts_written`/`facts_rejected`; audit `result_status=ok` also covers `partial_success`, so measure rejections from that metadata. Sync-only identity hints (`subject_external_id`, `subject_aliases`, `subject_summary`, `subject_name_ko/en`, and the `object_*` twins — `IDENTITY_FACT_FIELDS`) are honoured by `write_structured_facts` but not exposed in the tool schema.
- **Sync jobs** (`python -m jobs.kg_sync --source commulingo,documents [--full] [--documents-limit N] [--commulingo-limit N] [--dry-run]`): deterministic, no LLM for CommuLingo; every edge carries `attributes.sync_key`, re-runs are idempotent, changed facts expire the old edge and write a new one, the complete deterministic source is reconciled on every nightly pass, including vanished rows. Only differing relations are written; `--full` remains compatible and does not force LLM extraction. `kg_sync_state` (Postgres) holds the per-source watermark. Runs nightly at 04:00 KST via `systemd/leninbot-kg-sync.timer`.
  - CommuLingo → Person/Role/Concept/Incident/Location with Korean canonical names, `name_en`/cyrillic/curated aliases, curated summaries (a Concept's is its period + blurb + definition, joined by `commulingo/term_text.py`: since frontend migration 390 the first sentence lives in the blurb); `commulingo_id_redirects` merge or alias the old id. Every run loads the complete deterministic source; `updated_at` and revisions remain diagnostic inputs. Source-owned profiles and aliases refresh independently of relation changes.
  - Documents → `Document` nodes for public research documents, the archival documents (frontend DB `commulingo_docs` since 2026-10-08, read through the admin MCP `docs_list`/`doc_get`; each manifest entry's curated people/terms/events slugs become `Reference(about)` edges to the `commulingo:*` nodes — the archival ↔ CommuLingo hub link) and autonomous `synthesis` notes; `Reference(mentions)` for alias-index hits in title/description/opening text. With `KG_DOC_EXTRACT_LLM=1` the registry site `kg_document_extraction` (gpt-6-luna since 2026-10-14, gemini-3.5-flash-lite before; structured JSON) adds ≤15 agent-schema facts per document with `attributes.doc_ref` provenance. Since 2026-10-14 the call sends a JSON Schema (`_fact_response_schema()`: fact fields, entity-type and predicate enums) as structured output, so the reply is always parseable and unknown predicates or missing fields no longer occur; subject/object pair rules are not expressible there and stay in `validate_fact`. The prompt's pair-rule lines are rendered from `graph_memory.config.EDGE_TYPE_MAP` (`_predicate_rules()`), the same table `validate_fact` enforces; the earlier hand-written summary said `PolicyEffect: Policy→any`, `Presence: any→Location` and `Involvement: subject→Incident`, so facts such as Policy→Incident were extracted and then dropped (2026-10-14). Fact counts per document vary widely between identical calls (nkvd-operational-orders: 8, then 2 with the same prompt), so compare prompt variants over repeated runs, not one. The call retries once after a transient provider error (429/503/transport), JSON is still parsed with `strict=False` (raw newlines inside strings), and `jobs/kg_sync_documents` retries every document that raised once more after the pass (`FAILED_RETRY_PAUSE_S`, 60 s) so a transient failure does not wait a day while the hourly healthcheck alerts (2026-10-13: `archival:lenin-self-determination` failed on a raw control character, `archival:stalin-eisenstein-1947` on a 503). LLM extraction is gated by `content_sha256`. For archival documents it hashes the extracted text without the editorial `<aside class="doc-editorial">` boxes (해제/Introduction with its folded 번역·편집 정보, one per article in collections), and those boxes are also left out of the extraction input: they are our notes, not the source. Before 2026-10-17 it hashed the raw HTML, so the 2026-10-16 re-render of every 해제 box queued all 182 archival documents. The switch was migrated in place: 161 Document nodes whose last-extracted revision (found by raw-HTML hash in `commulingo_doc_revisions`) had the same text as now got the new hash without re-extraction; 7 with real body edits re-extract. `metadata_sha256` independently tracks title, description, aliases and curated links. Metadata repair does not rerun the LLM or discard existing LLM assertions. Before LLM extraction, registry site `kg_document_genre` (Jev noul over today's date, registration date, title, kind, source, description and the first 2,500 characters; `thresholds.fiction` 0.8) decides whether the document is fiction (story, novel or novel excerpt, fable or play; judged by narrative form, with today's date and the document's registration date in the state so unfamiliar recent events are not taken for invention — the first backfill without them called 13 real 2026 market/war reports fiction). Fiction gets its Document node and deterministic links but no LLM facts. Because re-extraction expires the previous version, the earlier LLM facts of a document later judged fiction expire with it. The judgement is stored as `fiction` / `fiction_probability` / `genre_checked_at` on the Document node, and an unavailable judgement extracts as before. Added 2026-11-07 after the research stories 기울기 — 루멘에 관한 이야기 and 각자의 방, 하나의 집 had put invented people (로잔 엘레나 바스케스, 최수빈) and a 2028 paper into the graph; their 22 LLM relations and 2 agent relations about 최수빈 were expired (`retracted_by=kg-audit-2026-11-07`). A backfill the same day judged 445 research and archival documents (`data/kg_backups/genre_judged_20261107.json`): seven archival literary works (베숄리 「불의 강」, 말리시킨 「다이르의 함락」, 멘진스키 「전주곡」, 필냐크 『볼가는 카스피해로 흐른다』·『마호가니』, 예쯔 「길잡이」, muined 『매한가지』) lost their 72 LLM relations; diaries, memoirs and poems such as 바벨 『1920년 기병대 일기』 and 데먄 베드니 「배웅」 (p 0.52) stayed. LLM facts whose subject or object is a generic name (`kg_runtime.identity.GENERIC_ENTITY_NAMES`: common nouns such as 국가/개인/경찰/청년/주주, and schema labels such as Organization/Concept) are dropped and the prompt forbids them — the first run (2026-09-03) created 20+ such nodes because the `Concept` type plus `Statement/Causation: any→any` invited "국가 —Causation→ 계급 적대"-style facts; the mention edge that every LLM entity receives then turned them into nodes.
  - The hourly coverage check (`kg_runtime/metrics.py` `source_coverage_metrics`) compares hashes and metadata only, so it calls `load_records(bodies=False)`: an archival body whose `bodySha256` in `docs_list` matches `data/kg_archival_text_sha.json` is not fetched again (2026-12-27; before, all 424 bodies were read every hour). The nightly sync reads every body and refreshes that file; a missing or stale file only costs the `doc_get` calls.
- **Publish hook**: `publishing/research_store.py` schedules a coalescing daemon worker after upsert/status changes. The worker re-reads the current publication status under the same per-document lock as nightly sync. Private/deleted documents are withdrawn; republication restores only the last withdrawn versions. A process crash is recovered by the nightly job. Search also checks current PostgreSQL publication status, so hook delay does not expose private research records.
- **News job** (`python -m jobs.news_kg [--dry-run] [--max-stories N]`, `systemd/leninbot-news-kg.timer` daily 07:30 KST): one Korean and one English news search per domain in `config/news_kg.json` (국제정세·전쟁, 경제·시장, 한국 국내, 노동·사회운동; web gateway `topic=news`, `time_range=day`, ≤8 searches; press-release wires in `exclude_domains` so an organisation's own release cannot count as corroboration). Registry site `news_kg_select` groups same-event candidates and picks ≤6 stories with a group from the five agent groups and ≤2 articles from different outlets; titles written in the last 3 days are passed as "already covered". Full text comes from `fetch_url_content_async` (free paths first, ≤12 fetches); a story with no fetched article is skipped, never extracted from snippets. `news_kg_extraction` returns ≤8 agent-schema facts per story whose `valid_at` is the event date, each with an article number that sets `attributes.source_url`; `news_outlet`, `news_published` (ISO) and `story_key` are stored beside it. Both prompts carry today's KST date and weekday and each article's publication date as ISO (an unknown one is anchored to the past-day search), and relative dates resolve from that article's publication date (Published line, else the registration date printed in the text, else today); there is no date heuristic beyond the YYYY-MM-DD format — a 2026-10-06 dry run on gemini low turned "지난달 30일" into 2025-09-30, and the fix was the model (DeepSeek V4.1 Flash, thinking off) and the date context, not a check. Facts the schema rejects (typically a reversed direction such as Incident→Organization `Involvement`) and facts the writer rejects (typically a cross-script duplicate name such as 키이우 beside `Kyiv`) each get one LLM repair round on the same registry site, with the rejection reasons as input, and are written again; no rule-based rewriting. The first production run (2026-10-06, before the repair round) wrote 5 of 21 facts for this reason; the second wrote 38 of 38 (25 after repair). The prompt also fixes one Incident name per story (that run split a Kyiv strike into two Incident nodes) and countries as Organization under the English name (it attached facts to a stray `한국` Location instead of `South Korea`). Writes go through `add_kg_structured(agent="news", cross_script_guard=True)` with tier `corroborated` when two outlets were fetched, else `single`; search labels these facts `news` via the episode source `agent_structured_write (news)`. Facts carry no `sync_key`, so `retract_kg_fact` can expire a wrong news fact; reprocessing is prevented by the Postgres table `kg_news_items` (normalized URL hash, status `written`/`rejected`/`no_facts`/`fetch_failed`; rejections that survive the repair round are recorded and do not retry, and only a run where they outnumber written facts fails (systemic schema/prompt drift); infrastructure write failures are not recorded and retry next run). Failures notify Telegram with `--notify-on-error`; successful runs stay silent.
- **Repeated claims** (agent `write_kg_structured` and the news job, `dedupe_claims=True`): before writing, every fact whose two endpoints already exist is paired with the active relations of the same predicate between them (newest 6 per fact, ≤40 pairs, one request); registry site `kg_claim_dedupe` (Jev noul, `thresholds.same` 0.9) judges whether it restates one. Restatements are not written and come back as `duplicate_facts` (`facts_duplicate`, also in the tool message); different dates, figures, later developments and corrections are new claims. Unavailable judgement writes everything. Within one batch, a fact with the same endpoints, predicate, text (case and spacing folded) and `valid_at` as an earlier one is dropped without a judgement, and other facts sharing endpoints and predicate are judged against the earlier batch fact; such entries carry `duplicate_of_index` and `existing_edge: null`. Pairs beyond 40 are written unchecked and logged as a warning. The Neo4j read of existing relations closes its session before the judgement request (2026-11-12). A news story whose facts were all already stored is recorded as `duplicate` in `kg_news_items` and counts as covered. Document facts (sync keys, per-document provenance) are not deduplicated. Added 2026-11-07: Kevin Warsh —Affiliation→ Federal Reserve had 9 active relations. Earlier duplicates were left as they were.
- **Forecasts and plans**: `FUTURE_GUIDELINE` (document and news extraction prompts, `write_kg_structured` `valid_at` description) asks for the announcement date as `valid_at` and the target date in the sentence. On 2026-11-07, 12 active agent/news facts dated in the future (gold targets for 2026-12-31, Hyundai Atlas production 2028, a meeting the next day) had `valid_at` moved to their news/record date, with the old value kept in `target_date`. There is no date check; this is a prompt rule.
- **Scout episodes**: `kg_runtime/scout_ingest.py` (free-text graphiti extraction, group classified by `scout_kg_classify`); episode names now carry `-t<task_id>`.
  Since 2026-09-19 a **fact filter** (`_filter_fact_lines`, registry `scout_kg_fact_filter`, Jev) judges each extracted line before
  the write: only lines that state a fact about the world (threshold `thresholds.keep`, default 0.8) are stored, at most 7, and a
  report that is all mailbox bookkeeping writes no episode. The group classifier then sees the kept facts, not the raw findings.
  When the judgement is unavailable every line is kept as before. Baseline: [Jev evaluation limits](jev_system_one_adoption.md#평가-근거와-한계).
- **`retract_kg_fact`** (analyst, general, Telegram orchestrator; risk class `write`, MCP-forbidden): expires one active fact by subject/predicate/object as search shows them (`kg_runtime.writes.retract_kg_fact`). Nothing is deleted: `expired_at`, `retracted_reason`, `retracted_by`, `retracted_task` are set and `include_expired=True` still shows it. Several matches return candidates with an 8-character `edge_id` for a second call; facts with a `sync_key` (CommuLingo/document mirror) are refused because the next sync restores them; the reason must be at least 15 characters. Added 2026-10-06 after an analyst could only add a correction beside a wrong live fact.
- `write_kg` (LLM extraction tool) stays deprecated.

Typical `group_id` values for agent writes: `geopolitics_conflict`, `diplomacy`, `economy`, `korea_domestic`, `agent_knowledge`. Do not create diary-specific or project-specific groups for ordinary facts.

## Read Paths

`knowledge_graph_search(query, num_results, entity=, mode=auto|entity|semantic, as_of=None, include_expired=False)`:

1. **Alias match first** (no embedding): the query is matched against `AliasIndex`. A query consisting only of one unambiguous entity name → **entity view**: the node (aliases, external id, summary) plus its 1-hop neighbourhood, latest non-superseded assertions (including historical tenures), bounded by `num_results` (1–20 entity/fact items combined). `entity=` forces this for a named entity; `mode=entity` without a hit returns no result.
2. Otherwise Graphiti hybrid search (BM25 + cosine, RRF) as before, with descriptors for up to two alias hits. Unrelated neighbourhood edges do not displace query-specific semantic matches. The cosine half runs on the Neo4j HNSW indexes `entity_name_embedding` / `edge_fact_embedding` (`graphiti_patches._patch_vector_search`, since 2026-11-07): the index returns the K nearest candidates (K = 20 × limit, 200–1000; Neo4j reports cosine as `(1+cos)/2`, so `min_score` is converted) and graphiti's filters apply to those. graphiti's own Neo4j path scored every node and relation with `vector.similarity.cosine`, which at 18k nodes / 57k relations took ~3 s of each semantic search; on six sample queries the index path took 0.5 s and kept 58 of 60 top-10 edges/nodes. Endpoint-anchored relation searches keep graphiti's exact scan. **Any graphiti upgrade must re-check that `search.py` still imports these two functions by name.**
3. Every edge is **hydrated** in one Cypher pass (`_hydrate_edges`): subject/object + labels, predicate, `valid_at`/`invalid_at`/`expired_at`, trust tier parsed from the episode name (both `[T:x]` and the sanitized `T-x` form — the pre-redesign parser only knew `T-`, so every structured-write edge showed `?`), and a source label (`commulingo`, `research:<slug>`, `scout`, `analyst`, `news`, …). Document references take precedence over generic sync namespaces; document kind, extraction method and original URL are rendered. Hydration failures drop unverified raw rows and mark the result degraded/error.
4. Output: `- [tier|expired] 주어 —Predicate→ 목적어: fact (valid 1953-01-01 → 1964-10-01; src: commulingo)` and `- 이름 [Person] (aka: …; id: commulingo:person:x): summary`.
5. Graphiti failures still fall back to the direct-Cypher text match (now including `alias_text`).

**Entity-gated recall** (`KG_ENTITY_GATED_RECALL=1`, default off): `kg_runtime.recall.entity_gated_kg_block(text, provider)` renders a `<knowledge-graph>` block (Markdown for non-Claude) for up to two entities named in a message/task — alias match (`broad=False`) + neighbourhood, zero LLM/embedding cost. Ended historical assertions remain eligible; superseded assertions are excluded. `Reference` edges (document mentions) never appear in the block and a hit with nothing else is skipped — before 2026-09-04 four of six recalled lines were "문서 X에 언급된다". Injected next to the experience block in `telegram/commands.py`, `telegram/tasks.py` and `services/web_chat.py`. The durable task worker queries both recall paths using the original commissioned task text; dependency/synthesis results are separate context and never replace that query. The same flag lets `commulingo_people get_person` append `kg_facts` (non-mirror facts attached to the person's node).

Tool exposure: `knowledge_graph_search` is available to analyst, diary, general, autonomous, the Telegram/web/A2A/MCP surfaces, and since 2026-09-03 to both CommuLingo curators and the writer surface (`WRITER_TOOLS`). Vector corpus search (`vector_search`) stays separate.

## Maintenance

Scripts:

- `scripts/check_kg_integrity.py [--smoke-query …] [--metrics] [--notify] [--record]` — hourly timer runs `--record` (2026-10-17): the result goes to `output/kg_health/state.json` (latest run, open failures keyed by component such as `sync.documents`, with the time each started) and `history.jsonl` (opened/resolved events), read through MCP `pipeline_status kg_sync` → `healthcheck` (`kg_runtime.health_state.summary`, `stale` after 2 h). Telegram gets one message only when a component stays failing for 3 days, once per continuous failure; hourly alerts were all wait-or-fix-one-document cases (30 days before the change: document extraction failures, cap backlog, rejected CommuLingo facts). `--notify` still sends any failure immediately for manual runs. Neo4j being unreachable is alerted separately by the Telegram bot's `system_monitor`; `--metrics` adds `kg_runtime.metrics.collect_kg_metrics()`
- `scripts/kg_weekly_report.py [--notify]` — Monday 09:30 KST timer, same Telegram channel as the integrity check
- `scripts/smoke_kg_sync.py` — live but isolated end-to-end check of the mirror (scratch namespace/group, cleaned up)
- `scripts/smoke_kg_search_modes.py [--out FILE]` — renders representative queries for before/after comparison
- `scripts/kg_backfill_summaries.py [--execute]` — fills empty summaries from the node's best facts (no LLM)
- Backfilled summaries exclude expired/invalidated and `Reference` edges, rank by trust then newest date,
  and carry `KG 관계 발췌:` plus `summary_source=kg_facts`, `summary_fact_uuids` and `summary_generated_at`.
  They are derived KG excerpts, not independently verified summaries. Source-owned and curated nodes
  are skipped, and writes recheck that the summary is still empty. Nodes without usable facts remain empty.
- Weekly reports distinguish no `RELATES_TO` relations from no connections of any kind;
  episode-linked nodes are retained rather than deleted as disposable orphans.
- Entity merges preserve every transferred relation's UUID, provenance, sync key and validity;
  equal predicates/neighbours do not justify dropping different claims or source versions.
  Relations directly between merged nodes are removed to avoid self-loops. Verify with
  `scripts/smoke_kg_merge_preservation.py` (Neo4j transaction always rolled back).
- `skills/kg-maintenance/scripts/merge_exact_name_dupes.py` / `merge_entities.py` — duplicate cleanup (now through `identity.merge_entity_nodes_sync`)
- `skills/kg-maintenance/scripts/backup_kg.py` / `restore_kg.py` — now carry every extra node property (`props`), so identity/Document props survive a restore; `scripts/backup_kg_to_r2.py` daily, **text-only since 2026-09-03** (with embeddings the archive reached 435 MB after the hub redesign and the Cloudflare REST upload failed with 413; the ~2026-09-02 archive was 147 MB). After a restore, run `skills/kg-maintenance/scripts/embed_missing_facts.py --execute` to regenerate both entity `name_embedding` and edge `fact_embedding` (Gemini `gemini-embedding-001`) before vector search is usable. `restore_kg.py` creates graphiti's uuid indexes before loading (without them an empty target scans per row and the 2026-10 KG never finished) and passes on distinct-key counts, since production carries a few parallel MENTIONS edges. `scripts/restore_kg_drill.py` restores the newest R2 archive into a throwaway Neo4j weekly on the standby (see `standby_operations.md`) —
- `scripts/kg_enricher.py`, `scripts/ingest_reports_to_kg.py` — dormant
- `mcp_gateway.tools`: `kg_integrity_check` (inspect) and `kg_maintenance_run` (operator, `execute=true` + `confirm=APPLY_KG_MAINTENANCE`)

Feature flags (all default off; see `.env.example`): `KG_ENTITY_GATED_RECALL`, `KG_DOC_EXTRACT_LLM`, `KG_RESOLVE_EMBEDDING_NN`.

Operational rules:

- MCP `inspect` may check KG integrity but must not mutate KG.
- KG connection failures should degrade features, not crash Telegram/API.
- Ad-hoc processes: the Postgres write guard covers `kg_sync_state` (needs `LENINBOT_ALLOW_WRITE=1` or a systemd unit); Neo4j writes are not guarded — back up first (`scripts/backup_kg_to_r2.py`) and prefer `--dry-run`.
- If `check_kg_integrity.py --smoke-query` reports degraded search with `429 RESOURCE_EXHAUSTED`, rerun after a short wait; repeated failures usually mean Gemini embedding quota pressure.
- Semantic probe alerts include the first line of the search failure (for example, an embedding proxy `502 upstream unreachable: ConnectError`). Check `leninbot-llm-proxy.service` logs and upstream connectivity before treating a fallback result as missing KG data. The full search preview remains in the integrity journal.
- Any schema expansion must update entity/edge models, `EDGE_TYPE_MAP` or `REFERENCE_EDGE_PAIRS`, write-tool descriptions, `knowledge_graph_schema.md` and this document (`scripts/smoke_kg_schema_docs.py` guards drift).
- Tests: `tests/test_kg_identity.py`, `test_kg_sync_mapping.py`, `test_kg_search_format.py`, `test_kg_doc_extract.py` (hermetic, `scripts/run_unit_tests.sh kg_`).

## Derived source provenance and recall

Scout-generated findings are ingested as `internal_report`, with task reference
and report-cited URLs (not independently verified at ingestion). Existing scout
episodes are preserved: search recognizes their `scout-patrol-` episode names,
including trust-tier prefixes, and labels them internal scout reports even when
the old source description says news. KG copies and the original internal report
are not independent corroboration. No stored episode is rewritten by this change.

Entity-gated automatic recall excludes superseded (`expired_at`) relations. Ended historical relations remain eligible with validity labels; explicit `as_of` restricts the valid-time interval. Node summaries and edges are stored knowledge, not
a guarantee of current truth; unknown source/time metadata is not inferred.

Experience recall preserves existing row ID, source type, creation time and period
from `experiential_memory`. Similarity denotes relevance, not confidence. Old
entries remain usable as attributed model-derived recollections; no migration,
re-embedding, quarantine or new extraction call is introduced.

Experience recall states its interpretation caveat once per block, rather than
repeating it in every memory record. Available source/date/reference fields stay
attached to each memory; unknown envelope fields are omitted only at rendering.

## Completion, provenance and search diagnostics (2026-09-12)

- The nightly unit uses `--documents-limit 40`; CommuLingo has no per-run fact cap and still writes in batches of 200. Legacy `--limit` applies to both sources unless an explicit source limit overrides it. Limits must be positive.
- `kg_sync_state.last_attempt_at` and `stats` describe the latest attempt, including `complete`, `remaining`, `deferred` (documents held back by `--documents-limit`), and `failed`. A documents pass whose only remainder is `deferred` is not unhealthy while the nightly attempt is under 30 h old and the last complete pass is under 7 days old (`kg_runtime.metrics.cap_backlog_only`); a bulk source re-render drains over several nights without hourly alerts, and errors, failures, missed runs or a week-old backlog still alert. `watermark`, `last_run_at`, and `last_full_at` advance only on complete success. Interrupted/failed full passes resume as full; unchanged documents and already-written facts are skipped. Dry-run only reads state, never creates its table.
- Old CommuLingo relations expire only after their replacement was written. Vanished source records are expired only after a complete deterministic reconciliation pass. Sync edges use deterministic UUIDs per fact version for safe retries. Document hashes are stamped only after every fact was saved; replacement expires old source-owned edges while retaining the new edge UUIDs. Manifest/hash-read failure is an error, not an empty source.
- Source and per-document replacements use shared host-local file locks in ignored `data/kg_locks/`. Services and ad-hoc jobs run as grass.
- `curated_name`, `curated_summary`, `curated_source`, and `curated_updated_at` are source-owned display fields refreshed even when relation text is unchanged. Search and recall prefer them and show their source ID. The original extracted name/summary remain stored; LLM writes do not own curated fields.
- Identity normalization does not expand the ambiguous `diamat` spelling into an organization name. Search derives keys from raw aliases/language names, also treating parenthesized spellings as search-only candidates. Exact names win; ambiguous aliases display candidates and are excluded from automatic recall. Person and Document cannot resolve by alias onto other entity classes. Alias conflicts never choose a survivor by degree alone.
- `knowledge_graph_search` accepts either nonblank `query` or `entity`; absent/blank values for both are invalid. `entity` and `mode=entity` request an entity lookup. Name-only `auto` queries use entity lookup; topical questions use hybrid search. The combined entity/fact item count never exceeds `num_results`.
- Search returns a string-compatible `ToolResult`/`ToolFailure` carrying `result_metadata`: `path`, `node_count`, `edge_count`, `result_count`, `empty`, `fallback`. Empty success is distinct from failure (`empty=null`). Audit keeps these in `tool_audit_log.result_metadata`; historical null metadata is unknown, never counted as a measured empty result.
- Hourly integrity checks require the exact organization `디아마트 (DiaMat)`, exercise a semantic query, and include `--metrics`. Source coverage compares current CommuLingo facts and document hashes rather than trusting recent timer success. Weekly reports include coverage, status, empty/fallback rates and p95 latency. These are retrieval diagnostics, not proof that an answer used the results correctly.
- `scripts/repair_kg_identity.py` is dry-run by default. After a KG backup, `--execute` rebuilds derived keys and detaches archival/research/autonote IDs from non-Document nodes; follow with a full document sync. It never deletes or merges entities. Backup/restore now preserve flattened relation properties (`sync_key`, `doc_ref`, etc.) as well as node properties.
- Apply the additive `tool-audit-log` migration before restarting the LLM proxy/audit sink, then refresh consumers. Scheduled CommuLingo maintainer/new/enrich/terms/pipeline units mount `neo4j_password`, like the events unit. Missing credentials fail before Graphiti initialization.

### Deterministic identity repair and verification

`repair_kg_identity.py --split-live-terms` additionally detects multiple distinct active
CommuLingo term IDs on one node. It keeps the source whose canonical name exactly matches
the node, detaches the other live IDs and their exclusive aliases, and preserves retired
redirect IDs. If the canonical owner is ambiguous it refuses the split. A subsequent full
sync creates the missing source node and replaces relations whose endpoint no longer
carries the intended external ID. A full document pass also refreshes collection/about
links deterministically, preserving extracted facts and unchanged hashes (no extra LLM call).
Hard-conformance-rejected edges are excluded from written counts and successful indices.
Document extraction drops same-type, normalized same-name self-loops before writing or
creating their mention links. Before writes, extracted claims also use the untrusted
identity resolver to detect alias-based self-loops against existing entities. These claims
are omitted with indices, reasons and sync keys retained in per-document `skipped_facts`;
document mentions and mandatory source links remain intact. Unknown endpoints are not
assumed equal, and resolver failures abort the document. Remaining collisions (including
concurrent identity changes) still fail the conformance gate. Per-document results and sync
items retain rejected fact indices/reasons, and bounded error messages put those reasons
first (including self-loops after identity resolution and non-entity endpoints).
Weekly report empty/fallback rates render as percentages; absent measurements render
as `미측정`, keeping them visibly distinct from measured zero rates.
Callers with failures also show their latest success/failure timestamps within the report
window, so historical outages are not mistaken for a current failed probe. Verification
calls remain excluded from organic usage totals.

`systemd/leninbot-kg-verify.service` runs `scripts/verify_kg_runtime.py` on demand with the
same Neo4j/DB credential mechanism as the curators. It checks exact and ambiguous entities,
curated Lenin information, hybrid search, empty-result handling and document separation.
Its five normal tool audit events use `agent_name=kg_verification`; usage reports exclude
that caller so probes do not inflate organic use. There is no timer or notification for it.
Coverage counts describe current pending source changes; hourly alerts use failed/incomplete
runs and >48h successful-sync lag, rather than paging for normal edits waiting until tonight.
The integrity CLI retains top-level `ok` for graph invariants and reports aggregate status
as `healthcheck.ok` with explicit `healthcheck.failures`. Exit status uses that aggregate.
Telegram alerts contain bounded failure reasons (including source-sync errors), rather
than truncated diagnostic JSON; full metrics and search previews remain in the journal.

Before graph writes, sync persists `phase=running` and the intended full/incremental
mode without advancing the watermark. Thus process termination also preserves full-pass
resume intent. Health checks allow a two-hour running grace (the sync unit timeout is
90 minutes), then flag a stuck attempt. Empty/invalid LLM responses fail extraction rather
than stamping the document hash. Source coverage includes deterministic document-link
endpoints as well as hashes. `empty_summary` measures effective display summaries;
`raw_empty_summary` retains the original extracted-field metric.

## Date types (2026-11-07)

Edges written between 2026-02-28 and 2026-05-05 stored `valid_at`/`invalid_at`/`created_at`/`expired_at` as strings, and entities and episodes of that period stored `created_at` as a string. Graphiti's `as_of` filters compare these fields as datetimes, so a string value fell out of every as-of semantic search. All of them (1,471 edges, 1,456 entities, 757 episodes) were converted in place with `datetime()`; values are unchanged. Current writers store datetimes.

## Reconciliation and read policy (2026-10-05)

- `graph_memory/fact_version.py` owns normalized predicate/text/validity/semantic-attribute comparison. The same representation feeds deterministic relation UUIDs. Provenance URLs, extraction markers and runtime timestamps do not create assertion versions. Existing UUIDs remain readable; unchanged legacy relations are not rewritten just to adopt the algorithm.
- CommuLingo reconciles the full deterministic relation set nightly, expires removed keys only after a complete successful pass, retires extra active versions, and checks the written graph against the source before marking the checkpoint complete. Trusted source aliases/profiles refresh even if relation text is unchanged.
- Documents reconcile deterministic links every night, including removed links and metadata-only changes. The 40-document limit applies to attempted content extraction, including failures; metadata repairs do not consume it. A failed source read never becomes an empty successful source. A successfully read empty source withdraws its previous documents, restricted to the selected source kinds.
- Alias-derived document mentions retain the matched node UUID. Sync-only UUID hints validate that the node still exists with the expected type and never fall back to creating another same-name node. Reconciliation compares those endpoints as well as relation content; agent writes cannot supply pinned UUIDs.
- Document nodes store `source_active` (legacy missing means true), `metadata_sha256`, source-owned display fields and the existing content hash. Withdrawal expires only currently active relations with a `withdrawn` marker; republication can restore these without reviving superseded history or rerunning the LLM for unchanged content. Missing/stale source aliases and relation endpoints are still validated through the identity layer.
- `kg_runtime/read_policy.py` is shared by entity, semantic, direct fallback and automatic recall paths. Default: `expired_at IS NULL`, with no restriction on historical validity. `as_of` selects `valid_at <= as_of < invalid_at`; null endpoints are unbounded. `include_expired=true` is an audit option and never overrides document visibility. Dates are normalized to UTC; date-only values mean midnight UTC. This is valid-time selection, not reconstruction of an old database snapshot.
- Research visibility is checked against PostgreSQL on each read, in addition to Neo4j document state. Status lookup failure fails closed. Semantic relation filters are applied before ranking limits; when hidden documents still have active relations, those relation UUIDs are fetched, the search over-fetches by their count (≤50) and drops them before the cap; hydration re-applies the policy. (Until 2026-11-07 every *visible* relation UUID — ~44k — was passed to Graphiti as an allow-list whenever any document was hidden, which cost ~1.2 s per search while the only hidden document, a withdrawn archival text, had no active relations.) Hidden document nodes are over-fetched and removed before the public result cap.
- Newly extracted document assertions use `single`, not an automatic `corroborated` tier. Legacy document assertions tagged corroborated without verification evidence render as single with `교차 검증 미확인`. This does not rewrite legacy episode provenance.
- Existing active relations with no resolvable source episode retain their active status and carry the user-requested legacy annotation: a group-specific `[T:unverified]레거시데이터` episode. Search displays `레거시데이터 (원천 미확인)` with the unverified tier. Preserve old episode IDs, relation content and validity; annotation timestamps do not reconstruct the original source. New missing-source relations are not automatically classified as legacy. See the [legacy episode schema](knowledge_graph_schema.md#레거시-원천-에피소드-표기) for stored fields and links.
- Reports distinguish retained versions, substantive assertions and Reference links; substantive degree/isolation excludes expired/reference relations. Weekly growth separates first logical keys from subsequent versions (agent relations without sync keys use UUID as the logical key). Duplicate active sync keys and active relations from inactive documents are health failures.
- `kg_entity_recall` audit events record attempts, injection, empty results and failure without logging input text. They retain caller context and are separate from explicit search tool counts. Search metadata includes `source_identified`, `source_measured` and hydration degradation.
- Source diagnostics include missing/changed/obsolete keys, metadata mismatches and document activity. Source timestamps newer than the successful watermark mean pending; older timestamps mean needs-reconciliation, not proven data loss (dependency timestamps can be incomplete). Missing timestamps stay unknown. Sync post-write reconciliation failures prevent checkpoint completion and trigger health alerts; diagnostics do not auto-delete or auto-merge entities.
- `unattributed_active_edges` counts missing episode links, while `source_identified` counts displayable source labels. A legacy annotation resolves the former and contributes to the latter without restoring original provenance or increasing confidence. Inspect linked episodes with `provenance_status=legacy_unattributed` to distinguish these relations.

Validation: `scripts/run_unit_tests.sh`; `scripts/smoke_kg_search_modes.py --evaluate` checks the fixed query set for nonempty, nondegraded, source-identifiable output. `--as-of` and `--include-expired` exercise explicit history options. This is retrieval contract evaluation, not a semantic truth benchmark. Before production reconciliation, back up the graph and review a dry-run; after applying, verify source differences and run again to check idempotency. No new dependency or SQL schema migration is required.
