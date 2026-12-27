"""Document → knowledge graph: Document nodes, curated links, cheap extraction.

Three document stores feed the graph:

  research:<slug>   research_documents (public)          Postgres
  archival:<id>     CommuLingo reference documents      admin MCP docs_list/doc_get
  autonote:<id>     autonomous_project_notes (synthesis) Postgres

Two layers per document:

1. Deterministic (no LLM): a ``Document`` node (title, description/summary,
   content_sha256, url) plus ``Reference`` edges — ``about`` for the archival
   manifest's curated people/terms/events (resolved through their
   ``commulingo:*`` external ids, which is the archival ↔ CommuLingo hub
   link) and ``mentions`` for entities whose alias occurs in the title /
   description / opening text (in-process alias index, no embedding).
2. LLM extraction (``KG_DOC_EXTRACT_LLM=1``): registry call site
   ``kg_document_extraction`` turns the opening 12k chars into ≤15
   ``write_kg_structured``-style facts (agent schema only — no Document /
   Reference), each carrying ``attributes.doc_ref`` for provenance; every
   entity so asserted also gets a Document→Entity ``Reference(mentions)``.

Idempotency: content_sha256 gates LLM extraction (archival: the extracted text
without the editorial 해제 boxes, so markup and headnote edits do not re-extract);
metadata_sha256 tracks source profiles. Deterministic links are reconciled daily. Old assertion
versions expire only after all replacements are saved successfully.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


_TRAILING_PAREN = re.compile(r"(?:\s*[(（\[][^()（）\[\]]*[)）\]])+[\s'\"’”」』]*$")


def josa(word: str, pair: str) -> str:
    """Korean particle by final consonant: josa("레닌", "은/는") -> "은".
    A trailing parenthetical is not read aloud, so the particle agrees with the
    word before it: josa("유리 라린 (경제학자)", "은/는") -> "은". Closing quotes
    and punctuation are skipped: josa("「발트의 길」", "과/와") -> "과"."""
    with_batchim, without = pair.split("/")
    word = _TRAILING_PAREN.sub("", word or "") or word or ""
    ch = next((c for c in reversed(word) if c.isalnum()), "")
    if not ch:
        return without
    if "가" <= ch <= "힣":
        return with_batchim if (ord(ch) - 0xAC00) % 28 else without
    if ch.isdigit():
        return with_batchim if ch in "01367" else without
    return with_batchim if ch.lower() in "lmnr" else without


GROUP_ID = "documents"
AGENT = "kg_sync_documents"
LLM_FEATURE = "kg_document_extraction"
LLM_RETRY_PAUSE_S = 15
MAX_LLM_CHARS = 12000
MAX_LLM_FACTS = 15
MAX_MENTIONS = 15
MENTION_SCAN_CHARS = 4000
# Mention links need a bit more than the search matcher: short Korean common
# nouns ("전환", "노동") are real Concept nodes but link every document.
MENTION_MIN_HANGUL = 3
MENTION_BLOCKLIST_KEYS = {"cyber lenin", "cyber lenin 자율지능플랫폼", "leninbot", "사이버 레닌", "사이버레닌"}

COLLECTION = {
    "research": {"name": "Cyber-Lenin 리서치 문서", "external_id": "collection:research",
                 "aliases": ["Cyber-Lenin research documents"], "summary": "cyber-lenin.com에 발행된 리서치·분석 보고서"},
    "archival": {"name": "CommuLingo 사료 아카이브", "external_id": "collection:archival",
                 "aliases": ["CommuLingo archival documents"], "summary": "cyber-lenin.com CommuLingo 사료 번역 발행본"},
    "autonote": {"name": "자율 프로젝트 종합 노트", "external_id": "collection:autonote",
                 "aliases": ["autonomous project synthesis notes"], "summary": "자율 프로젝트 루프가 남긴 종합(synthesis) 노트"},
}

TRUST_TIER = {kind: "single" for kind in COLLECTION}


def llm_enabled() -> bool:
    return os.getenv("KG_DOC_EXTRACT_LLM", "0").strip().lower() in ("1", "true", "yes", "on")


def sha256(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _clean(text) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def html_to_text(html: str) -> str:
    text = re.sub(r"<script.*?</script>|<style.*?</style>", " ", html or "", flags=re.S | re.I)
    text = re.sub(r"<br\s*/?>|</p>|</h\d>|</li>|</tr>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&nbsp;", " ", text)
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


# The 해제/Introduction box (with its folded 번역·편집 정보) is our editorial note, not the
# source; collections carry one per article. Its edits must not trigger re-extraction.
_EDITORIAL_RE = re.compile(
    r'<aside\b[^>]*\bclass="(?:[^"]*\s)?doc-editorial(?:\s[^"]*)?"[^>]*>.*?</aside>', re.S | re.I)


def archival_text(html: str) -> str:
    return html_to_text(_EDITORIAL_RE.sub(" ", html or ""))


def markdown_to_text(md: str) -> str:
    text = re.sub(r"```.*?```", " ", md or "", flags=re.S)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.M)
    text = re.sub(r"[*_`>|]+", " ", text)
    return re.sub(r"[ \t]+", " ", text).strip()


# ── Document records ──────────────────────────────────────────────────────────

class DocRecord(dict):
    """kind, ident, ref, title, description, text, url, lang, published_at,
    sha, aliases (list), links ({"person": [...], "term": [...], "event": [...]})."""

    @property
    def metadata_sha(self) -> str:
        return sha256(json.dumps({k: v for k, v in self.items() if k not in
                                 {"sha", "text", "source_updated_at"}},
                                sort_keys=True, ensure_ascii=False, default=str))

    @property
    def ref(self) -> str:
        return self["ref"]


def research_record(row: dict) -> DocRecord:
    md = row.get("markdown") or ""
    text = markdown_to_text(md)
    tags = row.get("tags") or []
    if isinstance(tags, str):
        try:
            tags = json.loads(tags)
        except ValueError:
            tags = []
    slug = row.get("slug") or row.get("filename") or str(row.get("id"))
    return DocRecord(
        kind="research", ident=slug, ref=f"research:{slug}",
        title=_clean(row.get("title")) or slug,
        description=_clean(row.get("summary")) or text[:300],
        text=text, url=f"https://cyber-lenin.com/research/{slug}",
        lang=row.get("lang") or "ko",
        published_at=str(row.get("published_at") or "")[:10] or None,
        sha=row.get("content_sha256") or sha256(md),
        aliases=[_clean(row.get("title_en"))] if row.get("title_en") else [],
        links={"person": [], "term": [], "event": []},
        tags=[str(t) for t in tags if t],
        source_updated_at=str(row.get("updated_at") or row.get("published_at") or ""),
    )


def archival_record(doc: dict, html: str | None, *, text_sha: str | None = None) -> DocRecord:
    """``text_sha``: the content hash of a body read earlier and unchanged since
    (jobs/kg_sync_documents keeps them by the document's bodySha256). The record
    then carries no text: enough to compare, not to extract from."""
    title = doc.get("title") or {}
    desc = doc.get("description") or {}
    aliases = doc.get("aliases") or {}
    alias_list = []
    for lang in ("ko", "en"):
        alias_list.extend([_clean(a) for a in (aliases.get(lang) or []) if a])
    if title.get("en"):
        alias_list.append(_clean(title["en"]))
    text = archival_text(html) if html else ""
    body_for_sha = text if html is not None else json.dumps(doc, ensure_ascii=False, sort_keys=True)
    content_sha = text_sha or sha256(body_for_sha)
    return DocRecord(
        kind="archival", ident=doc["id"], ref=f"archival:{doc['id']}",
        title=_clean(title.get("ko") or title.get("en")) or doc["id"],
        description=_clean(desc.get("ko") or desc.get("en")),
        text=text, url=f"https://cyber-lenin.com/commulingo/docs/{doc['id']}",
        lang=doc.get("docLang") or "ko",
        published_at=(doc.get("addedAt") or None),
        sha=content_sha,
        aliases=[a for a in alias_list if a],
        links={"person": list(doc.get("people") or []), "term": list(doc.get("terms") or []),
               "event": list(doc.get("events") or [])},
        source=_clean(doc.get("source")), date=doc.get("date"),
        kind_label=_clean((doc.get("kind") or {}).get("ko")),
    )


def autonote_record(row: dict) -> DocRecord:
    text_md = row.get("text") or ""
    text = markdown_to_text(text_md)
    first = next((l.strip("# ").strip() for l in text_md.splitlines() if l.strip()), "")
    title = _clean(first)[:120] or f"autonomous note #{row['id']}"
    return DocRecord(
        kind="autonote", ident=str(row["id"]), ref=f"autonote:{row['id']}",
        title=title, description=text[:300], text=text, url=None, lang="ko",
        published_at=str(row.get("created_at") or "")[:10] or None,
        sha=sha256(text_md), aliases=[], links={"person": [], "term": [], "event": []},
        project_id=row.get("project_id"), source_updated_at=str(row.get("created_at") or ""),
    )


# ── Fact assembly ─────────────────────────────────────────────────────────────

def document_side(rec: DocRecord) -> dict:
    summary = rec.get("description") or ""
    if rec["kind"] == "archival":
        bits = [b for b in (rec.get("kind_label"), rec.get("date")) if b]
        if bits:
            summary = " · ".join(bits) + ". " + summary
    return {
        "name": rec["title"], "type": "Document", "external_id": rec.ref,
        "aliases": [a for a in rec.get("aliases", []) if a and a != rec["title"]],
        "summary": summary[:700],
    }


def _doc_attrs(rec: DocRecord, key: str, **extra) -> dict:
    attrs = {"sync_key": f"doc:{rec.ref}:{key}", "doc_ref": rec.ref,
             "source_url": rec.get("url"), "doc_kind": rec["kind"],
             "verification_status": "unverified", "extraction": "deterministic"}
    attrs.update({k: v for k, v in extra.items() if v not in (None, "")})
    return attrs


def _fact(subject: dict, predicate: str, obj: dict, text: str, attrs: dict, **more) -> dict:
    f = {
        "subject_name": subject["name"], "subject_type": subject["type"], "predicate": predicate,
        "object_name": obj["name"], "object_type": obj["type"], "fact": text[:600], "attributes": attrs,
    }
    for side, hints in (("subject", subject), ("object", obj)):
        for k in ("uuid", "external_id", "aliases", "summary", "name_ko", "name_en"):
            if hints.get(k):
                f[f"{side}_{k}"] = hints[k]
    f.update({k: v for k, v in more.items() if v})
    return f


def collection_fact(rec: DocRecord) -> dict:
    col = COLLECTION[rec["kind"]]
    obj = {"name": col["name"], "type": "Concept", "external_id": col["external_id"],
           "aliases": col["aliases"], "summary": col["summary"]}
    return _fact(document_side(rec), "Reference", obj,
                 f"'{rec['title']}'{'' if rec.get('published_at') is None else ' (' + rec['published_at'] + ')'}{josa(rec['title'], '은/는')} {col['name']}에 수록된 문서이다",
                 _doc_attrs(rec, "collection", reference_type="collection"),
                 valid_at=rec.get("published_at"))


def curated_link_facts(rec: DocRecord, names: dict[str, dict[str, str]]) -> list[dict]:
    """Document→Entity Reference(about) for manifest-curated people/terms/events.
    ``names`` maps kind → {slug: display name} (from CommuLingo tables) so the
    node is created with its Korean name even before the CommuLingo mirror ran."""
    doc = document_side(rec)
    facts = []
    types = {"person": "Person", "term": "Concept", "event": "Incident"}
    for kind, slugs in (rec.get("links") or {}).items():
        for slug in slugs:
            name = (names.get(kind) or {}).get(slug)
            if not name:
                logger.debug("[doc-extract] %s: unknown %s slug %s", rec.ref, kind, slug)
                continue
            obj = {"name": name, "type": types[kind], "external_id": f"commulingo:{kind}:{slug}"}
            facts.append(_fact(
                doc, "Reference", obj, f"문서 '{rec['title']}'{josa(rec['title'], '은/는')} {name}{josa(name, '을/를')} 다룬다",
                _doc_attrs(rec, f"about:{kind}:{slug}", reference_type="about"),
                valid_at=rec.get("published_at"),
            ))
    return facts


def mention_facts(rec: DocRecord, alias_index) -> list[dict]:
    """Document→Entity Reference(mentions) for alias-index hits in the title,
    description and opening text. No embedding, no LLM."""
    if alias_index is None:
        return []
    scan = " ".join([rec["title"], rec.get("description") or "", (rec.get("text") or "")[:MENTION_SCAN_CHARS]])
    hits = alias_index.match(scan, limit=MAX_MENTIONS * 2, broad=False)
    doc = document_side(rec)
    facts = []
    seen_names: set[str] = set()
    for h in hits:
        label = h.labels[0] if h.labels else "Concept"
        if label in ("Document", "Entity"):
            continue
        if h.key in MENTION_BLOCKLIST_KEYS or h.name in seen_names:
            continue
        hangul = re.sub(r"[^가-힣]", "", h.key)
        if hangul and len(hangul) < MENTION_MIN_HANGUL and label != "Person":
            continue
        seen_names.add(h.name)
        if len(facts) >= MAX_MENTIONS:
            break
        obj = {"name": h.name, "type": label, "uuid": h.uuid}
        facts.append(_fact(
            doc, "Reference", obj, f"문서 '{rec['title']}'에 {h.name}{josa(h.name, '이/가')} 언급된다",
            _doc_attrs(rec, f"mention:{h.uuid[:8]}", reference_type="mentions"),
            valid_at=rec.get("published_at"),
        ))
    return facts


# ── LLM extraction ────────────────────────────────────────────────────────────

_ENTITY_TYPES = "Person, Organization, Location, Asset, Incident, Policy, Campaign, Concept, Role, Industry"
_PREDICATES = ("Affiliation, PersonalRelation, OrgRelation, Funding, AssetTransfer, ThreatAction, "
               "Involvement, Presence, PolicyEffect, Participation, Statement, Causation")


def _fact_response_schema() -> dict:
    """Structured-output schema: valid JSON with known types/predicates. Pair rules stay in validate_fact."""
    types = {"type": "string", "enum": [t.strip() for t in _ENTITY_TYPES.split(",")]}
    names = {"type": "array", "items": {"type": "string"}}
    nullable_date = {"type": ["string", "null"], "description": "YYYY-MM-DD"}
    fact = {"type": "object", "properties": {
        "subject_name": {"type": "string"}, "subject_type": types,
        "predicate": {"type": "string", "enum": [p.strip() for p in _PREDICATES.split(",")]},
        "object_name": {"type": "string"}, "object_type": types, "fact": {"type": "string"},
        "valid_at": nullable_date, "invalid_at": nullable_date,
        "subject_aliases": names, "object_aliases": names,
    }, "required": ["subject_name", "subject_type", "predicate", "object_name", "object_type", "fact"]}
    # No maxItems: Gemini rejects it (400 INVALID_ARGUMENT); llm_facts caps at MAX_LLM_FACTS.
    return {"type": "object", "properties": {"facts": {"type": "array", "items": fact}},
            "required": ["facts"]}


def _predicate_rules() -> str:
    """Pair rules rendered from EDGE_TYPE_MAP, the table validate_fact enforces, so the prompt cannot drift."""
    from graph_memory.config import EDGE_TYPE_MAP

    wildcards = set(EDGE_TYPE_MAP.get(("Entity", "Entity"), []))
    targets: dict[str, dict[str, list[str]]] = {}
    for (subject, obj), predicates in EDGE_TYPE_MAP.items():
        for predicate in predicates:
            if predicate not in wildcards:
                targets.setdefault(predicate, {}).setdefault(subject, []).append(obj)
    return "\n".join(f"  {predicate}: " + ", ".join(f"{subject}→{'/'.join(objs)}" for subject, objs in by_subject.items())
                     for predicate, by_subject in targets.items())


# Shared with jobs/news_kg.py: output shape, schema and entity rules.
FACT_SCHEMA_RULES = """Return ONLY a JSON object: {"facts": [ ... ]}. Each fact:
{"subject_name": str, "subject_type": T, "predicate": P, "object_name": str, "object_type": T,
 "fact": str, "valid_at": "YYYY-MM-DD" | null, "invalid_at": "YYYY-MM-DD" | null, "subject_aliases": [str], "object_aliases": [str]}

T ∈ {%s}
P ∈ {%s}
Predicate rules by (subject_type → object_type), the ONLY pairs each predicate allows:
%s
  Funding, AssetTransfer, Statement, Causation: any→any (wildcards). Use Statement for "X said/argued/published Y".
  Any other pair (e.g. Policy→Incident, Location→Location, anything→Concept) takes only a wildcard:
  use Causation for "X led to / caused / launched Y", or drop the fact.
""" % (_ENTITY_TYPES, _PREDICATES, _predicate_rules())

ENTITY_GUIDELINES = """- Entity names: Korean canonical form for Korean people/organizations (e.g. 민주노총, 김문수); well-known
  international entities in English (e.g. United States, Anthropic, Nikita Khrushchev). Put the other
  language form in *_aliases. Countries and governments are Organization, not Location.
- Entities must be specific named things (proper nouns: a person, a named organization, a place, a
  named policy/event/work). NEVER use a generic common noun as an entity — not 국가, 정부, 개인, 경찰,
  청년, 주주, 기관, 외국인, "the state", "individuals", "workers" — and never a type label as a name.
  Attach such claims to the concrete actor the document names (e.g. 레닌 —Statement→ 『국가와 혁명』),
  or drop the fact. Facts using generic entities are discarded.
- "fact" must be a self-contained sentence in the document's language, with dates/numbers when present.
"""

# Forecasts were stored at their target date (gold $5,000 "valid" from 2026-12-31,
# Hyundai Atlas mass production from 2028), so as-of reads saw them as future facts.
FUTURE_GUIDELINE = """- valid_at is when the stated fact became true, never later than the source's own date. A forecast,
  target, plan, promise or scheduled event is a fact about the announcement: say who forecast/planned/
  scheduled what for when (the target date goes in the sentence), and use the announcement date as valid_at.
"""

DISTINCT_ENDPOINTS_GUIDELINE = """- Subject and object must be distinct entities. Never use an actor as its own Statement target;
  use a specifically named work or claim, or omit the fact when no such target exists.
"""

EXTRACTION_SYSTEM = ("""You extract knowledge-graph facts from a document for a Korean-language political-economy knowledge base.
"""
                     + FACT_SCHEMA_RULES + "Guidelines:\n"
                     + """- At most %d facts; prefer the document's central, specific, dated claims. Skip trivia and rhetoric.
""" % MAX_LLM_FACTS
                     + ENTITY_GUIDELINES
                     + FUTURE_GUIDELINE
                     + """- Never extract the document itself, its author's persona, internal task ids, file names or code.
"""
                     + DISTINCT_ENDPOINTS_GUIDELINE)


def build_llm_prompt(rec: DocRecord) -> str:
    text = (rec.get("text") or "")[:MAX_LLM_CHARS]
    head = [f"Document: {rec['title']}", f"Kind: {rec['kind']}"]
    if rec.get("published_at"):
        head.append(f"Published: {rec['published_at']}")
    if rec.get("description"):
        head.append(f"Description: {rec['description'][:500]}")
    return "\n".join(head) + "\n\n---\n" + text


def parse_llm_facts(raw: str, *, strict: bool = False) -> list[dict]:
    """Parse the model's JSON; tolerate fences and a bare list."""
    if not raw:
        return []
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()
    # strict=False: models sometimes emit raw newlines/tabs inside strings.
    try:
        data = json.loads(text, strict=False)
    except ValueError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            if strict:
                raise ValueError("Document extraction returned invalid JSON")
            return []
        try:
            data = json.loads(m.group(0), strict=False)
        except ValueError:
            if strict:
                raise ValueError("Document extraction returned invalid JSON")
            return []
    facts = data.get("facts") if isinstance(data, dict) else data
    if strict and not isinstance(facts, list):
        raise ValueError("Document extraction must return a facts array")
    return [f for f in (facts or []) if isinstance(f, dict)]


def llm_facts(rec: DocRecord, raw_facts: list[dict]) -> list[dict]:
    """Validate model output against the agent schema (Document/Reference are
    NOT allowed here), stamp provenance, and add Document→Entity mentions."""
    from graph_memory.structured_writer import validate_fact
    from kg_runtime.identity import normalize_alias_key

    doc = document_side(rec)
    out, seen_entities = [], set()
    for i, f in enumerate(raw_facts[:MAX_LLM_FACTS]):
        fact = {k: f.get(k) for k in ("subject_name", "subject_type", "predicate", "object_name",
                                      "object_type", "fact", "valid_at", "invalid_at")}
        for side in ("subject", "object"):
            al = f.get(f"{side}_aliases")
            if isinstance(al, list):
                fact[f"{side}_aliases"] = [_clean(a) for a in al if a and _clean(a) != fact.get(f"{side}_name")]
        if not fact.get("valid_at"):
            fact.pop("valid_at", None)
        else:
            fact["valid_at"] = str(fact["valid_at"])[:10]
        fact["attributes"] = _doc_attrs(rec, f"llm:{i}", extraction="llm")
        err = validate_fact(fact, i)
        if err:
            logger.info("[doc-extract] %s: dropped fact %d: %s", rec.ref, i, err)
            continue
        if (fact["subject_type"] == fact["object_type"]
                and normalize_alias_key(fact["subject_name"]) == normalize_alias_key(fact["object_name"])):
            logger.info("[doc-extract] %s: dropped fact %d: self-loop", rec.ref, i)
            continue
        out.append(fact)
        for side in ("subject", "object"):
            key = (fact[f"{side}_name"], fact[f"{side}_type"])
            if key in seen_entities:
                continue
            seen_entities.add(key)
            obj = {"name": key[0], "type": key[1], "aliases": fact.get(f"{side}_aliases") or []}
            out.append(_fact(
                doc, "Reference", obj, f"문서 '{rec['title']}'에 {key[0]}{josa(key[0], '이/가')} 언급된다",
                _doc_attrs(rec, f"llm-mention:{i}:{side}", reference_type="mentions"),
                valid_at=rec.get("published_at"),
            ))
    return out


def run_llm_extraction(rec: DocRecord) -> list[dict]:
    from llm.call_registry import generate_detailed

    prompt = build_llm_prompt(rec)
    schema = _fact_response_schema()
    result = generate_detailed(LLM_FEATURE, prompt, system=EXTRACTION_SYSTEM, response_schema=schema)
    if result.retryable:
        # One retry for transient 429/503/transport errors; the nightly run covers the rest.
        time.sleep(min(result.retry_after or LLM_RETRY_PAUSE_S, 60))
        result = generate_detailed(LLM_FEATURE, prompt, system=EXTRACTION_SYSTEM, response_schema=schema)
    raw = result.text
    if not raw:
        raise RuntimeError(f"Document extraction returned no response: {rec.ref}"
                           + (f" ({result.error_kind}: {result.error[:200]})" if result.error else ""))
    return llm_facts(rec, parse_llm_facts(raw, strict=True))


# Fiction (short stories, novels, imagined future histories) states invented
# people and events in the past tense; the extractor stored them as facts —
# "로잔 엘레나 바스케스는 2028년 2월 … 논문을 발표했다" from the research story
# 기울기 — 루멘에 관한 이야기 (2026-11-07 audit). Before LLM extraction a System
# One judgement (registry ``kg_document_genre``) decides whether the document is
# fiction; fiction keeps its Document node and deterministic links only.
GENRE_FEATURE = "kg_document_genre"
GENRE_SAMPLE_CHARS = 2500
# Judge by form, not by whether the events are familiar: the first backfill
# (2026-11-07) called 13 real research reports on 2026 markets and wars fiction
# at p≥0.8, because the model had never heard of those events.
_FICTION_INSTRUCTIONS = (
    "This document is a work of fiction: a short story, novel or novel excerpt, fable or play, written as "
    "narrative with characters, scenes and dialogue that the author invented. "
    "Judge by the document's form and genre, NOT by whether you recognise its events: `today` is the current "
    "date and the document was registered on `published_at`, so events up to then may be real even if you have "
    "never heard of them. Reports, analyses, market or news briefings, forecasts, essays, speeches, letters, "
    "laws, minutes, memoirs and other documentary sources are NOT fiction, even when they are rhetorical, "
    "partisan or about events unknown to you."
)


def is_fiction_document(rec: DocRecord) -> tuple[bool, float | None]:
    """(fiction?, probability). Unavailable judgement → (False, None): extraction proceeds as before."""
    from llm.call_registry import decide_sync, resolve

    extra = resolve(GENRE_FEATURE).extra or {}
    if not extra.get("enabled", True):
        return False, None
    state = {"today": datetime.now(timezone.utc).date().isoformat(), "published_at": rec.get("published_at"),
             "title": rec.get("title"), "kind": rec.get("kind"), "kind_label": rec.get("kind_label"),
             "source": rec.get("source"), "description": (rec.get("description") or "")[:500],
             "opening": (rec.get("text") or "")[:GENRE_SAMPLE_CHARS]}
    decision = decide_sync(GENRE_FEATURE, state, {"fiction": {"type": "noul", "instructions": _FICTION_INSTRUCTIONS}})
    p = decision.noul("fiction") if decision else None
    if p is None:
        logger.warning("[doc-extract] genre judgement unavailable for %s; extracting as non-fiction", rec.ref)
        return False, None
    threshold = float((extra.get("thresholds") or {}).get("fiction", 0.8))
    return p >= threshold, p


def mark_document_genre(ref: str, fiction: bool, probability: float | None) -> None:
    from kg_runtime.search import _get_neo4j_sync_driver
    with _get_neo4j_sync_driver() as (drv, db):
        with drv.session(database=db) as s:
            s.run("MATCH (n:Entity:Document) WHERE $ref IN coalesce(n.external_ids, []) "
                  "SET n.fiction = $fiction, n.fiction_probability = $p, n.genre_checked_at = datetime()",
                  ref=ref, fiction=fiction, p=probability).consume()


# ── Per-document pipeline ─────────────────────────────────────────────────────

def build_document_facts(rec: DocRecord, *, names: dict[str, dict[str, str]] | None = None,
                         alias_index=None, use_llm: bool = False, genre: dict | None = None) -> list[dict]:
    """``genre`` (optional out-param) receives the fiction judgement when LLM extraction was considered."""
    facts = [collection_fact(rec)]
    facts.extend(curated_link_facts(rec, names or {}))
    # A curated "about" link already says the document covers the entity;
    # a weaker "mentions" link for the same name is noise.
    linked_names = {f["object_name"] for f in facts}
    facts.extend(f for f in mention_facts(rec, alias_index) if f["object_name"] not in linked_names)
    if use_llm:
        fiction, probability = is_fiction_document(rec)
        if genre is not None:
            genre.update(fiction=fiction, probability=probability)
        if fiction:
            logger.info("[doc-extract] %s judged fiction (p=%.2f); no LLM facts", rec.ref, probability)
            use_llm = False
    if use_llm:
        linked_names |= {f["object_name"] for f in facts if f["predicate"] == "Reference"}
        for f in run_llm_extraction(rec):
            if f["predicate"] == "Reference" and f["object_name"] in linked_names:
                continue
            facts.append(f)
    # dedupe by sync_key
    seen, out = set(), []
    for f in facts:
        k = f["attributes"]["sync_key"]
        if k in seen:
            continue
        seen.add(k)
        out.append(f)
    return out


def write_document_facts(rec: DocRecord, facts: list[dict]) -> dict:
    from kg_runtime.writes import add_kg_structured

    if not facts:
        return {"status": "ok", "facts_written": 0}
    provenance = f"document: {rec.ref} (sha256:{rec['sha'][:8]})" + (f"\nurl: {rec['url']}" if rec.get("url") else "")
    res = add_kg_structured(
        facts, group_id=GROUP_ID, agent=AGENT, trust_tier=TRUST_TIER[rec["kind"]],
        provenance_footer=provenance, allow_sync_predicates=True,
    )
    return res


def filter_resolved_self_loops(facts: list[dict]) -> tuple[list[dict], list[dict]]:
    """Drop only extracted claims whose endpoints resolve to the same entity.

    Deterministic source links remain mandatory. Resolver errors propagate so an
    unavailable identity store cannot silently turn extraction into success.
    """
    from kg_runtime.identity import resolve_entity_sync
    from kg_runtime.search import _get_neo4j_sync_driver

    if not any(f.get("attributes", {}).get("extraction") == "llm" for f in facts):
        return facts, []
    kept, skipped, cache = [], [], {}
    with _get_neo4j_sync_driver() as (driver, database):
        with driver.session(database=database) as session:
            for i, fact in enumerate(facts):
                if fact.get("attributes", {}).get("extraction") == "llm":
                    endpoints = []
                    for side in ("subject", "object"):
                        key = (fact[f"{side}_name"], fact[f"{side}_type"])
                        if key not in cache:
                            cache[key] = resolve_entity_sync(
                                session, name=key[0], entity_type=key[1], trusted=False).uuid
                        endpoints.append(cache[key])
                    if endpoints[0] and endpoints[0] == endpoints[1]:
                        skipped.append({"index": i, "reason": "self-loop after entity resolution",
                                        "sync_key": fact["attributes"].get("sync_key")})
                        logger.info("[doc-extract] dropped resolved self-loop: %s", skipped[-1])
                        continue
                kept.append(fact)
    return kept, skipped


def stamp_document_node(rec: DocRecord, *, clear_withdrawn: bool = False) -> None:
    """Store hash/url/kind on the Document node (queried for idempotency)."""
    from kg_runtime.search import _get_neo4j_sync_driver
    with _get_neo4j_sync_driver() as (drv, db):
        with drv.session(database=db) as s:
            def stamp(tx):
                result = tx.run(
                    "MATCH (n:Entity:Document) WHERE $ref IN coalesce(n.external_ids, []) "
                    "SET n.content_sha256 = $sha, n.doc_kind = $kind, n.slug = $ident, n.url = $url, "
                    "    n.lang = $lang, n.published_at = $pub, n.extracted_at = datetime(), "
                    "    n.metadata_sha256 = $metadata, n.source_active = true, n.curated_name = $title, "
                    "    n.curated_summary = $summary, n.curated_source = $ref RETURN count(n) AS c",
                    ref=rec.ref, sha=rec["sha"], kind=rec["kind"], ident=rec["ident"], url=rec.get("url"),
                    lang=rec.get("lang"), pub=rec.get("published_at"), metadata=rec.metadata_sha,
                    title=rec["title"], summary=document_side(rec)["summary"],
                ).single()
                if not result or result["c"] != 1:
                    raise RuntimeError(f"Expected one Document node for {rec.ref}")
                from kg_runtime.identity import upsert_identity_sync
                row = tx.run("MATCH (n:Entity:Document) WHERE $ref IN coalesce(n.external_ids, []) RETURN n.uuid AS uuid", ref=rec.ref).single()
                upsert_identity_sync(tx, row['uuid'], external_ids=[rec.ref], aliases=rec.get('aliases') or [], name=rec['title'])
                if clear_withdrawn:
                    tx.run("MATCH ()-[r:RELATES_TO]->() WHERE r.doc_ref = $ref REMOVE r.withdrawn", ref=rec.ref).consume()
            s.execute_write(stamp)


def expire_document_edges(ref: str, *, keep_uuids: list[str] | None = None) -> int:
    from kg_runtime.search import _get_neo4j_sync_driver
    with _get_neo4j_sync_driver() as (drv, db):
        with drv.session(database=db) as s:
            rec = s.run(
                "MATCH ()-[r:RELATES_TO]->() WHERE r.doc_ref = $ref AND r.expired_at IS NULL "
                "AND NOT r.uuid IN $keep "
                "SET r.expired_at = datetime() RETURN count(r) AS cnt", ref=ref, keep=keep_uuids or [],
            ).single()
            return rec["cnt"] if rec else 0


def existing_document_states(prefix: str = "") -> dict[str, dict]:
    from kg_runtime.search import _get_neo4j_sync_driver
    with _get_neo4j_sync_driver() as (drv, db):
        with drv.session(database=db) as session:
            return {r["ref"]: dict(r) for r in session.run(
                "MATCH (n:Entity:Document) UNWIND coalesce(n.external_ids, []) AS ref "
                "WITH n, ref WHERE ref STARTS WITH $p RETURN ref, n.content_sha256 AS sha, "
                "n.metadata_sha256 AS metadata_sha, coalesce(n.source_active, true) AS active", p=prefix)}


def existing_document_hashes(prefix: str) -> dict[str, str]:
    return {ref: state['sha'] for ref, state in existing_document_states(prefix).items()}


def set_document_active(ref: str, active: bool, *, exclude_uuids=()) -> None:
    """Withdraw/restore only the last assertion versions, retaining superseded history."""
    from kg_runtime.search import _get_neo4j_sync_driver
    with _get_neo4j_sync_driver() as (drv, db):
        with drv.session(database=db) as session:
            def update(tx):
                tx.run("MATCH (n:Entity:Document) WHERE $ref IN coalesce(n.external_ids, []) "
                       "SET n.source_active = $active", ref=ref, active=active).consume()
                if active:
                    tx.run("MATCH ()-[r:RELATES_TO]->() WHERE r.doc_ref = $ref AND r.withdrawn = true "
                           "AND NOT r.uuid IN $excluded SET r.expired_at = null REMOVE r.withdrawn", ref=ref, excluded=list(exclude_uuids)).consume()
                    tx.run("MATCH ()-[r:RELATES_TO]->() WHERE r.doc_ref = $ref REMOVE r.withdrawn", ref=ref).consume()
                else:
                    tx.run("MATCH ()-[r:RELATES_TO]->() WHERE r.doc_ref = $ref AND r.expired_at IS NULL "
                           "SET r.expired_at = datetime(), r.withdrawn = true", ref=ref).consume()
            session.execute_write(update)


def refresh_document_metadata(rec, *, names, alias_index, existing_edges, state):
    """Reconcile deterministic links without re-running or discarding LLM claims."""
    from jobs.kg_sync_commulingo import fact_changed, expire_edges
    facts = build_document_facts(rec, names=names, alias_index=alias_index, use_llm=False)
    facts, _ = filter_resolved_self_loops(facts)
    prefix = "doc:" + rec.ref + ":"
    old = {k: v for k, v in existing_edges.items() if k.startswith(prefix)
           and not k[len(prefix):].startswith("llm")}
    changes = [f for f in facts if f['attributes']['sync_key'] not in old
               or fact_changed(f, old[f['attributes']['sync_key']])]
    if changes:
        result = write_document_facts(rec, changes)
        if (result.get('status') != 'ok' or result.get('facts_written') != len(changes)
                or len(result.get('edge_uuids', [])) != len(changes)):
            raise RuntimeError(f"Deterministic document links failed: {rec.ref}")
        keep = set(result['edge_uuids'])
    else:
        keep = set()
    keys = {f['attributes']['sync_key'] for f in facts}
    replaced = {f['attributes']['sync_key'] for f in changes}
    expire_edges([uuid for key, edge in old.items() if key not in keys or key in replaced
                  for uuid in edge.get('active_uuids', [edge['uuid']] if not edge['expired'] else []) if uuid not in keep])
    if not state.get('active', True):
        excluded = [edge['uuid'] for key, edge in old.items()
                    if (key not in keys or key in replaced) and edge['uuid'] not in keep]
        set_document_active(rec.ref, True, exclude_uuids=excluded)
    extra = [uuid for edge in old.values() for uuid in edge.get('active_uuids', [])
             if uuid != edge['uuid'] and uuid not in keep]
    if extra:
        expire_edges(extra)
    if changes or state.get('metadata_sha') != rec.metadata_sha or not state.get('active', True):
        stamp_document_node(rec)
    return len(changes)


def _extract_document(rec: DocRecord, *, names=None, alias_index=None, use_llm: bool | None = None,
                     force: bool = False, existing_sha: str | None = None) -> dict:
    """Full per-document pipeline: skip unchanged, expire old edges when the
    content changed, build facts, write, stamp the node."""
    use_llm = llm_enabled() if use_llm is None else use_llm
    if not force and existing_sha and existing_sha == rec["sha"]:
        return {"ref": rec.ref, "status": "unchanged"}
    genre: dict = {}
    facts = build_document_facts(rec, names=names, alias_index=alias_index, use_llm=use_llm, genre=genre)
    facts, skipped = filter_resolved_self_loops(facts)
    res = write_document_facts(rec, facts)
    successful = (res.get("status") == "ok" and not res.get("facts_rejected")
                  and res.get("facts_written", 0) == len(facts)
                  and len(res.get("edge_uuids", [])) == len(facts))
    expired = 0
    if successful:
        expired = expire_document_edges(rec.ref, keep_uuids=res.get("edge_uuids", []))
        stamp_document_node(rec, clear_withdrawn=True)
        if genre:
            mark_document_genre(rec.ref, genre["fiction"], genre["probability"])
    # Put the actual rejection first so bounded sync/health alerts retain it.
    rejected = [{"index": item.get("index"), "reason": item.get("reason", "unknown rejection")}
                for item in res.get("rejected_facts", [])]
    message = res.get("message", "")
    if rejected:
        reasons = "; ".join(f"fact[{item['index']}]: {item['reason']}" for item in rejected)
        message = f"{reasons} | {message}"
    return {
        "ref": rec.ref, "status": "ok" if successful else "error", "facts": len(facts), "written": res.get("facts_written", 0),
        "rejected": res.get("facts_rejected", 0), "expired": expired, "llm": use_llm,
        "message": message[:200], "rejected_facts": rejected, "skipped_facts": skipped,
        "fiction": genre.get("fiction"),
    }


def extract_document(rec: DocRecord, **kwargs) -> dict:
    from kg_runtime.locks import kg_write_lock
    with kg_write_lock("document:" + rec.ref):
        return _extract_document(rec, **kwargs)


# ── Convenience for publish hooks ─────────────────────────────────────────────

def current_research_record(slug):
    from db import query_one
    row = query_one("SELECT * FROM research_documents WHERE slug = %s AND status = 'public'", (slug,))
    return research_record(row) if row else None


def reconcile_document(rec, *, names=None, alias_index=None, use_llm=None, force=False,
                       allow_extract=True):
    """Read current state inside the per-document lock shared with publication hooks."""
    from kg_runtime.locks import kg_write_lock
    from jobs.kg_sync_commulingo import existing_sync_edges
    with kg_write_lock("document:" + rec.ref):
        if rec['kind'] == 'research':
            fresh = current_research_record(rec['ident'])
            if fresh is None:
                set_document_active(rec.ref, False)
                return {'ref': rec.ref, 'status': 'withdrawn', 'written': 0}
            rec = fresh
        state = existing_document_states(rec.ref).get(rec.ref, {})
        if not force and state.get('sha') == rec['sha']:
            written = refresh_document_metadata(rec, names=names or {}, alias_index=alias_index,
                existing_edges=existing_sync_edges(prefix='doc:' + rec.ref + ':'), state=state)
            verify_document_state(rec, names or {})
            return {'ref': rec.ref, 'status': 'metadata' if written else 'unchanged', 'written': written}
        if not allow_extract:
            return {'ref': rec.ref, 'status': 'pending', 'written': 0}
        result = _extract_document(rec, names=names, alias_index=alias_index, use_llm=use_llm,
                                   force=force, existing_sha=state.get('sha'))
        if result['status'] == 'ok':
            verify_document_state(rec, names or {})
        return result


def verify_document_state(rec, names):
    from jobs.kg_sync_commulingo import existing_sync_edges, compare_sync_facts
    state = existing_document_states(rec.ref).get(rec.ref, {})
    if state.get('sha') != rec['sha'] or state.get('metadata_sha') != rec.metadata_sha or not state.get('active'):
        raise RuntimeError(f"Document checkpoint mismatch after sync: {rec.ref}")
    links = [collection_fact(rec), *curated_link_facts(rec, names)]
    edges = existing_sync_edges('doc:' + rec.ref + ':')
    curated = {key: edge for key, edge in edges.items() if ':about:' in key or key.endswith(':collection')}
    check = compare_sync_facts(links, curated)
    if check['unresolved']:
        raise RuntimeError(f"Document links mismatch after sync: {rec.ref}: {check['differences'][:3]}")


def withdraw_document(ref):
    from kg_runtime.locks import kg_write_lock
    with kg_write_lock('document:' + ref):
        # A publication can race the nightly snapshot; never retract a newly public document.
        if ref.startswith('research:') and current_research_record(ref.split(':', 1)[1]) is not None:
            return
        set_document_active(ref, False)


def extract_research_by_slug(slug: str, *, use_llm: bool | None = None) -> dict:
    """Best-effort publication hook; always re-read status under the shared lock."""
    try:
        from kg_runtime.identity import get_alias_index
        rec = research_record({'slug': slug})
        idx = get_alias_index()
        if not idx.ensure_loaded():
            raise RuntimeError("Document alias index unavailable"
                               + (f" ({idx.last_error})" if idx.last_error else ""))
        return reconcile_document(rec, alias_index=idx, use_llm=use_llm)
    except Exception as exc:
        logger.warning("[doc-extract] research %s failed: %s", slug, exc)
        return {"ref": f"research:{slug}", "error": str(exc)}


def schedule_research_sync(slug: str) -> None:
    """One bounded background worker; nightly reconciliation recovers process termination."""
    # Single daemon drains coalesced slugs; publishers never wait for embedding/LLM.
    with _publish_lock:
        _publish_pending.add(slug)
        global _publish_running
        if _publish_running:
            return
        _publish_running = True
    threading.Thread(target=_drain_publications, name='kg-publications', daemon=True).start()


def _drain_publications():
    global _publish_running
    while True:
        with _publish_lock:
            if not _publish_pending:
                _publish_running = False
                return
            slug = _publish_pending.pop()
        extract_research_by_slug(slug)


_publish_lock = threading.Lock()
_publish_pending = set()
_publish_running = False
