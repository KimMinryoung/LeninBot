"""A glossary term's description: one-sentence blurb + the definition after it.

Mirror of frontend data/commulingo/term-blurb.js (composeTermText,
termDescription) and event-blurb.js (blurbProblem); keep the rules in step.
Since frontend migration 390 a term carries ``blurb`` {ko, en}, the sentence
that says what the thing is, and ``definition`` holds only the summary that
follows it. The two never overlap, so the whole description is
blurb + ' ' + definition, and this module is the one place in leninbot that
joins them or checks a blurb: every reader that summarizes, classifies or
compares "the description" goes through it. A term without a blurb reads as
its definition alone, exactly as before the column existed.
"""
from __future__ import annotations

import re

LANGS = ("ko", "en")
BLURB_MAX = {"ko": 100, "en": 220}
# The definition ceiling caps blurb + ' ' + definition together (frontend
# term-editorial-contract.json limits.definition).
DESCRIPTION_MAX = {"ko": 400, "en": 900}

# Writer guidance, in general terms (prompts and tool schemas quote it).
TERM_BLURB_GUIDE = (
    "blurb {ko, en}: the one-sentence definition shown in bold at the top of the term page, in link "
    "previews and on the term list. It says what the thing is, in any sentence form. One line, one "
    f"sentence, a statement (no question), at most {BLURB_MAX['ko']} Korean / {BLURB_MAX['en']} English "
    "characters, both languages or neither. `definition` holds only the summary that follows it: the "
    "page shows the blurb and then the definition, so the definition never repeats or paraphrases "
    f"the blurb's sentence. The {DESCRIPTION_MAX['ko']} Korean / {DESCRIPTION_MAX['en']} English "
    "ceiling applies to blurb + definition together. Writing or rewriting a description means "
    "sending both: the blurb and the definition after it."
)

_SECOND_SENTENCE = {"ko": re.compile(r"[가-힣0-9)」』\]][.!]\s+\S"),
                    "en": re.compile(r"[a-z]{2}[.!]\s+[A-Z]")}


def _text(value) -> str:
    if isinstance(value, list):
        value = " ".join(str(v or "") for v in value)
    return str(value or "").strip()


def _pair(value, lang: str) -> str:
    return _text(value.get(lang) if isinstance(value, dict) else value)


def compose_term_text(blurb, definition) -> str:
    """blurb + ' ' + definition, either part possibly empty."""
    return " ".join(part for part in (_text(blurb), _text(definition)) if part)


def term_description(term: dict | None) -> dict[str, str]:
    """The whole description {ko, en} of a term in the editorial shape
    ({blurb: {ko, en}, definition: {ko, en}}; list values are joined)."""
    term = term or {}
    return {lang: compose_term_text(_pair(term.get("blurb"), lang), _pair(term.get("definition"), lang))
            for lang in LANGS}


def row_description(row: dict, lang: str) -> str:
    """The whole description of a dataset row (blurb_ko/definition_ko columns)."""
    return compose_term_text(row.get(f"blurb_{lang}"), row.get(f"definition_{lang}"))


def blurb_problem(text, lang: str) -> str:
    """'' when the blurb is acceptable (or empty), else what is wrong."""
    value = str(text or "")
    if not value.strip():
        return ""
    if "\n" in value:
        return "one line, no line breaks"
    if len(value) > BLURB_MAX[lang]:
        return f"at most {BLURB_MAX[lang]} characters (has {len(value)})"
    if _SECOND_SENTENCE[lang].search(value.strip()):
        return "one sentence only"
    if "?" in value:
        return "a statement, not a question"
    return ""


def merged_description(fields: dict, current: dict | None = None) -> dict:
    """{blurb, definition} after the edit: each sent language replaces the
    stored one, as the frontend store merges them."""
    current = current or {}
    merged = {}
    for field in ("blurb", "definition"):
        stored = current.get(field) if isinstance(current.get(field), dict) else {}
        sent = fields.get(field) if isinstance(fields.get(field), dict) else {}
        merged[field] = {lang: _text(sent[lang] if lang in sent else stored.get(lang)) for lang in LANGS}
    return merged


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().rstrip(".!").strip().casefold()


def term_description_problem(fields: dict, current: dict | None = None) -> str:
    """'' when an edit's blurb/definition follow the rules, else the reason.

    Applies only when the edit sends blurb or definition. Beyond the store's
    checks (blurb form, both languages or neither, the shared ceiling), a
    leninbot writer that touches the description leaves a blurb behind and
    does not repeat the blurb's sentence in the definition.
    """
    if not any(key in fields for key in ("blurb", "definition")):
        return ""
    merged = merged_description(fields, current)
    blurb, definition = merged["blurb"], merged["definition"]
    problems = []
    if "blurb" in fields:
        for lang in LANGS:
            problem = blurb_problem(blurb[lang], lang)
            if problem:
                problems.append(f"blurb.{lang}: {problem}")
    if bool(blurb["ko"]) != bool(blurb["en"]):
        problems.append("blurb needs both languages or neither")
    elif not blurb["ko"]:
        problems.append("blurb is missing: write the description as a one-sentence blurb (what the thing is) "
                        "plus the definition that follows it")
    for lang in LANGS:
        text = compose_term_text(blurb[lang], definition[lang])
        if len(text) > DESCRIPTION_MAX[lang]:
            problems.append(f"definition.{lang} (with the blurb) is {len(text)} characters, over the "
                            f"{DESCRIPTION_MAX[lang]} limit by {len(text) - DESCRIPTION_MAX[lang]}")
        if blurb[lang] and definition[lang] and _norm(blurb[lang]) in _norm(definition[lang]):
            problems.append(f"definition.{lang} repeats the blurb's sentence; the page shows the blurb first, "
                            "so the definition holds only what follows it")
    if not all(compose_term_text(blurb[lang], definition[lang]) for lang in LANGS):
        problems.append("definition requires both languages (a blurb alone counts)")
    return "; ".join(problems)
