"""FR-03, FR-04 grounded recommender (RAG). Owner: RAG member.

The LLM gets the ticket plus the top 5 resolved tickets and top 2 KB articles
and must return JSON in which each step names a source_id, an excerpt and a
reason. A post-check drops any step whose source_id was not in the retrieved
set and replaces any excerpt that is not really in the source with the source's
own text. If the LLM is unavailable or fails, the extractive fallback shows the
top matches' recorded resolutions verbatim, each step cited.
"""
from __future__ import annotations

import re
from typing import Optional

from core import config, llm
from core.schemas import (LLMRecommendation, RecommendationStep, ResolutionPath)

REC_SYSTEM = (
    "You are an L2 IT support engineer. Recommend resolution steps for a new ticket using ONLY the "
    "retrieved resolved tickets and knowledge-base articles provided. Every step must cite exactly one "
    "source_id from the list and quote a short excerpt copied from that source. If the sources do not "
    "support a step, leave the step out."
)

REC_INSTRUCTIONS = """Return JSON with this shape:
{"category": "<your best category from: Access, Application, Network, Email & Collaboration, Hardware,
  Infrastructure & Config, General / Service request>",
 "paths": [
   {"title": "<short name of this resolution path>",
    "steps": [{"text": "<imperative step>", "source_id": "<one id from SOURCES>",
               "excerpt": "<words copied from that source>", "why": "<why this applies to the new ticket>"}]}
 ]}
Give 1 to 3 paths, most likely first, 2 to 5 steps each. Use only ids that appear in SOURCES."""

_BOILERPLATE = re.compile(r"^(user confirmed working|user confirmed it worked|closed after confirmation from the user|"
                          r"monitored for 24h with no recurrence)\.?$", re.I)
_PREFIX = re.compile(r"^(fix|resolution|l2)\s*:\s*", re.I)


def split_resolution(notes: str) -> list[str]:
    """'Fix: Revoked X; cleared Y. User confirmed working.' -> ['Revoked X', 'Cleared Y']"""
    notes = _PREFIX.sub("", notes.strip())
    parts = re.split(r";\s*|(?<=\.)\s+(?=[A-Z])", notes)
    out = []
    for p in parts:
        p = p.strip().rstrip(".").strip()
        if not p or _BOILERPLATE.match(p):
            continue
        out.append(p[:1].upper() + p[1:])
    return out


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower())


def _overlap(a: str, b: str) -> float:
    ta, tb = set(_norm(a).split()), set(_norm(b).split())
    return len(ta & tb) / max(1, min(len(ta), len(tb)))


def _source_texts(resolved: list[dict], kbs: list[dict]) -> dict[str, str]:
    src = {}
    for t in resolved:
        src[t["id"]] = f"{t['title']}. {t.get('short_summary', '')} Resolution: {t.get('resolution_notes', '')}"
    for k in kbs:
        src[k["id"]] = f"{k['title']}. {k.get('excerpt', '')} " + " ".join(k.get("steps", []))
    return src


def _best_sentence(source: str, query: str) -> str:
    sents = [s.strip() for s in re.split(r"(?<=[.;])\s+", source) if s.strip()]
    return max(sents, key=lambda s: _overlap(s, query)) if sents else source[:160]


def usable_sources(similar: list[dict], role: str) -> list[dict]:
    """Top resolved tickets the recommender may cite (restricted ones only for privileged roles)."""
    out = []
    for s in similar:
        if s["status"] not in ("Resolved", "Closed") or not s.get("resolution_notes"):
            continue
        if s["score"] < config.MIN_EVIDENCE_SCORE:
            continue  # too weak to cite
        if s.get("restricted") and role != "privileged":
            continue
        out.append(s)
        if len(out) >= config.TOP_RESOLVED_FOR_RAG:
            break
    return out


# ------------------------------------------------------------------ LLM path
def build_prompt(title: str, description: str, resolved: list[dict], kbs: list[dict]) -> str:
    lines = ["NEW TICKET", f"Title: {title}", f"Description: {description}", "", "SOURCES"]
    for t in resolved:
        lines.append(f"[{t['id']}] resolved ticket (similarity {t['score']:.2f}): {t['title']}\n"
                     f"  Summary: {t.get('short_summary', '')}\n  Resolution: {t.get('resolution_notes', '')}")
    for k in kbs:
        steps = " ".join(f"({i}) {s}" for i, s in enumerate(k.get("steps", []), 1))
        lines.append(f"[{k['id']}] KB article: {k['title']}\n  Cause: {k.get('excerpt', '')}\n  Steps: {steps}")
    return "\n".join(lines) + "\n\n" + REC_INSTRUCTIONS


def post_check(obj: LLMRecommendation, resolved: list[dict], kbs: list[dict]) -> tuple[list[ResolutionPath], int]:
    """Drop steps citing ids that were not retrieved; ground every excerpt in its real source."""
    src = _source_texts(resolved, kbs)
    dropped = 0
    paths: list[ResolutionPath] = []
    for p in obj.paths[:3]:
        steps = []
        for s in p.steps:
            sid = s.source_id.strip().strip("[]")
            if sid not in src:
                dropped += 1
                continue
            excerpt = s.excerpt.strip()
            if not excerpt or _norm(excerpt) not in _norm(src[sid]):
                excerpt = _best_sentence(src[sid], s.text)  # show what the source really says
            steps.append(RecommendationStep(text=s.text.strip(), source_id=sid, excerpt=excerpt[:300],
                                            why=s.why.strip()))
        if steps:
            support = sorted({st.source_id for st in steps})
            paths.append(ResolutionPath(title=p.title.strip() or "Resolution", steps=steps, support=support))
    return paths, dropped


def llm_recommend(title: str, description: str, resolved: list[dict], kbs: list[dict]):
    obj, meta = llm.complete_json(build_prompt(title, description, resolved, kbs), _LLMRec, system=REC_SYSTEM,
                                  purpose="recommend")
    if obj is None:
        return None, 0, None, meta
    paths, dropped = post_check(obj, resolved, kbs)
    return paths, dropped, getattr(obj, "category", None), meta


class _LLMRec(LLMRecommendation):
    category: Optional[str] = None


# ------------------------------------------------------------------ extractive fallback
def _family(t: dict) -> str:
    return t.get("kb_id") or t.get("duplicate_group_id") or t["id"]


def extractive_recommend(resolved: list[dict], kbs: list[dict], kb_lookup: dict) -> list[ResolutionPath]:
    families: dict[str, list[dict]] = {}
    for t in resolved:
        families.setdefault(_family(t), []).append(t)
    kb_ids = {k["id"]: k for k in kbs}
    paths = []
    for fam, members in sorted(families.items(), key=lambda kv: -max(m["score"] for m in kv[1]))[:3]:
        top = max(members, key=lambda m: m["score"])
        others = [m["id"] for m in members if m["id"] != top["id"]]
        dup = "duplicate" if top.get("is_duplicate") else "similar"
        why_base = f"recorded fix on a {dup} resolved ticket (score {top['score']:.2f}; {top['match_reason']})"
        if others:
            why_base += f"; same fix family as {', '.join(others[:3])}"
        steps = [RecommendationStep(text=c, source_id=top["id"], excerpt=c, why=why_base)
                 for c in split_resolution(top["resolution_notes"])]
        kb = kb_ids.get(fam) or kb_lookup.get(fam)
        if kb and fam in kb_ids:  # only cite KB articles that were retrieved
            for s in kb["steps"]:
                if all(_overlap(s, st.text) < 0.6 for st in steps):
                    steps.append(RecommendationStep(text=s, source_id=kb["id"], excerpt=s,
                                                    why=f"step from {kb['id']} ({kb['title']})"))
        title = kb["title"] if kb else (top.get("short_summary") or top["title"])
        support = [m["id"] for m in members] + ([kb["id"]] if kb and fam in kb_ids else [])
        if steps:
            paths.append(ResolutionPath(title=title, steps=steps, support=support))
    return paths


def recommend(title: str, description: str, similar: list[dict], kbs: list[dict], role: str,
              kb_lookup: Optional[dict] = None) -> dict:
    """Returns {paths, generator, dropped, llm_category, sources}."""
    resolved = usable_sources(similar, role)
    kb_lookup = kb_lookup or {}
    if not resolved:
        kbs = []  # KB scores are relative; without any supporting ticket a KB match is not evidence
    llm_dropped, llm_cat = 0, None
    if llm.available() and (resolved or kbs):
        paths, dropped, llm_cat, meta = llm_recommend(title, description, resolved, kbs)
        if paths:
            return {"paths": paths, "generator": "llm", "dropped": dropped, "llm_category": llm_cat,
                    "sources": [t["id"] for t in resolved] + [k["id"] for k in kbs], "llm_meta": meta}
        llm_dropped = dropped  # every step was uncited: fall back, but still count the drops
    paths = extractive_recommend(resolved, kbs, kb_lookup)
    return {"paths": paths, "generator": "extractive", "dropped": llm_dropped, "llm_category": llm_cat,
            "sources": [t["id"] for t in resolved] + [k["id"] for k in kbs]}
