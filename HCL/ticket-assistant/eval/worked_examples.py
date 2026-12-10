"""Write docs/WORKED_EXAMPLES.md from real pipeline outputs. Owner: RAG member.

Three examples, as the design asks: a clean High-confidence duplicate, a case
where hybrid retrieval beats BM25, and a Low-confidence ticket that escalates.
Each shows input -> classification -> top 3 similar -> recommendation -> evidence.
"""
from __future__ import annotations

import json

from core import config
from backend.pipeline import Resources, analyze_dict
from core.redact import redact
from eval.common import labels, load_split, read_json

DOC = config.ROOT / "docs" / "WORKED_EXAMPLES.md"


def quote(text: str) -> str:
    return "\n".join("> " + ln if ln.strip() else ">" for ln in text.strip().splitlines())


def render(n: int, heading: str, why: str, ticket: dict, a: dict, truth: dict, res: Resources,
           extra: str = "") -> str:
    c = a["classification"]
    rec = a["recommendation"]
    lines = [f"## Example {n}: {heading}", "", why, "",
             f"**Input** ({truth.get('source', 'test ticket')}; PII redacted before processing)", "",
             quote(f"Subject: {redact(ticket['title']).text}\n{redact(ticket['description']).text}"), ""]
    lines += ["**Classification** (calibrated probabilities)", "",
              "| Field | Predicted | Probability | Ground truth |", "|---|---|---|---|"]
    for f in ("category", "subcategory", "priority"):
        lines.append(f"| {f.title()} | {c[f]['label']} | {c[f]['confidence']:.2f} | {truth.get(f, 'n/a')} |")
    if c.get("top_terms"):
        lines += ["", f"Top terms behind the category: {', '.join(f'`{t}`' for t in c['top_terms'])}"]
    lines += ["", "**Top 3 similar tickets**", "",
              "| # | Ticket | Title | Score | Flagged duplicate | Match reason | Same root cause? |",
              "|---|---|---|---|---|---|---|"]
    for i, s in enumerate(a["similar_tickets_raw"][:3], 1):
        same = "yes" if truth.get("group") and s["duplicate_group_id"] == truth["group"] else "no"
        lines.append(f"| {i} | {s['id']} | {s['title']} | {s['score']:.2f} | {'yes' if s['is_duplicate'] else 'no'} | "
                     f"{s['match_reason']} | {same} |")
    if extra:
        lines += ["", extra]
    lines += ["", f"**Recommendation**: {rec['overall_confidence']} confidence, generator `{rec['generator']}`"
                  + (f", P1 human review required" if rec["human_review_required"] else ""), ""]
    lines.append(f"Confidence signals: {'; '.join(rec['reasons'])}.")
    if rec.get("fallback"):
        fb = rec["fallback"]
        lines += ["", f"Escalation: **{fb['to']}**. Ask the user for: {', '.join(fb['ask_for'])}."]
    if rec["paths"]:
        p = rec["paths"][0]
        lines += ["", f"Path 1: *{p['title']}* (backed by {', '.join(p['support'])})", ""]
        for i, s in enumerate(p["steps"], 1):
            lines.append(f"{i}. {s['text']} `[{s['source_id']}]`  \n   Why: {s['why']}")
        if len(rec["paths"]) > 1:
            lines += ["", "Alternative paths: " + "; ".join(f"*{q['title']}*" for q in rec["paths"][1:])]
    else:
        lines += ["", "No path: no resolved ticket or KB article supports a recommendation."]
    lines += ["", "**Evidence excerpts**", ""]
    seen = set()
    for p in rec["paths"][:1]:
        for s in p["steps"]:
            sid = s["source_id"]
            if sid in seen:
                continue
            seen.add(sid)
            if sid.startswith("KB-"):
                k = res.kb_lookup[sid]
                lines.append(f"- **{sid}** {k['title']}: cause: {k['cause']}")
            else:
                d = res.retriever.docs[res.retriever.id_to_idx[sid]]
                lines.append(f"- **{sid}** ({d['status']}, {d['created_at'][:10]}): \"{d['resolution_notes']}\"")
    if not seen:
        for s in a["similar_tickets_raw"][:2]:
            lines.append(f"- **{s['id']}** (top match, not used as evidence): {s['short_summary']}")
    return "\n".join(lines) + "\n"


def main() -> None:
    res = Resources.load()
    lab = labels()
    test = {t["ticket_id"]: t for t in load_split("test")}
    preds = read_json("test_predictions.json")
    retr = read_json("retrieval_per_query.json") or []
    probes_rank = read_json("retrieval_probes.json") or []
    probes = json.loads((config.ROOT / "eval" / "paraphrase_probes.json").read_text(encoding="utf-8"))

    def truth_of(t: dict, src: str = "test ticket") -> dict:
        return {"category": t["category"], "subcategory": t["subcategory"], "priority": t["priority"],
                "group": t.get("duplicate_group_id"), "source": f"{src} {t['ticket_id']}"}

    # 1. clean High-confidence duplicate (prefer the SAP SSO root cause from the design doc)
    highs = [p for p in preds if p["confidence"] == "High" and p["top1_true_duplicate"] and p["kind"] == "variant"]
    ex1 = next((p for p in highs if lab[p["ticket_id"]]["template_id"] == "T07"), highs[0])
    t1 = test[ex1["ticket_id"]]
    a1 = analyze_dict({"title": t1["title"], "description": t1["description"], "ticket_id": t1["ticket_id"]}, res)

    # 2. hybrid beats BM25: hand-written paraphrase probes, prefer a Medium one
    cands = []
    for pq, rk in zip(probes, probes_rank):
        b, h = rk.get("bm25_first_dup_rank") or 99, rk.get("hybrid_rerank_first_dup_rank") or 99
        if h < b:
            a = analyze_dict({"title": pq["title"], "description": pq["description"]}, res)
            cands.append((pq, rk, a))
    cands.sort(key=lambda x: (x[2]["recommendation"]["overall_confidence"] != "Medium",
                              x[2]["recommendation"]["overall_confidence"] == "Low"))
    pq2, rk2, a2 = cands[0]
    tmpl_doc = next(d for d in res.retriever.docs if d.get("duplicate_group_id") == pq2["group"])
    truth2 = {"category": tmpl_doc["category"], "subcategory": tmpl_doc["subcategory"], "priority": "not labelled",
              "group": pq2["group"], "source": "hand-written paraphrase probe"}
    cmp_table = ("**Retrieval comparison**: rank of the first true duplicate (lower is better)\n\n"
                 "| BM25 | Dense | Hybrid (RRF) | Hybrid + rerank |\n|---|---|---|---|\n"
                 f"| {rk2['bm25_first_dup_rank']} | {rk2['dense_first_dup_rank']} | {rk2['hybrid_first_dup_rank']} | "
                 f"{rk2['hybrid_rerank_first_dup_rank']} |")
    conf2 = a2["recommendation"]["overall_confidence"]
    why2 = ("The design asks for a Medium case where hybrid retrieval beats BM25. "
            + ("This one landed at Medium." if conf2 == "Medium" else
               f"After threshold tuning Medium is rare on this data; this probe landed at **{conf2}**, reported as is.")
            + " The wording avoids the template's phrases, so keyword overlap alone ranks the true duplicates lower.")

    # 3. Low-confidence ticket that escalates correctly (a vague ticket from the test split)
    lows = [p for p in preds if p["confidence"] == "Low" and p["kind"] == "general"]
    ex3 = next((p for p in lows if lab[p["ticket_id"]]["subcategory"] == "Needs triage"), lows[0])
    t3 = test[ex3["ticket_id"]]
    a3 = analyze_dict({"title": t3["title"], "description": t3["description"], "ticket_id": t3["ticket_id"]}, res)

    versions = res.versions()
    doc = [
        "# Worked examples",
        "",
        "Generated by `python -m eval.worked_examples` from real pipeline output. Backends in this run: "
        f"dense encoder `{versions['dense_encoder']}`, reranker `{versions['reranker']}`, LLM `{versions['llm']}`. "
        "With no LLM key the recommender uses its extractive fallback: each step is a recorded fix copied verbatim "
        "from a resolved ticket (past tense) or a KB step, and every step cites its source.",
        "",
        render(1, "High confidence, clean duplicate",
               "A paraphrase of a known root cause, with the exact error code. Retrieval finds several resolved "
               "duplicates that share one fix, so all three confidence signals clear their thresholds.",
               t1, a1, truth_of(t1), res),
        render(2, "Hybrid retrieval beats BM25", why2, pq2, a2, truth2, res, extra=cmp_table),
        render(3, "Low confidence, escalates with questions",
               "A vague ticket. The classifier files it under General / Needs triage and no resolved ticket covers it, "
               "so the gate returns Low, routes it to L2 and lists what to ask the user.",
               t3, a3, truth_of(t3), res),
    ]
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(doc), encoding="utf-8", newline="\n")
    print(f"wrote {DOC.relative_to(config.ROOT)}: {ex1['ticket_id']} ({a1['recommendation']['overall_confidence']}), "
          f"probe {pq2['group']} ({conf2}), {ex3['ticket_id']} ({a3['recommendation']['overall_confidence']})")


if __name__ == "__main__":
    main()
