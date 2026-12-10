"""Generate evidence-backed worked examples -> reports/WORKED_EXAMPLES.md
Run:  python scripts/make_examples.py
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import config as C  # noqa: E402
from app.engine import Engine  # noqa: E402


def pick(test, cond):
    return next(t for t in test if cond(t))


def section(n, heading, why, t, r, role):
    c, conf, paths = r["classification"], r["confidence"], r["recommendation"]["paths"]
    L = [f"## Example {n}: {heading}\n", f"_{why}_\n", "### Input ticket\n",
         f"| Field | Value |\n|---|---|\n| Test id | {t['ticket_id']} |\n| Title | {r['input']['title']} |\n"
         f"| Description (after PII redaction) | {r['input']['description']} |\n| Service | {t.get('service') or '(not given)'} |\n"
         f"| Environment | {t.get('environment')} |\n| Viewer role | {role} |\n"]
    if t.get("subcategory"):
        L.append(f"Ground truth (synthetic label): **{t['category']} / {t['subcategory']} / {t['priority']}**, root cause {t['root_cause_id']}"
                 f"{', incident ' + t['incident_id'] if t['incident_id'] else ''}.\n")
    else:
        L.append(f"Ground truth: adversarial ticket ({t['adversarial_type']}) - expected LOW confidence / escalation.\n")
    if r["pii_redacted"]:
        L.append(f"PII redacted before processing: {', '.join(r['pii_redacted'])}.\n")
    L.append("### Classification\n")
    L.append(f"| | Prediction | Confidence |\n|---|---|---|\n| Category | {c['category']} | {c['category_confidence']} |\n"
             f"| Subcategory | {c['subcategory']} | {c['subcategory_confidence']} |\n| Priority | {c['priority']} | {c['priority_confidence']} |\n")
    L.append(f"Driven by terms: {', '.join(c['explanation_terms']) or '-'}. Priority rationale: {c['priority_rationale']}.\n")
    L.append("### Similar historical tickets (top 5)\n")
    L.append("| Ticket | Title | Match | Score (lex/sem) | Subcategory | Why |\n|---|---|---|---|---|---|")
    for m in r["similar_tickets"][:5]:
        L.append(f"| {m['ticket_id']} | {m['title']} | {m['match_type']} | {m['score']} ({m['lexical']}/{m['semantic']}) | "
                 f"{m['subcategory']} | {'; '.join(m['reasons'][:3])} |")
    if r["hidden_restricted_matches"]:
        L.append(f"\n{r['hidden_restricted_matches']} confidential ticket(s) were excluded from retrieval for role `{role}`.")
    L.append(f"\n### Confidence & action\n\n**{conf['level']}** ({conf['score']}) -> `{conf['action']}`. "
             f"Components: {conf['components']}. Flags: {', '.join(conf['flags']) or 'none'}.\n")
    for x in conf["reasons"]:
        L.append(f"- {x}")
    if conf.get("escalation"):
        L.append(f"\nEscalation: route to **{conf['escalation']['route_to']}**. {conf['escalation']['note']}")
    if conf["clarifying_questions"]:
        L.append("\nClarifying questions: " + " / ".join(conf["clarifying_questions"]))
    L.append("\n### Recommended resolution\n")
    if not paths:
        L.append("No supported resolution path.\n")
    for p in paths[:2]:
        tag = " _(withheld - reference only)_" if p.get("withheld") else ""
        L.append(f"**{p['path_id']} - {p['summary']}**{tag}  \nSupport: {p['support_count']} resolved tickets, evidence share "
                 f"{p['support_share']}, KB {p['kb_id'] or '-'}, typical resolution {p['avg_historical_resolution_hours']}h, route {p['assignment_group']}.\n")
        for i, s in enumerate(p["steps"], 1):
            L.append(f"{i}. {s}")
        L.append("\n| Source | Excerpt | Why it supports this |\n|---|---|---|")
        for e in p["evidence"][:4]:
            L.append(f"| {e['source_type']} {e['source_id']} | {e['excerpt'][:150]} | {e['reason']} |")
        L.append("")
    return "\n".join(L)


def main():
    eng = Engine(store=None)
    test = list(csv.DictReader(open(C.DATA_DIR / "test_tickets.csv", encoding="utf-8")))
    ex = [
        ("Live incident - duplicate detection",
         "A ticket raised during an ongoing VPN capacity incident should be linked to the tickets already raised for it.",
         pick(test, lambda t: t["incident_id"] and t["root_cause_id"] == "RC12"), "L1_analyst"),
        ("Keyword trap - 'password' that is not a password reset",
         "Outlook password prompts share vocabulary with Password Reset / Account Lockout tickets but need a different fix.",
         pick(test, lambda t: t["root_cause_id"] == "RC20" and "password" in (t["title"] + t["description"]).lower()), "L1_analyst"),
        ("SSO / SAML failure with a specific error string",
         "Application login errors that are actually an identity-provider certificate problem.",
         pick(test, lambda t: t["root_cause_id"] == "RC09"), "L1_analyst"),
        ("Low confidence - multiple issues in one ticket",
         "Contradictory evidence must not produce a confident answer.",
         pick(test, lambda t: t["adversarial_type"] == "contradictory"), "L1_analyst"),
        ("Fallback - vague ticket",
         "Too little information: the assistant asks clarifying questions instead of guessing.",
         pick(test, lambda t: t["title"] == "Help"), "L1_analyst"),
    ]
    out = ["# Worked examples (auto-generated by `scripts/make_examples.py`)\n",
           "All tickets are synthetic held-out test tickets; none of them is in the retrieval index.\n"]
    for i, (h, why, t, role) in enumerate(ex, 1):
        r = eng.analyze(t, role=role, persist=False, use_llm=False)
        out.append(section(i, h, why, t, r, role))
    (C.REPORTS_DIR / "WORKED_EXAMPLES.md").write_text("\n\n".join(out))
    print("wrote reports/WORKED_EXAMPLES.md")


if __name__ == "__main__":
    main()
