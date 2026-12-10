"""python -m rag  ->  run the RAG module alone on the recorded scenarios in core/fixtures/.

Summarizer -> recommender (LLM, or the extractive fallback) -> confidence gate,
with the classification and retrieval outputs read from fixtures. Nothing from
classification/, retrieval/ or backend/ is imported, so this works while those
modules are being built or rewritten. Contract violations are reported.
"""
from __future__ import annotations

import sys

from core import config, llm
from core.interfaces import check_gate, check_recommendation
from core.redact import redact
from core.samples import scenarios
from rag import confidence, recommender, summarizer


def main() -> int:
    th = config.load_thresholds()
    print(f"thresholds: {'tuned' if config.CONFIDENCE_JSON.exists() else 'design defaults'}; "
          f"LLM {'on: ' + config.LLM_MODEL if llm.available() else 'off (extractive fallbacks)'}")
    problems = 0
    for name, sc in scenarios().items():
        t = sc["ticket"]
        title, desc = redact(t["title"]).text, redact(t["description"]).text
        summary = summarizer.summarize(title, desc, already_redacted=True)
        rec = recommender.recommend(title, desc, sc["similar"], sc["kb"], role="analyst")
        sig = confidence.signals(sc["classification"], sc["similar"], rec["llm_category"], th)
        gate = confidence.gate(sig, th, f"{title}\n{desc}")
        retrieved = {s["id"] for s in sc["similar"]} | {k["id"] for k in sc["kb"]}
        errs = check_recommendation(rec, retrieved) + check_gate(gate)
        problems += len(errs)

        print(f"\n=== {name}: {t['title']}")
        print(f"summary   [{summary.generator}] {summary.short}")
        print(f"gate      {gate['level']}" + ("  (P1: human review)" if gate["human_review_required"] else "")
              + f"  - {'; '.join(gate['reasons'])}")
        if gate["fallback"]:
            print(f"escalate  {gate['fallback']['to']}; ask for {', '.join(gate['fallback']['ask_for'])}")
        print(f"recommend [{rec['generator']}] {len(rec['paths'])} path(s), {rec['dropped']} step(s) dropped")
        for p in rec["paths"][:1]:
            for i, s in enumerate(p.steps, 1):
                print(f"   {i}. {s.text}  [{s.source_id}]")
        for e in errs:
            print(f"CONTRACT  {e}")
    print(f"\n{'all outputs match core/interfaces.py' if not problems else f'{problems} contract problem(s)'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
