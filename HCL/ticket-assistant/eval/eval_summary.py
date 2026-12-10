"""Summary quality. Owner: RAG member.

Summarizes the test tickets live (LLM, or the extractive fallback) and compares
them with the reference summaries from to_json.py using ROUGE-L. ROUGE only
measures overlap; the human 1-3 faithfulness rating (sheet written here) is the
real test for invented facts.
"""
from __future__ import annotations

import csv

import numpy as np
from rouge_score import rouge_scorer

from rag import summarizer
from core.redact import redact
from eval.common import RESULTS, load_split, write_json


def main() -> None:
    test = load_split("test")
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rows, s_f, l_f = [], [], []
    gens = {}
    for i in range(0, len(test), 10):
        batch = test[i:i + 10]
        sums = summarizer.summarize_batch(
            [{"id": t["ticket_id"], "title": redact(t["title"]).text, "description": redact(t["description"]).text}
             for t in batch], already_redacted=True)
        for t, s in zip(batch, sums):
            rs = sc.score(t["short_summary"], s.short)["rougeL"].fmeasure
            rl = sc.score(t["long_summary"], s.long)["rougeL"].fmeasure
            s_f.append(rs)
            l_f.append(rl)
            gens[s.generator] = gens.get(s.generator, 0) + 1
            rows.append({"ticket_id": t["ticket_id"], "generator": s.generator, "rougeL_short": round(rs, 3),
                         "rougeL_long": round(rl, 3), "generated_short": s.short, "reference_short": t["short_summary"],
                         "generated_long": s.long, "reference_long": t["long_summary"]})
    out = {"n": len(rows), "generators": gens,
           "rougeL_short_f1": round(float(np.mean(s_f)), 4), "rougeL_long_f1": round(float(np.mean(l_f)), 4),
           "reference_source": "generator facts (to_json.py --summaries auto, no LLM in this build)",
           "note": "Reference summaries describe what each ticket states; the extractive fallback copies the "
                   "title and first two sentences, so ROUGE here measures the fallback, not an LLM."}
    write_json("summary_rouge.json", out)
    with open(RESULTS / "summary_faithfulness_sheet.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["ticket_id", "generated_short", "generated_long", "faithfulness_1to3", "invented_fact_yes_no", "notes"])
        for r in rows[:20]:
            w.writerow([r["ticket_id"], r["generated_short"], r["generated_long"], "", "", ""])
    with open(RESULTS / "summary_rouge_per_ticket.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"ROUGE-L F1 short {out['rougeL_short_f1']:.3f}, long {out['rougeL_long_f1']:.3f} "
          f"over {out['n']} test tickets; generators {gens}")


if __name__ == "__main__":
    main()
