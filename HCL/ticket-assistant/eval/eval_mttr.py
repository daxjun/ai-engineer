"""MTTR (FR-09), stated openly as a projection. Owner: backend member.

Baseline per category from historical tickets (train + val). Projected assisted
MTTR on the test split at 30/50/70% reduction of the diagnosis share. Requires
eval_fallback.py to have written test_predictions.json.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from backend import mttr  # noqa: E402
from eval.common import RESULTS, load_split, read_json, write_json  # noqa: E402


def main() -> None:
    hist = load_split("train") + load_split("val")
    preds = read_json("test_predictions.json")
    if not preds:
        raise SystemExit("run eval.eval_fallback first")
    out = {"baseline_historical": mttr.baseline(hist), "projection_test": mttr.project(preds)}
    write_json("mttr.json", out)

    pc = out["projection_test"]["by_category"]
    cats = [c for c in pc if c != "_all"]
    short = [c.replace("General / Service request", "General").replace("Email & Collaboration", "Email & Collab")
             .replace("Infrastructure & Config", "Infra & Config") for c in cats]
    y = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    base = [pc[c]["baseline_mean_h"] for c in cats]
    ax.barh(y - 0.2, base, height=0.36, color="#257de0", label="Baseline (test tickets)")
    lo = [pc[c]["assisted_mean_h_70"] for c in cats]
    hi = [pc[c]["assisted_mean_h_30"] for c in cats]
    mid = [pc[c]["assisted_mean_h_50"] for c in cats]
    ax.barh(y + 0.2, mid, height=0.36, color="#f47230", label="Assisted, projected (50%)")
    ax.errorbar(mid, y + 0.2, xerr=[np.subtract(mid, lo), np.subtract(hi, mid)], fmt="none", ecolor="#191919",
                elinewidth=1, capsize=2, label="30-70% range")
    ax.set_yticks(y, short, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Mean time to resolve (hours)", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    a = pc["_all"]
    ax.set_title(f"MTTR by category: projected, not measured (all: {a['baseline_mean_h']:.1f} h -> "
                 f"{a['assisted_mean_h_70']:.1f}-{a['assisted_mean_h_30']:.1f} h)", fontsize=9, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.01, 0.01, "Assumes diagnosis = 40% of handling time; only true-duplicate, High/Medium tickets are "
             "assisted. Synthetic data.", fontsize=6.5, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(RESULTS / "mttr_projection.png")
    plt.close(fig)
    print(f"baseline (history) {out['baseline_historical']['_all']['mean_h']} h; test baseline {a['baseline_mean_h']} h -> "
          f"assisted {a['assisted_mean_h_70']}-{a['assisted_mean_h_30']} h ({a['reduction_pct_30']}-{a['reduction_pct_70']}% "
          f"reduction); {a['eligible']}/{a['n']} eligible")


if __name__ == "__main__":
    main()
