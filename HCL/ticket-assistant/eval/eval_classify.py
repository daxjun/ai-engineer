"""Classification quality (FR-01). Owner: classification member.

Macro-F1 per field on the test split, confusion matrices, and P1 misses
(P1 -> P2/P3) reported separately with raw counts because test has only 15 P1
tickets. Also checks calibration (expected calibration error, reliability plot),
because the confidence gate relies on these probabilities.
"""
from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score  # noqa: E402

from classification import FIELDS, TicketClassifier, ticket_text  # noqa: E402
from eval.common import RESULTS, load_split, write_json  # noqa: E402


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> tuple[float, list]:
    edges = np.linspace(0, 1, bins + 1)
    total, rows = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        gap = abs(conf[m].mean() - correct[m].mean())
        total += gap * m.sum() / len(conf)
        rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()), "mean_conf": round(float(conf[m].mean()), 3),
                     "accuracy": round(float(correct[m].mean()), 3)})
    return float(total), rows


def plot_confusion(cm: np.ndarray, labels: list[str], title: str, path) -> None:
    short = [l.replace("General / Service request", "General").replace("Email & Collaboration", "Email & Collab")
             .replace("Infrastructure & Config", "Infra & Config") for l in labels]
    fig, ax = plt.subplots(figsize=(1.0 + 0.75 * len(labels), 0.8 + 0.65 * len(labels)), dpi=150)
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), short, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), short, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "#191919")
    ax.set_xlabel("Predicted", fontsize=9)
    ax.set_ylabel("True", fontsize=9)
    ax.set_title(title, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    test = load_split("test")
    clf = TicketClassifier.load()
    texts = [ticket_text(t["title"], t["description"]) for t in test]
    preds = clf.predict(texts)
    out = {"n_test": len(test), "fields": {}}
    for f in FIELDS:
        y = [t[f] for t in test]
        p = [x[f]["label"] for x in preds]
        labels = sorted(set(y) | set(p), key=lambda s: (s[0] != "P", s))
        out["fields"][f] = {"macro_f1": round(f1_score(y, p, average="macro"), 4),
                            "accuracy": round(accuracy_score(y, p), 4)}
        rep = classification_report(y, p, labels=labels, output_dict=True, zero_division=0)
        with open(RESULTS / f"classify_report_{f}.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["label", "precision", "recall", "f1", "support"])
            for l in labels:
                r = rep[l]
                w.writerow([l, round(r["precision"], 3), round(r["recall"], 3), round(r["f1-score"], 3), int(r["support"])])
        if f in ("category", "priority"):
            cm = confusion_matrix(y, p, labels=labels)
            plot_confusion(cm, labels, f"{f.title()} confusion matrix (test, n={len(test)})", RESULTS / f"confusion_{f}.png")
            out["fields"][f]["confusion"] = {"labels": labels, "matrix": cm.tolist()}
        conf = np.array([x[f]["confidence"] for x in preds])
        correct = np.array([a == b for a, b in zip(y, p)], dtype=float)
        e, rows = ece(conf, correct)
        out["fields"][f]["ece"] = round(e, 4)
        out["fields"][f]["reliability"] = rows

    # P1 is the operationally important class: report raw counts.
    y = [t["priority"] for t in test]
    p = [x["priority"]["label"] for x in preds]
    p1 = [(a, b) for a, b in zip(y, p) if a == "P1"]
    out["p1"] = {"n": len(p1), "recalled": sum(b == "P1" for _, b in p1),
                 "missed_as": {k: sum(b == k for _, b in p1) for k in ("P2", "P3", "P4")},
                 "false_p1": sum(1 for a, b in zip(y, p) if b == "P1" and a != "P1")}
    p1_tickets = [{"ticket_id": t["ticket_id"], "title": t["title"], "predicted": x["priority"]["label"],
                   "confidence": x["priority"]["confidence"]}
                  for t, x in zip(test, preds) if t["priority"] == "P1" and x["priority"]["label"] != "P1"]
    out["p1"]["misses"] = p1_tickets

    # Category errors, for the error analysis section.
    out["category_errors"] = [{"ticket_id": t["ticket_id"], "title": t["title"], "true": t["category"],
                               "predicted": x["category"]["label"], "confidence": x["category"]["confidence"]}
                              for t, x in zip(test, preds) if t["category"] != x["category"]["label"]]

    # Reliability plot for category.
    rows = out["fields"]["category"]["reliability"]
    fig, ax = plt.subplots(figsize=(4, 3.2), dpi=150)
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls="--")
    ax.plot([r["mean_conf"] for r in rows], [r["accuracy"] for r in rows], marker="o", color="#257de0", lw=2, ms=6)
    ax.set_xlabel("Mean predicted probability", fontsize=9)
    ax.set_ylabel("Observed accuracy", fontsize=9)
    ax.set_title(f"Category calibration (ECE {out['fields']['category']['ece']:.3f})", fontsize=10, loc="left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "calibration_category.png")
    plt.close(fig)

    write_json("classify.json", out)
    for f in FIELDS:
        print(f"{f:12s} macro-F1 {out['fields'][f]['macro_f1']:.3f}  acc {out['fields'][f]['accuracy']:.3f}  "
              f"ECE {out['fields'][f]['ece']:.3f}")
    print(f"P1: {out['p1']['recalled']}/{out['p1']['n']} recalled, missed as {out['p1']['missed_as']}, "
          f"{out['p1']['false_p1']} false P1")


if __name__ == "__main__":
    main()
