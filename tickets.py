"""Offline retrieval baseline for the hackathon ticket assistant."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

DATA = Path(__file__).with_name("data")
STOP = set("a an at and by can for from in is it my of on one or the to when with".split())


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def terms(text, service):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOP - {service.lower()}


def analyze(history, service, title, description):
    query = terms(f"{title} {description}", service)
    documents = [(row, terms(row["title"] + " " + row["description"], row["service"]))
                 for row in history if row["status"] == "resolved"]
    counts = Counter(term for _, tokens in documents for term in tokens)
    weights = {term: (1 + math.log((1 + len(documents)) / (1 + count))) ** 2
               for term, count in counts.items()}
    query_length = sum(weights.get(t, (1 + math.log(1 + len(documents))) ** 2) for t in query)
    matches = []
    for row, tokens in documents:
        if row["service"].casefold() != service.strip().casefold():
            continue
        overlap = query & tokens
        denominator = math.sqrt(query_length * sum(weights[t] for t in tokens))
        score = sum(weights[t] for t in overlap) / denominator if denominator else 0
        if score:
            matches.append((score, row, sorted(overlap)))
    matches.sort(key=lambda item: item[0], reverse=True)
    result = {"action": "clarify", "matches": [
        {"id": row["id"], "score": round(score, 3), "excerpt": row["description"],
         "shared_terms": shared} for score, row, shared in matches[:3]]}
    if matches:
        score, row, shared = matches[0]
        competing = any(len(set(other_terms) - set(shared)) >= 2 and
                        other["subcategory"] != row["subcategory"]
                        for _, other, other_terms in matches[1:])
        if score >= 0.07 and not competing and (len(shared) >= 2 or any(t.isdigit() for t in shared)):
            result.update(action="recommend", source=row["id"], resolution=row["resolution"],
                          classification={k: row[k] for k in ("category", "subcategory", "priority")})
    if result["action"] == "clarify":
        result["question"] = "What exact error appears, and how many users are affected?"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    for field in ("service", "title", "description"):
        parser.add_argument("--" + field, default="")
    args = parser.parse_args()
    history = load("history.json")
    if args.evaluate:
        for query in load("evaluation.json"):
            result = analyze(history, query["service"], query["title"], query["description"])
            expected = query["expected"]
            correct = result["action"] == expected["action"]
            if expected["action"] == "recommend":
                correct = correct and result.get("source") in expected["relevant_ids"]
            print(query["id"], "PASS" if correct else "MISS", result["action"], result.get("source", "-"))
    else:
        if not args.service.strip() or not (args.title.strip() or args.description.strip()):
            parser.error("provide --service and at least one of --title or --description")
        print(json.dumps(analyze(history, args.service.strip(), args.title, args.description), indent=2))
