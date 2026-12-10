"""Generate 1,000 synthetic IT tickets as free text plus a label sidecar.

Owner: backend member (data pipeline).

Writes
  data/raw/tickets_raw.txt   one block per ticket between "=== TICKET ===" markers
  data/raw/labels.json       generation metadata per ticket (labels never depend on parsing)
  data/kb/KB-0NN.md          one KB article per root-cause template

Backends
  --backend template  (default) offline paraphraser over templates.yaml. Deterministic.
  --backend llm       the LLM writes each ticket's text from its spec, 10 tickets per
                      call. Any batch that fails falls back to the template renderer, so
                      the run always completes.

Usage
  python data/generate.py                 # full 1,000 tickets
  python data/generate.py --limit 50      # rough sample for the 0:45 hand-off
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import config  # noqa: E402
from core.schemas import PRIORITY_MATRIX, SLA_HOURS  # noqa: E402

PARAPHRASES_PER_TEMPLATE = 18
PRIORITY_COUNTS = {"P1": 100, "P2": 200, "P3": 450, "P4": 250}
PII_RATE = 0.20
TYPO_RATE = 0.25
ERROR_INCLUDE_RATE = 0.70
RESTRICTED_RATE = 0.05
IN_PROGRESS_RATE = 0.05
START = datetime(2026, 1, 5)
END = datetime(2026, 9, 30)

# Which impact levels can produce each priority (urgency is free).
FEASIBLE = {
    p: {imp for (imp, urg), pr in PRIORITY_MATRIX.items() if pr == p}
    for p in ("P1", "P2", "P3", "P4")
}

# ------------------------------------------------------------------ text helpers
IRREGULAR_PAST = {
    "reset": "reset", "set": "set", "run": "ran", "rerun": "reran", "re-run": "re-ran",
    "rebuild": "rebuilt", "build": "built", "send": "sent", "resend": "resent",
    "bind": "bound", "have": "had", "take": "took", "get": "got", "find": "found",
    "tell": "told", "split": "split", "cut": "cut", "put": "put", "map": "mapped",
    "stop": "stopped", "plug": "plugged", "swap": "swapped", "enroll": "enrolled",
    "give": "gave", "make": "made", "do": "did", "sync": "synced", "log": "logged",
    "kill": "killed", "re-seat": "re-seated", "unfreeze": "unfroze", "show": "showed",
    "write": "wrote", "rewrite": "rewrote", "go": "went", "share": "shared",
}


IRREGULAR_PAST.update({"forget": "forgot", "quit": "quit", "read": "read", "let": "let"})
# Verbs that can start a coordinated clause ("... and confirm it works").
COORD_VERBS = {
    "update", "monitor", "note", "install", "close", "re-enable", "delete", "clear", "relaunch",
    "check", "go", "run", "confirm", "reconnect", "retest", "rename", "empty", "make", "extend",
    "allow", "resend", "boot", "compare", "book", "set", "re-add", "log", "pair", "raise",
    "increase", "add", "verify", "roll", "restart", "share", "use", "track", "stop", "reduce",
    "remove", "kill", "upgrade", "agree", "capture", "redeploy", "resume", "reconnect", "enable",
    "create", "correct", "restore", "replace", "test", "apply", "sign", "approve", "fix", "start",
    "repair", "send", "dismiss", "reset", "rebuild", "unlock", "grant", "revoke", "reassign", "have",
}
# When a step starts with one of these, later verbs belong to the person asked.
GOVERNING = {"have", "ask", "help", "guide", "tell"}


def _past_word(w: str) -> str:
    if w in IRREGULAR_PAST:
        return IRREGULAR_PAST[w]
    if w.endswith("e"):
        return w + "d"
    if w.endswith("y") and len(w) > 2 and w[-2] not in "aeiou":
        return w[:-1] + "ied"
    return w + "ed"


def past_tense(step: str) -> str:
    """'Revoke the token and confirm' -> 'Revoked the token and confirmed'."""
    first, _, rest = step.partition(" ")
    w = first.lower()
    p = _past_word(w)
    p = p[0].upper() + p[1:] if first[0].isupper() else p
    if w not in GOVERNING:
        rest = re.sub(r"\b(and|or)\s+([a-z][a-z-]*)\b",
                      lambda m: f"{m.group(1)} {_past_word(m.group(2)) if m.group(2) in COORD_VERBS else m.group(2)}",
                      rest)
    return f"{p} {rest}".strip()


_BRACKET = re.compile(r"\[([^\[\]]*)\]")


def render(text: str, ctx: dict, has_error: bool, rng: random.Random, fillers: list[str]) -> str:
    """Resolve [optional error segments] and {placeholders}."""
    if has_error:
        text = _BRACKET.sub(lambda m: m.group(1), text)
    else:
        text = _BRACKET.sub("", text)
        text = text.replace("{error}", rng.choice(fillers))
    out = text
    for k, v in ctx.items():
        out = out.replace("{" + k + "}", str(v))
    return re.sub(r"\s{2,}", " ", out).strip()


def cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def end_sentence(s: str) -> str:
    s = s.strip()
    return s if s.endswith((".", "!", "?")) else s + "."


def typo(word: str, rng: random.Random) -> str:
    if len(word) < 5 or not word.isalpha() or not word.islower():
        return word
    i = rng.randrange(1, len(word) - 2)
    if rng.random() < 0.5:
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    return word[:i] + word[i + 1:]


def add_typos(text: str, rng: random.Random, n: int) -> str:
    words = text.split(" ")
    idx = [i for i, w in enumerate(words) if len(w) >= 5 and w.isalpha() and w.islower()]
    for i in rng.sample(idx, min(n, len(idx))):
        words[i] = typo(words[i], rng)
    return " ".join(words)


def casualise(text: str) -> str:
    for a, b in [("can't", "cant"), ("don't", "dont"), ("doesn't", "doesnt"), ("won't", "wont"),
                 ("I'm", "im"), ("it's", "its"), ("isn't", "isnt"), ("please", "pls")]:
        text = text.replace(a, b)
    return text


def join_human(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


# ------------------------------------------------------------------ specs
def build_specs(cfg: dict, rng: random.Random) -> list[dict]:
    specs: list[dict] = []
    for t in cfg["templates"]:
        num = int(t["id"][1:])
        for k in range(PARAPHRASES_PER_TEMPLATE):
            specs.append({
                "kind": "variant", "template_id": t["id"], "decoy_of": None,
                "category": t["cat"], "subcategory": t["sub"], "affected_service": t["service"],
                "application": t["apps"][k % len(t["apps"])],
                "environment": rng.choice(t["env"]), "assignment_group": t["group"],
                "impacts": t["impacts"], "duplicate_group_id": t["id"], "kb_id": f"KB-{num:03d}",
                "paraphrase_index": k, "env_options": t["env"],
            })
    for h in cfg["hard_negatives"]:
        specs.append({
            "kind": "hard_negative", "template_id": h["id"], "decoy_of": h["decoy_of"],
            "category": h["cat"], "subcategory": h["sub"], "affected_service": h["service"],
            "application": h["app"], "environment": "Prod", "assignment_group": h["group"],
            "impacts": h["impacts"], "duplicate_group_id": h["id"], "kb_id": None,
        })
    g = cfg["general_requests"]
    general_cat = "General / Service request"
    for i, (title, body) in enumerate(g["needs_triage"]):
        specs.append({"kind": "general", "gen_type": "needs_triage", "item": [title, body], "idx": i,
                      "category": general_cat, "subcategory": "Needs triage",
                      "affected_service": "End-user computing", "application": "Unknown",
                      "assignment_group": "Service Desk", "impacts": ["Low", "Medium"]})
    for i, sw in enumerate(g["software_install"]):
        specs.append({"kind": "general", "gen_type": "software_install", "item": sw, "idx": i,
                      "category": general_cat, "subcategory": "Software install",
                      "affected_service": "Company Portal", "application": sw,
                      "assignment_group": "Service Desk", "impacts": ["Low"]})
    for i, item in enumerate(g["new_equipment"]):
        specs.append({"kind": "general", "gen_type": "new_equipment", "item": item, "idx": i,
                      "category": general_cat, "subcategory": "New equipment",
                      "affected_service": "Hardware fulfilment", "application": item.title(),
                      "assignment_group": "Hardware Fulfilment", "impacts": ["Low"]})
    for i, item in enumerate(g["account_request"]):
        specs.append({"kind": "general", "gen_type": "account_request", "item": item, "idx": i,
                      "category": general_cat, "subcategory": "Account request",
                      "affected_service": "Identity provisioning", "application": "Active Directory",
                      "assignment_group": "Identity L1", "impacts": ["Low", "Medium"]})
    howto_apps = ["Outlook", "Outlook Calendar", "Windows", "Teams", "Outlook", "Windows"]
    for i, item in enumerate(g["how_to"]):
        specs.append({"kind": "general", "gen_type": "how_to", "item": item, "idx": i,
                      "category": general_cat, "subcategory": "How-to",
                      "affected_service": "Service Desk knowledge", "application": howto_apps[i],
                      "assignment_group": "Service Desk", "impacts": ["Low"]})
    for s in specs:
        if s["kind"] == "general":
            s.update({"template_id": None, "decoy_of": None, "environment": "Prod",
                      "duplicate_group_id": None, "kb_id": None})
    return specs


def assign_priorities(specs: list[dict], rng: random.Random, counts: dict) -> None:
    """Hit the exact priority shares while respecting each spec's allowed impacts."""
    order = list(range(len(specs)))
    rng.shuffle(order)
    remaining = set(order)
    # Most constrained first. Weight P1/P2 picks toward specs whose top impact is High.
    for p in ("P1", "P2", "P4", "P3"):
        need = counts[p]
        if p == "P3":
            chosen = [i for i in order if i in remaining]
        else:
            cands = [i for i in order if i in remaining and FEASIBLE[p] & set(specs[i]["impacts"])]
            def weight(i: int) -> float:
                imps = specs[i]["impacts"]
                if p in ("P1", "P2"):
                    return 3.0 if imps[0] == "High" else 1.0
                return 2.0 if imps[0] == "Low" else 1.0
            keyed = sorted(cands, key=lambda i: rng.random() ** (1.0 / weight(i)), reverse=True)
            if len(keyed) < need:
                raise RuntimeError(f"not enough specs can be {p}: {len(keyed)} < {need}")
            chosen = keyed[:need]
        for i in chosen:
            specs[i]["priority"] = p
            remaining.discard(i)
    for s in specs:
        cells = [(imp, urg) for (imp, urg), pr in PRIORITY_MATRIX.items()
                 if pr == s["priority"] and imp in s["impacts"]]
        s["impact"], s["urgency"] = rng.choice(cells)
        s["sla_hours"] = SLA_HOURS[s["priority"]]
        # A P1 outage is a production outage.
        if s["priority"] == "P1" and "Prod" in s.get("env_options", ["Prod"]):
            s["environment"] = "Prod"


def assign_times(specs: list[dict], rng: random.Random) -> None:
    span = (END - START).total_seconds()
    for s in specs:
        while True:
            t = START + timedelta(seconds=rng.random() * span)
            if s["priority"] == "P1" or (t.weekday() < 5 and 8 <= t.hour < 19):
                break
        s["created_at"] = t.replace(second=0, microsecond=0)
        sla = s["sla_hours"]
        sigma = 0.6
        median = sla * math.exp(-1.2816 * sigma)  # ~10% of tickets breach SLA
        hours = max(0.25, rng.lognormvariate(math.log(median), sigma))
        s["resolved_at"] = (s["created_at"] + timedelta(hours=hours)).replace(second=0, microsecond=0)
        if s["resolved_at"] <= s["created_at"]:
            s["resolved_at"] = s["created_at"] + timedelta(minutes=15)
    specs.sort(key=lambda s: s["created_at"])
    for n, s in enumerate(specs, start=1):
        s["ticket_id"] = f"INC-{n:04d}"
        s["gen_id"] = f"G{n:04d}"
    # The most recent tickets are the ones still open.
    recent = specs[int(len(specs) * 0.8):]
    for s in rng.sample(recent, int(len(specs) * IN_PROGRESS_RATE)):
        s["status"] = "In Progress"
    for s in specs:
        if "status" not in s:
            s["status"] = "Closed" if rng.random() < 0.15 else "Resolved"


def assign_restricted(specs: list[dict], rng: random.Random) -> None:
    def w(s: dict) -> float:
        hot = ("HR" in s["application"] or s["subcategory"] in ("Permissions", "Shared mailbox")
               or s["category"] == "Infrastructure & Config")
        return 3.0 if hot else 1.0
    n = int(len(specs) * RESTRICTED_RATE)
    keyed = sorted(range(len(specs)), key=lambda i: rng.random() ** (1.0 / w(specs[i])), reverse=True)
    for i in range(len(specs)):
        specs[i]["restricted"] = False
    for i in keyed[:n]:
        specs[i]["restricted"] = True


# ------------------------------------------------------------------ rendering
SCOPE = {
    "High": "Many users are affected and the service is effectively down",
    "Medium": "A team is affected or the service is degraded",
    "Low": "Only this user is affected",
}
URGENCY = {"High": "a fix is needed urgently", "Medium": "a fix is wanted today", "Low": "it is not urgent"}


def pii_lines(pools: dict, rng: random.Random) -> tuple[list[str], list[dict]]:
    first = rng.choice(pools["names"]).lower()
    last = rng.choice(pools["surnames"])
    mfirst = rng.choice(pools["names"]).lower()
    mlast = rng.choice(pools["surnames"])
    kinds = rng.sample(["email", "phone", "employee_id", "ipv4"], k=rng.choice([1, 1, 2]))
    lines, found = [], []
    for kind in kinds:
        tpl = rng.choice(pools["pii"][kind])
        vals = {
            "first": first, "last": last, "mfirst": mfirst, "mlast": mlast,
            "d3": f"{rng.randrange(100, 999)}", "d4": f"{rng.randrange(1000, 9999)}",
            "d5": f"{rng.randrange(10000, 99999)}", "d6": f"{rng.randrange(100000, 999999)}",
            "o1": rng.randrange(1, 254), "o2": rng.randrange(0, 254), "o3": rng.randrange(2, 254),
        }
        line = tpl
        for k, v in vals.items():
            line = line.replace("{" + k + "}", str(v))
        lines.append(line)
        if kind == "email":
            value = re.search(r"[\w.]+@contoso\.com", line).group(0)
        elif kind == "phone":
            value = re.search(r"(\+\d[\d\s()-]+\d|\(\d{3}\)[\d\s-]+\d)", line).group(0)
        elif kind == "employee_id":
            value = re.search(r"EMP-?\d{6}", line).group(0)
        else:
            value = re.search(r"\d{1,3}(?:\.\d{1,3}){3}", line).group(0)
        found.append({"type": kind, "value": value})
    return lines, found


def tried_sentence(tried: list[str], pools: dict, rng: random.Random) -> tuple[str, list[str]]:
    picked = rng.sample(tried, k=min(len(tried), 2))
    form = rng.choice(pools["tried_forms"])
    s = form.replace("{T}", cap(picked[0])).replace("{t}", picked[0]).replace("{t2}", picked[-1])
    used = picked if "{t2}" in form else picked[:1]
    return s, used


def wrap_ticket(subject: str, core: list[str], spec: dict, pools: dict, rng: random.Random,
                ctx: dict) -> tuple[str, str, dict]:
    """Add greeting, impact and urgency cues, PII, tone, typos and sign-off."""
    tone = rng.choices(["standard", "casual", "terse", "formal", "frustrated"], [45, 20, 12, 13, 10])[0]
    impact_cue = render(rng.choice(pools["impact_cues"][spec["impact"]]), ctx, True, rng, [])
    urgency_cue = render(rng.choice(pools["urgency_cues"][spec["urgency"]]), ctx, True, rng, [])
    parts = list(core)
    if tone == "terse":
        # Terse tickets drop detail, but people still say when everyone is down.
        keep_impact = spec["impact"] == "High"
        parts = parts[:1] + ([impact_cue] if keep_impact else []) + [urgency_cue]
        impact_cue_used = impact_cue if keep_impact else ""
    else:
        parts += [impact_cue, urgency_cue]
        impact_cue_used = impact_cue
    if tone == "frustrated":
        parts.append(rng.choice(pools["frustration"]))
    if tone == "formal":
        parts.append("Kindly look into this at the earliest.")
    pii_found: list[dict] = []
    if rng.random() < PII_RATE:
        lines, pii_found = pii_lines(pools, rng)
        parts += lines
    body = " ".join(p for p in parts if p)
    greet = "Dear Support," if tone == "formal" else ("" if tone == "terse" else rng.choice(pools["greetings"]))
    sign = "" if tone == "terse" else rng.choice(pools["signoffs"])
    sign = sign.replace("{name}", ctx["name"]).replace("{dept}", ctx["dept"])
    if tone == "casual":
        body = casualise(body.lower()) if rng.random() < 0.5 else casualise(body)
        subject = subject.lower() if rng.random() < 0.6 else subject
    if rng.random() < TYPO_RATE:
        body = add_typos(body, rng, rng.choice([1, 2, 3]))
    description = "\n".join(x for x in [greet, body, sign] if x)
    meta = {"tone": tone, "pii": pii_found,
            "impact_stated": bool(impact_cue_used.strip())}
    return subject, description, meta


def render_variant(t: dict, spec: dict, pools: dict, rng: random.Random) -> dict:
    has_error = bool(t["errors"]) and rng.random() < ERROR_INCLUDE_RATE
    error = rng.choice(t["errors"]) if t["errors"] else ""
    ctx = {
        "app": spec["application"], "error": error, "env": spec["environment"],
        "dept": rng.choice(pools["depts"]), "site": rng.choice(pools["sites"]),
        "floor": rng.choice(pools["floors"]), "name": rng.choice(pools["names"]),
        "n": rng.choice([40, 80, 150, 200, 300]), "n2": rng.choice([5, 6, 8, 12]),
        "wa": rng.choice(pools["workarounds"]),
    }
    fillers = pools["error_fillers"]
    # Rotate through titles/symptoms so each paraphrase is different.
    k = spec["paraphrase_index"]
    subject = cap(render(t["titles"][k % len(t["titles"])], ctx, has_error, rng, fillers))
    symptom = end_sentence(cap(render(t["symptoms"][(k // 4 + k) % len(t["symptoms"])], ctx, has_error, rng, fillers)))
    if has_error and error not in symptom and error not in subject:
        symptom = symptom[:-1] + f" (error: {error})."
    details = [render(d, ctx, has_error, rng, fillers) for d in rng.sample(t["details"], k=rng.choice([0, 1, 1, 2]))]
    core = [symptom] + details
    tried_used: list[str] = []
    if rng.random() < 0.6:
        s, tried_used = tried_sentence(t["tried"], pools, rng)
        core.append(s)
    subject, description, meta = wrap_ticket(subject, core, spec, pools, rng, ctx)
    error_in_text = bool(has_error and error and error.lower() in (subject + description).lower())
    # Reference summaries, written from what the ticket text actually states.
    short = render(t["short"], ctx, error_in_text, rng, [""])
    long = [end_sentence(render(t["long"], ctx, error_in_text, rng, [""]))]
    if error_in_text:
        long.append(f"The reported error is {error}." if " " not in error else f"The reported error is '{error}'.")
    scope = SCOPE[spec["impact"]] if meta["impact_stated"] else "The scope of impact was not stated"
    long.append(f"{scope}, and {URGENCY[spec['urgency']]}.")
    if tried_used:
        long.append(f"The user already {join_human(tried_used)}.")
    if spec["category"] == "Infrastructure & Config" or spec["environment"] != "Prod":
        long.append(f"The environment is {spec['environment']}.")
    steps = [render(s, ctx, True, rng, []) for s in t["kb"]["steps"]]
    notes = resolution_notes(steps, rng)
    return {"title": subject, "description": description, "has_error": error_in_text,
            "error": error if error_in_text else "", "short": short, "long": " ".join(long),
            "resolution_notes": notes, **meta}


def resolution_notes(steps: list[str], rng: random.Random) -> str:
    keep = [steps[0]] + [s for s in steps[1:] if rng.random() < 0.75]
    sents = [past_tense(s) for s in keep]
    text = "; ".join([sents[0]] + [s[0].lower() + s[1:] for s in sents[1:]]) + "."
    prefix = rng.choice(["", "", "Fix: ", "Resolution: ", "L2: "])
    suffix = rng.choice(["", " User confirmed working.", " Closed after confirmation from the user.",
                         " Monitored for 24h with no recurrence.", ""])
    return (prefix + text + suffix).strip()


def render_hard_negative(h: dict, spec: dict, pools: dict, rng: random.Random) -> dict:
    ctx = {"app": spec["application"], "env": spec["environment"],
           "dept": rng.choice(pools["depts"]), "site": rng.choice(pools["sites"]),
           "floor": rng.choice(pools["floors"]), "name": rng.choice(pools["names"]),
           "n": rng.choice([40, 80, 150, 200]), "n2": rng.choice([5, 6, 8, 12]),
           "wa": rng.choice(pools["workarounds"])}
    subject = rng.choice(h["titles"])
    core = [rng.choice(h["bodies"])]
    subject, description, meta = wrap_ticket(subject, core, spec, pools, rng, ctx)
    scope = SCOPE[spec["impact"]] if meta["impact_stated"] else "The scope of impact was not stated"
    long = [end_sentence(h["long"]), f"{scope}, and {URGENCY[spec['urgency']]}."]
    return {"title": subject, "description": description, "has_error": False, "error": "",
            "short": h["short"], "long": " ".join(long),
            "resolution_notes": resolution_notes(h["steps"], rng), **meta}


TRIAGE_OUTCOMES = [
    "Called the user; Outlook profile was frozen, restarted Outlook and the user could work again.",
    "Called the user; the laptop needed a restart to finish pending updates.",
    "Remote session showed the user was on the guest Wi-Fi; switched to the corporate network.",
    "Could not reach the user after three attempts; closed with a note to reopen with details.",
    "User clarified it was an expired password; guided them through the self-service reset.",
    "Remote session found a full disk; cleared temp files and the laptop recovered.",
]
EQUIP_WHY = ["Mine stopped working.", "I'm setting up a desk at home.", "It would help with long calls.",
             "The old one is broken.", "My manager approved it."]


def render_general(spec: dict, cfg: dict, pools: dict, rng: random.Random) -> dict:
    g = cfg["general_requests"]
    ctx = {"app": spec["application"], "env": "Prod", "dept": rng.choice(pools["depts"]),
           "site": rng.choice(pools["sites"]), "floor": rng.choice(pools["floors"]),
           "name": rng.choice(pools["names"]), "n": 40, "n2": 5, "wa": rng.choice(pools["workarounds"])}
    gt, item = spec["gen_type"], spec["item"]
    if gt == "needs_triage":
        subject, body = item
        short = f"User reports a vague problem ('{subject}') with no system or error details."
        long = ["The user reports a problem but names no system, error message or scope.",
                f"The ticket only says: {end_sentence(body)}", "Details must be collected before triage."]
        notes = rng.choice(TRIAGE_OUTCOMES)
    elif gt == "software_install":
        reason = rng.choice(g["install_reasons"])
        subject = rng.choice([f"Need {item} installed", f"Install {item} please", f"Software request: {item}",
                              f"How do I install {item}?"])
        body = f"Could you please install {item} on my laptop? I need it for {reason}."
        short = f"User requests installation of {item} on their laptop."
        long = [short, f"They need it for {reason}.", "No deadline or licence details were given."]
        notes = f"Confirmed {item} is on the approved software list; deployed it through Company Portal."
    elif gt == "new_equipment":
        why = rng.choice(EQUIP_WHY)
        subject = rng.choice([f"Need a new {item}", f"Request for {item}", f"Can I get a {item}?"])
        body = f"Could I get a {item}? {why}"
        short = f"User requests a {item}."
        long = [short, f"Reason given: {why}", "Manager approval status was not mentioned."]
        notes = f"Raised the hardware request with manager approval; the {item} was delivered to the user's desk."
    elif gt == "account_request":
        subject, body, thing = item
        short = f"Service request for {thing}."
        long = [short, f"The request reads: {end_sentence(body)}", "No manager approval was attached."]
        notes = f"Manager approval confirmed; {thing} provisioned and details sent to the requester."
    else:  # how_to
        subject, body, task = item
        short = f"User asks for help with {task}."
        long = [short, "This is a how-to question, not an incident.", "No error or outage is reported."]
        notes = f"Sent the user the step-by-step guide for {task}; user confirmed it worked."
    subject, description, meta = wrap_ticket(subject, [body], spec, pools, rng, ctx)
    return {"title": subject, "description": description, "has_error": False, "error": "",
            "short": short, "long": " ".join(long), "resolution_notes": notes, **meta}


# ------------------------------------------------------------------ LLM backend
LLM_GEN_SYSTEM = (
    "You write realistic IT support tickets exactly as employees type them into a portal or email. "
    "Follow each spec precisely. Never add facts that are not in the spec."
)


def llm_render_batch(batch: list[tuple[dict, dict]]) -> list[tuple[str, str]] | None:
    """Ask the LLM to rewrite 10 template-rendered tickets in fresh words.

    The template draft carries every fact (error code, PII, cues), so the LLM only
    paraphrases. Returns None on any failure; the caller keeps the template text.
    """
    from core import llm  # local import so the template backend never needs LiteLLM

    lines = []
    for i, (spec, draft) in enumerate(batch, 1):
        lines.append(
            f"### {i}\nSubject: {draft['title']}\nBody:\n{draft['description']}\n"
            f"Must keep verbatim: {json.dumps([draft['error']] + [p['value'] for p in draft['pii']])}"
        )
    prompt = (
        "Rewrite each ticket below in different words, keeping the same facts, tone, priority cues and "
        "length. Keep every string listed under 'Must keep verbatim' exactly as written. Output each ticket "
        "as a block that starts with the line === TICKET ===, then 'Subject: ...' on one line, then the body. "
        f"Output exactly {len(batch)} blocks in the same order and nothing else.\n\n" + "\n\n".join(lines)
    )
    text = llm.complete_text(prompt, system=LLM_GEN_SYSTEM, purpose="generate")
    if not text:
        return None
    blocks = [b.strip() for b in text.split("=== TICKET ===") if b.strip()]
    if len(blocks) != len(batch):
        return None
    out = []
    for (spec, draft), b in zip(batch, blocks):
        m = re.match(r"Subject:\s*(.+?)\n(.*)", b, re.S)
        if not m:
            return None
        subj, body = m.group(1).strip(), m.group(2).strip()
        must = [draft["error"]] + [p["value"] for p in draft["pii"]]
        if any(x and x not in (subj + body) for x in must):
            return None
        out.append((subj, body))
    return out


# ------------------------------------------------------------------ KB
def write_kb(cfg: dict) -> int:
    config.KB_DIR.mkdir(parents=True, exist_ok=True)
    for old in config.KB_DIR.glob("KB-*.md"):
        old.unlink()
    rng = random.Random(0)
    for t in cfg["templates"]:
        num = int(t["id"][1:])
        ctx = {"app": t["apps"][0], "env": t["env"][0], "dept": "Finance", "site": "Bengaluru",
               "floor": "2nd floor", "error": t["errors"][0] if t["errors"] else ""}
        symptom_lines = [render(t["long"], ctx, False, rng, [""]),
                         render(t["short"], ctx, bool(t["errors"]), rng, [""])]
        md = [
            f"# KB-{num:03d}: {t['kb']['title']}",
            "",
            f"- **Category:** {t['cat']} / {t['sub']}",
            f"- **Affected service:** {t['service']}",
            f"- **Applies to:** {', '.join(t['apps'])}",
            f"- **Error codes:** {', '.join(t['errors']) if t['errors'] else 'none'}",
            f"- **Resolver group:** {t['group']}",
            "",
            "## Symptoms",
            *[f"- {end_sentence(s)}" for s in symptom_lines],
            "",
            "## Cause",
            t["kb"]["cause"],
            "",
            "## Resolution",
            *[f"{i}. {s}" for i, s in enumerate(t["kb"]["steps"], 1)],
            "",
            "## Escalation",
            f"If these steps do not resolve the issue, assign the ticket to {t['group']} with the error "
            "code, the number of affected users and the environment.",
            "",
            "_Synthetic knowledge article generated for the hackathon dataset._",
        ]
        (config.KB_DIR / f"KB-{num:03d}.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    return len(cfg["templates"])


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["template", "llm"], default="template")
    ap.add_argument("--limit", type=int, default=0, help="write only the first N tickets (sample)")
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    cfg = yaml.safe_load(config.TEMPLATES_YAML.read_text(encoding="utf-8"))
    pools = cfg["pools"]
    rng = random.Random(args.seed)
    specs = build_specs(cfg, rng)
    assert len(specs) == 1000, len(specs)
    assign_priorities(specs, rng, PRIORITY_COUNTS)
    assign_times(specs, rng)
    assign_restricted(specs, rng)

    tmpl = {t["id"]: t for t in cfg["templates"]}
    hns = {h["id"]: h for h in cfg["hard_negatives"]}
    drafts = []
    for s in specs:
        trng = random.Random(f"{args.seed}-{s['gen_id']}")  # stable per ticket
        if s["kind"] == "variant":
            d = render_variant(tmpl[s["template_id"]], s, pools, trng)
        elif s["kind"] == "hard_negative":
            d = render_hard_negative(hns[s["template_id"]], s, pools, trng)
        else:
            d = render_general(s, cfg, pools, trng)
        d["text_source"] = "template"
        drafts.append(d)

    if args.backend == "llm":
        n_ok = 0
        for i in range(0, len(specs), 10):
            batch = list(zip(specs[i:i + 10], drafts[i:i + 10]))
            res = llm_render_batch(batch)
            if res:
                for (spec, d), (subj, body) in zip(batch, res):
                    d["title"], d["description"], d["text_source"] = subj, body, "llm"
                    d["short"] = d["long"] = None  # to_json.py writes summaries from the new text
                n_ok += len(batch)
            print(f"  llm batch {i // 10 + 1}/{math.ceil(len(specs) / 10)}: {'ok' if res else 'fallback'}")
        print(f"LLM wrote {n_ok}/{len(specs)} tickets; the rest use the template text.")

    n = args.limit or len(specs)
    config.RAW.mkdir(parents=True, exist_ok=True)
    blocks, labels = [], []
    for s, d in list(zip(specs, drafts))[:n]:
        blocks.append(f"=== TICKET ===\nX-Gen-Id: {s['gen_id']}\nSubject: {d['title']}\n{d['description']}\n")
        labels.append({
            "gen_id": s["gen_id"], "ticket_id": s["ticket_id"], "kind": s["kind"],
            "template_id": s["template_id"], "decoy_of": s["decoy_of"],
            "category": s["category"], "subcategory": s["subcategory"],
            "impact": s["impact"], "urgency": s["urgency"], "priority": s["priority"],
            "sla_hours": s["sla_hours"], "affected_service": s["affected_service"],
            "application": s["application"], "environment": s["environment"],
            "assignment_group": s["assignment_group"], "status": s["status"],
            "resolution_notes": d["resolution_notes"] if s["status"] != "In Progress" else "",
            "kb_id": s["kb_id"], "duplicate_group_id": s["duplicate_group_id"],
            "restricted": s["restricted"], "created_at": s["created_at"].isoformat(),
            "resolved_at": s["resolved_at"].isoformat() if s["status"] != "In Progress" else None,
            "pii": d["pii"], "tone": d["tone"], "text_source": d["text_source"],
            "error_in_text": d["error"] or None,
            "reference_summary": ({"short": d["short"], "long": d["long"]} if d["short"] else None),
        })
    config.RAW_TEXT.write_text("\n".join(blocks), encoding="utf-8", newline="\n")
    config.LABELS_JSON.write_text(json.dumps(labels, indent=1), encoding="utf-8", newline="\n")
    n_kb = write_kb(cfg)

    pr = Counter(l["priority"] for l in labels)
    kinds = Counter(l["kind"] for l in labels)
    breaches = sum(
        1 for l in labels if l["resolved_at"]
        and (datetime.fromisoformat(l["resolved_at"]) - datetime.fromisoformat(l["created_at"])).total_seconds() / 3600 > l["sla_hours"]
    )
    resolved = sum(1 for l in labels if l["resolved_at"])
    print(f"wrote {len(labels)} tickets -> {config.RAW_TEXT.relative_to(ROOT)}")
    print(f"  kinds: {dict(kinds)}")
    print(f"  priorities: {dict(sorted(pr.items()))}")
    print(f"  with PII: {sum(1 for l in labels if l['pii'])}, restricted: {sum(l['restricted'] for l in labels)}")
    print(f"  SLA breach rate: {breaches / max(resolved, 1):.1%}")
    print(f"wrote {n_kb} KB articles -> data/kb/")


if __name__ == "__main__":
    main()
