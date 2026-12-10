"""ITIL-style priority policy: Priority = f(Impact, Urgency, Environment).

Deterministic and explainable. Used when impact can be read from the ticket; otherwise the ML priority model
is used. The thresholds encode the organisation's priority policy (here: the synthetic org's policy, see README)."""
import re

IMPACT = [
    (4, "organisation-wide", r"\b(all users|everyone|entire organi[sz]ation|whole company|company[- ]wide|across the company|all staff|all colleagues|whole office|impacting everyone)\b"),
    (3, "department / multiple teams", r"\b(department|multiple departments|many (remote )?users|large number of users|all .{0,20}users)\b"),
    # explicit "only me" outranks incidental mentions of a team (e.g. "the team shared mailbox")
    (1, "single user", r"\b(only (i|me)|just me|only one|i am the only)\b"),
    (2, "team", r"\b(team|\d+ (people|users|colleagues)|several (users|people|colleagues)|colleagues|people in)\b"),
]
URGENCY = [
    (3, "customer impact", r"\bcu\w{4,7}s? (are |is )?(impacted|affected)\b"),
    (2, "blocking / deadline", r"\b(blocking|urgent|deadline|cannot work|can't work|stopped)\b"),
    (-1, "not urgent", r"\bnot urgent\b"),
    (0, "workaround available", r"\bworkaround\b"),
]


# outage-type issues on shared services get +1 when more than one team is hit
OUTAGE_TYPES = {"Service Unavailable", "Server Down", "SSO / Login Error", "Certificate Expiry", "VPN Connectivity"}


def assess_priority(text: str, environment: str, subcategory: str = None):
    t = (text or "").lower()
    impact = next(((lvl, name) for lvl, name, pat in IMPACT if re.search(pat, t)), None)
    if not impact:
        return None
    if re.search(URGENCY[2][2], t):
        urg = (-1, "not urgent")
    else:
        urg = next(((lvl, name) for lvl, name, pat in URGENCY if re.search(pat, t)), (0, "normal"))
    score = impact[0] + urg[0]
    env = environment or "Production"
    if env != "Production":
        score -= 2
    outage = subcategory in OUTAGE_TYPES and impact[0] >= 3
    if outage:
        score += 1
    prio = "P1" if score >= 6 else "P2" if score >= 4 else "P3" if score >= 2 else "P4"
    return {"priority": prio, "impact": impact[1], "urgency": urg[1], "environment": env,
            "rule": f"impact '{impact[1]}' ({impact[0]}) + urgency '{urg[1]}' ({urg[0]})"
                    f"{' - 2 (non-production)' if env != 'Production' else ''}{' + 1 (shared-service outage)' if outage else ''}"
                    f" = {score} -> {prio}"}
