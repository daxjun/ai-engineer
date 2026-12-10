import json

from app import recommender, summarizer

SIMILAR = [
    {"id": "INC-0001", "score": 0.95, "status": "Resolved", "title": "SAP SSO fails after password reset",
     "short_summary": "SAP SSO login fails with AADSTS50173.", "kb_id": "KB-007", "duplicate_group_id": "T07",
     "resolution_notes": "Revoked the user's refresh tokens in Entra ID; cleared the browser cookies. User confirmed working.",
     "is_duplicate": True, "match_reason": "same service", "restricted": False},
    {"id": "INC-0002", "score": 0.90, "status": "Resolved", "title": "Fiori SSO error after reset",
     "short_summary": "Fiori SSO fails.", "kb_id": "KB-007", "duplicate_group_id": "T07",
     "resolution_notes": "Fix: Revoked the user's refresh tokens in Entra ID.", "is_duplicate": True,
     "match_reason": "error code", "restricted": False},
    {"id": "INC-0003", "score": 0.91, "status": "Resolved", "title": "HR share access", "short_summary": "secret",
     "kb_id": None, "duplicate_group_id": "T08", "resolution_notes": "Added to HR-Payroll group.", "is_duplicate": False,
     "match_reason": "x", "restricted": True},
    {"id": "INC-0004", "score": 0.10, "status": "Resolved", "title": "Teams background", "short_summary": "how-to",
     "kb_id": None, "duplicate_group_id": None, "resolution_notes": "Sent the guide.", "is_duplicate": False,
     "match_reason": "weak", "restricted": False},
]
KBS = [{"id": "KB-007", "title": "SSO sign-in fails with AADSTS50173", "excerpt": "Old tokens.",
        "steps": ["Revoke the user's refresh tokens (sessions) in Entra ID", "Clear the browser cookies"]}]


def test_split_resolution_strips_prefix_and_boilerplate():
    assert recommender.split_resolution("Fix: Revoked X; cleared Y. User confirmed working.") == ["Revoked X", "Cleared Y"]


def test_extractive_fallback_cites_retrieved_sources_only():
    out = recommender.recommend("t", "d", SIMILAR, KBS, role="analyst")
    assert out["generator"] == "extractive"
    steps = [s for p in out["paths"] for s in p.steps]
    assert steps, "expected at least one step"
    assert all(s.source_id in {"INC-0001", "INC-0002", "KB-007"} for s in steps)
    # restricted ticket not cited for an analyst; weak match (0.10) never cited
    assert all(s.source_id not in ("INC-0003", "INC-0004") for s in steps)


def test_privileged_role_may_cite_restricted():
    out = recommender.recommend("t", "d", SIMILAR, KBS, role="privileged")
    assert "INC-0003" in out["sources"]


def test_no_evidence_means_no_recommendation():
    weak = [dict(SIMILAR[3])]
    out = recommender.recommend("t", "d", weak, KBS, role="analyst")
    assert out["paths"] == [] and out["sources"] == []


def test_llm_post_check_drops_uncited_steps_and_grounds_excerpts(fake_llm):
    replies, calls = fake_llm
    replies.append(json.dumps({
        "category": "Access",
        "paths": [{"title": "Revoke tokens", "steps": [
            {"text": "Revoke refresh tokens in Entra ID", "source_id": "INC-0001",
             "excerpt": "Revoked the user's refresh tokens in Entra ID", "why": "same error"},
            {"text": "Reboot the domain controller", "source_id": "INC-9999",
             "excerpt": "made up", "why": "invented source"},
            {"text": "Clear cookies", "source_id": "KB-007", "excerpt": "this text is not in the KB",
             "why": "kb step"},
        ]}],
    }))
    out = recommender.recommend("SAP SSO fails", "AADSTS50173 after reset", SIMILAR, KBS, role="analyst")
    assert out["generator"] == "llm"
    assert out["dropped"] == 1
    steps = out["paths"][0].steps
    assert [s.source_id for s in steps] == ["INC-0001", "KB-007"]
    assert "not in the KB" not in steps[1].excerpt  # replaced by what the KB really says
    assert out["llm_category"] == "Access"
    assert calls[0]["json_mode"] is True
    prompt = calls[0]["messages"][-1]["content"]
    assert "INC-0003" not in prompt and "INC-0004" not in prompt  # restricted / weak sources never sent


def test_llm_failure_falls_back_to_extractive(fake_llm):
    replies, _ = fake_llm
    replies.extend([RuntimeError("rate limited")] * 4)
    out = recommender.recommend("t", "d", SIMILAR, KBS, role="analyst")
    assert out["generator"] == "extractive" and out["paths"]


def test_llm_invalid_json_retries_then_falls_back(fake_llm):
    replies, calls = fake_llm
    replies.extend(["not json", "{\"paths\": []}", "still not json", "{}"])
    out = recommender.recommend("t", "d", SIMILAR, KBS, role="analyst")
    assert out["generator"] == "extractive"
    assert len(calls) == 4  # primary x2 (retry once), backup x2


def test_summarizer_llm_and_fallback(fake_llm):
    replies, _ = fake_llm
    replies.append(json.dumps({"items": [{"id": "1", "short_summary": "SAP SSO fails with AADSTS50173 after reset.",
                                          "long_summary": "User cannot sign in. Error AADSTS50173. Scope not stated."}]}))
    s = summarizer.summarize("SAP login", "Hi team, SAP fails with AADSTS50173. Other apps work.")
    assert s.generator == "llm"
    replies.extend([RuntimeError("down")] * 4)
    s2 = summarizer.summarize("SAP login", "Hi team,\nSAP fails with AADSTS50173. Other apps work.\nThanks")
    assert s2.generator == "extractive"
    assert s2.long.startswith("SAP fails")
