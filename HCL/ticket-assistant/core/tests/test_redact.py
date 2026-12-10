from core.redact import mask_restricted, redact


def test_redacts_each_pii_type():
    text = ("Mail priya.iyer@contoso.com or call +91 98765 43210, (415) 555-1234. "
            "Laptop IP 10.24.3.118. Employee ID EMP-104233, emp id: emp424737.")
    r = redact(text)
    assert "contoso.com" not in r.text
    assert "98765" not in r.text and "555-1234" not in r.text
    assert "10.24.3.118" not in r.text
    assert "104233" not in r.text and "424737" not in r.text
    assert set(r.types) == {"email", "phone", "ipv4", "employee_id"}
    assert r.counts["phone"] == 2


def test_leaves_error_codes_dates_and_counts_alone():
    text = ("AADSTS50173, 0x80070005, ORA-12519, error 18456, Event ID 4740, on 2026-07-14, "
            "200,000 lines, SAP GUI 7.70, HTTP 503, 554 5.2.2")
    r = redact(text)
    assert r.text == text
    assert r.types == []


def test_pii_at_end_of_sentence():
    r = redact("My IP is 192.168.1.20. Call me on +91-9710723615.")
    assert r.text == "My IP is [IP]. Call me on [PHONE]."


def test_restricted_masking_by_role():
    item = {"id": "INC-1", "title": "HR share", "excerpt": "salary folder", "resolution_notes": "added", "restricted": True}
    masked = mask_restricted(item, "analyst")
    assert masked["title"] == "HR share"
    assert "salary" not in masked["excerpt"] and "added" not in masked["resolution_notes"]
    assert mask_restricted(item, "privileged") == item
