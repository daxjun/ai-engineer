
from app.redact import redact_text, redact_ticket


def test_redact_text():
    text = (
        "Contact rahul@gmail.com or call 9876543210. "
        "Server IP: 192.168.1.10. "
        "password=hello123"
    )

    result = redact_text(text)

    assert "[EMAIL]" in result
    assert "[PHONE]" in result
    assert "[IP_ADDRESS]" in result
    assert "hello123" not in result


def test_redact_ticket():
    ticket = {
        "description": "Email: rahul@gmail.com",
        "metadata": {
            "password": "mysecret"
        },
        "tags": ["server issue"],
    }

    result = redact_ticket(ticket)

    assert "[EMAIL]" in result["description"]
    assert "mysecret" not in str(result)
    assert ticket["description"] == "Email: rahul@gmail.com"


if __name__ == "__main__":
    test_redact_text()
    test_redact_ticket()
    print("All redaction tests passed!")

