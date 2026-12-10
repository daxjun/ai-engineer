"""Run the local analyst desk with python analyst.py."""
import json
from contextlib import closing
import sqlite3
from html import escape
from pathlib import Path
from urllib.parse import parse_qs
from wsgiref.simple_server import make_server

from tickets import analyze, load

ROOT = Path(__file__).resolve().parent
DB = ROOT / "analyst.sqlite3"
HISTORY = load("history.json")
SERVICES = sorted({row["service"] for row in HISTORY})
DECISIONS = ("Useful", "Incorrect", "Unresolved")


def page(content):
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>IT analyst desk</title><style>
    *{{box-sizing:border-box}}body{{margin:0;background:#f1f5f4;color:#183535;font:16px/1.55 system-ui}}
    header{{background:#153d40;color:white;padding:15px max(5vw,24px);font-weight:700}}
    main{{max-width:800px;margin:35px auto;padding:0 20px}}section,form{{background:white;
    padding:24px;border:1px solid #c8d8d5;border-radius:12px;margin:16px 0}}
    label{{display:block;font-weight:600;margin:12px 0}}input,select,textarea,button{{font:inherit;
    padding:9px;border-radius:5px;border:1px solid #819695}}input,textarea,select{{width:100%}}
    button{{background:#17635c;color:white;padding:10px 18px;cursor:pointer}}a{{color:#125c54}}
    h1,h2,h3{{line-height:1.2}}blockquote{{border-left:3px solid #4c9387;margin:12px 0;padding-left:14px}}
    </style><header>IT support / Analyst desk</header><main>{content}</main></html>"""


def entry():
    options = "".join(f"<option>{s}</option>" for s in SERVICES)
    return f"""<h1>Analyze a ticket</h1><form method="post" action="/analyze">
    <label>Affected service<select name="service">{options}</select></label>
    <label>Ticket title<input name="title" maxlength="200" required></label>
    <label>Description<textarea name="description" rows="5" maxlength="5000"
    placeholder="Include the error message, symptoms and who is affected."></textarea></label>
    <button>Analyze ticket</button></form>"""


def review(row):
    result = json.loads(row["result"])
    body = f'<a href="/">Enter another ticket</a><h1>{escape(row["title"])}</h1>'
    body += f'<p>Review #{row["id"]} · {escape(row["service"])}</p><p>{escape(row["description"])}</p>'
    if result["action"] == "recommend":
        labels = " / ".join(escape(v) for v in result["classification"].values())
        body += f'<section><h2>Suggested resolution</h2><p>{labels}</p>{escape(result["resolution"])} <b>({escape(result["source"])})</b></section>'
    else:
        body += f'<section><h2>Clarification needed</h2>{escape(result["question"])}</section>'
    body += "<h2>Ranked evidence</h2>"
    if not result["matches"]:
        body += "<p>No matching historical cases.</p>"
    for match in result["matches"]:
        shared = ", ".join(escape(term) for term in match["shared_terms"])
        body += f'<section><b>{escape(match["id"])}</b> · Similarity {match["score"]:.3f}<blockquote>{escape(match["excerpt"])}</blockquote>Shared terms: {shared}</section>'
    options = "".join(f'<option {"selected" if d == row["decision"] else ""}>{d}</option>' for d in DECISIONS)
    saved = f'<p role="status">Saved feedback: {escape(row["decision"])}</p>' if row["decision"] else ""
    return body + f"""<form method="post" action="/review/{row['id']}"><h2>Analyst feedback</h2>{saved}
    <label>Decision<select required name="decision"><option value="">Choose a decision</option>{options}</select></label>
    <label>Review notes (optional)<textarea maxlength="2000" name="notes">{escape(row['notes'])}</textarea></label>
    <button>Save feedback</button></form>"""


def app(env, respond):
    path, method = env["PATH_INFO"], env["REQUEST_METHOD"]
    status, headers = "200 OK", [("Content-Type", "text/html; charset=utf-8"), ("Cache-Control", "no-store")]
    data = {}
    if method == "POST":
        length = int(env.get("CONTENT_LENGTH") or 0)
        if length > 100000:
            respond("413 Payload Too Large", headers)
            return [b"Ticket too large"]
        data = {k: v[0].strip() for k, v in parse_qs(env["wsgi.input"].read(length).decode()).items()}
    with closing(sqlite3.connect(DB)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY, service TEXT,
            title TEXT, description TEXT, result TEXT, analyzed_at TEXT DEFAULT CURRENT_TIMESTAMP,
            decision TEXT, notes TEXT DEFAULT '', reviewed_at TEXT)""")
        if path == "/" and method == "GET":
            body = entry()
        elif path == "/analyze" and method == "POST":
            service, title, description = (data.get(k, "") for k in ("service","title","description"))
            if service in SERVICES and 0 < len(title) <= 200 and len(description) <= 5000:
                result = analyze(HISTORY, service, title, description)
                cursor = db.execute("INSERT INTO reviews(service,title,description,result) VALUES(?,?,?,?)",
                                    (service,title,description,json.dumps(result)))
                status, body = "303 See Other", ""
                headers.append(("Location", f"/review/{cursor.lastrowid}"))
            else:
                status, body = "400 Bad Request", "Enter a valid service and ticket title."
        elif path.startswith("/review/") and path[8:].isascii() and path[8:].isdigit() and len(path[8:]) < 19:
            row = db.execute("SELECT * FROM reviews WHERE id=?", (path[8:],)).fetchone()
            if row is None:
                status, body = "404 Not Found", "Review not found."
            elif method == "GET":
                body = review(row)
            elif method == "POST" and data.get("decision") in DECISIONS and len(data.get("notes","")) <= 2000:
                db.execute("UPDATE reviews SET decision=?, notes=?, reviewed_at=CURRENT_TIMESTAMP WHERE id=?",
                           (data["decision"],data.get("notes",""),row["id"]))
                status, body = "303 See Other", ""
                headers.append(("Location", path))
            else:
                status, body = "400 Bad Request", "Choose a valid feedback decision."
        else:
            status, body = "404 Not Found", "Page not found."
    respond(status, headers)
    return [page(body).encode()]


if __name__ == "__main__":
    with make_server("127.0.0.1", 8765, app) as server:
        print("Analyst desk: http://127.0.0.1:8765", flush=True)
        server.serve_forever()
