"""Local API for synthetic service-desk cases."""
import csv
import io
import json
import sqlite3
from contextlib import closing, asynccontextmanager
from datetime import datetime, timezone
from statistics import mean
from typing import Literal

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from analyst import DB
import team_engine

HISTORY = team_engine.history()
SERVICES = sorted({r["service"] for r in HISTORY})


def connection():
    db = sqlite3.connect(DB)
    db.row_factory = sqlite3.Row
    return db


@asynccontextmanager
async def lifespan(app):
    team_engine.resources()
    with closing(connection()) as db, db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY, service TEXT,
          title TEXT, description TEXT, result TEXT, analyzed_at TEXT DEFAULT CURRENT_TIMESTAMP,
          decision TEXT, notes TEXT DEFAULT '', reviewed_at TEXT);
        CREATE TABLE IF NOT EXISTS timing(review_id INTEGER PRIMARY KEY, created TEXT, resolved TEXT);
        CREATE TABLE IF NOT EXISTS feedback(id INTEGER PRIMARY KEY, review_id INTEGER,
          target TEXT, decision TEXT, notes TEXT, recorded TEXT DEFAULT CURRENT_TIMESTAMP);
        """)
    yield


app = FastAPI(title="IT Ticket Assistant", lifespan=lifespan)


class Ticket(BaseModel):
    service: str
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=5000)
    created_at: datetime | None = None


class Feedback(BaseModel):
    analysis_id: int
    target: str = "recommendation"
    decision: Literal["Useful", "Incorrect", "Unresolved"]
    notes: str = Field(default="", max_length=2000)


def now():
    return datetime.now(timezone.utc)


@app.post("/analyze")
def submit(ticket: Ticket):
    start = now()
    created = ticket.created_at or start
    if created.tzinfo is None or created > start:
        raise HTTPException(422, "Creation time must include a timezone and be in the past.")
    title, description = ticket.title.strip(), ticket.description.strip()
    if ticket.service not in SERVICES or len(title)<3 or (description and len(description)<3):
        raise HTTPException(422, "Choose a supported service and enter at least three characters in each supplied text field.")
    result = team_engine.run(ticket.service, title, description, created)
    recommended = now().isoformat()
    with closing(connection()) as db, db:
        ident = db.execute("INSERT INTO reviews(service,title,description,result,analyzed_at) VALUES(?,?,?,?,?)",
                           (ticket.service,team_engine.redact(title).text,team_engine.redact(description).text,json.dumps(result),recommended)).lastrowid
        db.execute("INSERT INTO timing(review_id,created) VALUES(?,?)",(ident,created.isoformat()))
    return {"analysis_id": ident, "recommended_at": recommended, **result}


@app.get("/analyses")
def recent():
    with closing(connection()) as db:
        return [dict(r) for r in db.execute("SELECT id,title,service FROM reviews ORDER BY id DESC LIMIT 100")]


@app.get("/services")
def services():
    return SERVICES


@app.get("/analyses/{ident}")
def detail(ident: int):
    with closing(connection()) as db:
        row = db.execute("""SELECT reviews.*,created,resolved FROM reviews LEFT JOIN timing
                            ON reviews.id=timing.review_id WHERE reviews.id=?""",(ident,)).fetchone()
        if row is None:
            raise HTTPException(404,"Unknown analysis")
        feedback = [dict(r) for r in db.execute("SELECT * FROM feedback WHERE review_id=? ORDER BY id DESC",(ident,))]
        return {**dict(row),"result":json.loads(row["result"]),"feedback":feedback}


@app.post("/feedback")
def feedback(item: Feedback):
    analysis = detail(item.analysis_id)
    targets = {"recommendation", *(m["id"] for m in analysis["result"]["matches"])}
    if item.target not in targets:
        raise HTTPException(422,"Choose a source shown in this analysis.")
    with closing(connection()) as db, db:
        db.execute("INSERT INTO feedback(review_id,target,decision,notes) VALUES(?,?,?,?)",
                   (item.analysis_id,item.target,item.decision,item.notes))
        if item.target == "recommendation":
            db.execute("UPDATE reviews SET decision=?,notes=?,reviewed_at=CURRENT_TIMESTAMP WHERE id=?",
                       (item.decision,item.notes,item.analysis_id))
    return {"saved":True}


@app.post("/analyses/{ident}/resolve")
def resolve(ident: int):
    with closing(connection()) as db, db:
        changed = db.execute("UPDATE timing SET resolved=COALESCE(resolved,?) WHERE review_id=?",(now().isoformat(),ident))
        if not changed.rowcount:
            raise HTTPException(404,"No recorded creation time for this analysis.")
    return {"resolved":True}


@app.get("/tickets")
def search(service: str="", category: str="", environment: str="", status: str="", q: str=""):
    filters = {"service":service,"category":category,"environment":environment,"status":status}
    return [r for r in HISTORY if all(not v or r[k].casefold()==v.casefold() for k,v in filters.items())
            and q.casefold() in " ".join([r["id"],r["title"],r["description"]]).casefold()]


def summary(pairs):
    minutes = [(datetime.fromisoformat(end)-datetime.fromisoformat(start)).total_seconds()/60 for start,end in pairs]
    return {"count":len(minutes),"mean_minutes":round(mean(minutes),3) if minutes else None}


@app.get("/mttr")
def mttr():
    with closing(connection()) as db:
        assisted = list(db.execute("""SELECT created,resolved,result FROM timing JOIN reviews
                                      ON reviews.id=timing.review_id WHERE resolved IS NOT NULL"""))
    groups = {}
    for r in HISTORY:
        groups.setdefault(r["category"], {"history":[], "assisted":[]})["history"].append((r["created_at"],r["resolved_at"]))
    for r in assisted:
        category = json.loads(r["result"]).get("classification",{}).get("category","Unclassified")
        groups.setdefault(category, {"history":[], "assisted":[]})["assisted"].append((r["created"],r["resolved"]))
    return {"synthetic_history":summary((r["created_at"],r["resolved_at"]) for r in HISTORY),
            "assisted":summary((r["created"],r["resolved"]) for r in assisted),
            "categories":{k:{name:summary(pairs) for name,pairs in cohorts.items()} for k,cohorts in groups.items()}}


@app.get("/audit/export")
def export():
    with closing(connection()) as db:
        rows = db.execute("""SELECT r.*,t.created,t.resolved,f.target,f.decision AS feedback_decision,
          f.notes AS feedback_notes,f.recorded FROM reviews r LEFT JOIN timing t ON t.review_id=r.id
          LEFT JOIN feedback f ON f.review_id=r.id ORDER BY r.id,f.id""")
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow([col[0] for col in rows.description])
        for row in rows:
            writer.writerow(["'"+s if isinstance(s,str) and s.lstrip().startswith(("=","+","-","@")) else s for s in row])
    return Response(output.getvalue(),media_type="text/csv")
