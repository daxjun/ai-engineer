"""FR-06 / FR-08 / FR-09 SQLite persistence: audit trail, analyst feedback, MTTR timestamps."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime

from . import config as C

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ticket_ref TEXT, role TEXT,
  ticket_created_at TEXT, analyzed_at TEXT, recommendation_at TEXT, resolved_at TEXT,
  input_json TEXT, classification_json TEXT, evidence_json TEXT, recommendation_json TEXT, confidence_json TEXT,
  status TEXT DEFAULT 'OPEN', reviewer TEXT, reviewer_decision TEXT, path_used TEXT, notes TEXT,
  latency_ms REAL
);
CREATE TABLE IF NOT EXISTS feedback (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  analysis_id INTEGER, target_type TEXT, target_id TEXT, verdict TEXT, comment TEXT, reviewer TEXT, ts TEXT
);
"""


def now():
    return datetime.now().isoformat(timespec="seconds")


class Store:
    def __init__(self, path=C.DB_PATH):
        self.path = str(path)
        with self.conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def conn(self):
        c = sqlite3.connect(self.path)
        c.row_factory = sqlite3.Row
        try:
            yield c
            c.commit()
        finally:
            c.close()

    def save_analysis(self, ticket, role, cls, matches, recs, conf, latency_ms):
        ts = now()
        with self.conn() as c:
            cur = c.execute(
                """INSERT INTO analyses (ticket_ref, role, ticket_created_at, analyzed_at, recommendation_at, input_json,
                   classification_json, evidence_json, recommendation_json, confidence_json, latency_ms)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (ticket.get("ticket_ref"), role, ticket.get("created_at") or ts, ts, ts, json.dumps(ticket),
                 json.dumps(cls), json.dumps(matches), json.dumps(recs), json.dumps(conf), latency_ms))
            return cur.lastrowid

    def add_feedback(self, analysis_id, target_type, target_id, verdict, comment="", reviewer=""):
        with self.conn() as c:
            c.execute("INSERT INTO feedback (analysis_id,target_type,target_id,verdict,comment,reviewer,ts) VALUES (?,?,?,?,?,?,?)",
                      (analysis_id, target_type, target_id, verdict, comment, reviewer, now()))

    def resolve(self, analysis_id, decision, path_used="", notes="", reviewer="", resolved_at=None):
        with self.conn() as c:
            c.execute("""UPDATE analyses SET status=?, reviewer_decision=?, path_used=?, notes=?, reviewer=?, resolved_at=?
                         WHERE id=?""",
                      ("ESCALATED" if decision == "escalated" else "RESOLVED", decision, path_used, notes, reviewer,
                       resolved_at or now(), analysis_id))

    def feedback_weights(self):
        """per-ticket multiplier from analyst verdicts on matches/evidence: useful boosts, incorrect demotes"""
        w = {}
        with self.conn() as c:
            for r in c.execute("SELECT target_id, verdict FROM feedback WHERE target_type IN ('match','evidence')"):
                d = {"useful": 0.05, "incorrect": -0.15, "unresolved": -0.03}.get(r["verdict"], 0)
                w[r["target_id"]] = w.get(r["target_id"], 1.0) + d
        return {k: max(0.3, min(1.3, v)) for k, v in w.items()}

    def list_analyses(self, limit=100):
        with self.conn() as c:
            rows = c.execute("SELECT * FROM analyses ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            fb = c.execute("SELECT * FROM feedback ORDER BY id").fetchall()
        fbm = {}
        for f in fb:
            fbm.setdefault(f["analysis_id"], []).append(dict(f))
        out = []
        for r in rows:
            d = dict(r)
            for k in ("input_json", "classification_json", "evidence_json", "recommendation_json", "confidence_json"):
                d[k.replace("_json", "")] = json.loads(d.pop(k) or "null")
            d["feedback"] = fbm.get(r["id"], [])
            out.append(d)
        return out

    def get(self, analysis_id):
        for a in self.list_analyses(10000):
            if a["id"] == analysis_id:
                return a
        return None

    def stats(self):
        with self.conn() as c:
            fb = c.execute("SELECT target_type, verdict, COUNT(*) n FROM feedback GROUP BY target_type, verdict").fetchall()
            rows = c.execute("SELECT * FROM analyses").fetchall()
        mttr, decisions, levels = [], {}, {}
        for r in rows:
            conf = json.loads(r["confidence_json"] or "{}")
            levels[conf.get("level")] = levels.get(conf.get("level"), 0) + 1
            if r["reviewer_decision"]:
                decisions[r["reviewer_decision"]] = decisions.get(r["reviewer_decision"], 0) + 1
            if r["resolved_at"] and r["ticket_created_at"] and r["status"] == "RESOLVED":
                try:
                    h = (datetime.fromisoformat(r["resolved_at"]) - datetime.fromisoformat(r["ticket_created_at"])).total_seconds() / 3600
                    mttr.append(h)
                except ValueError:
                    pass
        return {
            "analyses": len(rows), "confidence_levels": levels, "reviewer_decisions": decisions,
            "feedback": [dict(f) for f in fb],
            "live_assisted_mttr_hours": round(sum(mttr) / len(mttr), 3) if mttr else None,
            "live_resolved_count": len(mttr),
        }
