import json
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from src.config import get_settings


def init_db() -> None:
    path = get_settings().database_file
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS rag_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            route TEXT,
            used_web INTEGER DEFAULT 0,
            support_status TEXT,
            usefulness TEXT,
            trace_json TEXT,
            sources_json TEXT,
            query_type TEXT NOT NULL DEFAULT 'internal'
        )
        """)
        conn.execute("""CREATE TABLE IF NOT EXISTS fallback_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
            query TEXT NOT NULL, trigger_reason TEXT NOT NULL, result_count INTEGER NOT NULL,
            query_type TEXT NOT NULL DEFAULT 'internal'
        )""")
        try:
            conn.execute("ALTER TABLE rag_audit ADD COLUMN query_type TEXT NOT NULL DEFAULT 'internal'")
        except sqlite3.OperationalError:
            pass
        conn.commit()


def classify_query_type(question: str) -> str:
    external_markers = ("latest", "current", "today", "internet", "web search", "public documentation", "news")
    q = (question or "").lower()
    return "external" if any(marker in q for marker in external_markers) else "internal"


def save_audit(question: str, result: dict) -> None:
    path = get_settings().database_file
    with sqlite3.connect(path) as conn:
        conn.execute(
            """INSERT INTO rag_audit
            (created_at, question, answer, route, used_web, support_status, usefulness, trace_json, sources_json, query_type)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                datetime.now(timezone.utc).isoformat(),
                question,
                result.get("answer", ""),
                result.get("route", ""),
                int(bool(result.get("used_web_search"))),
                result.get("support_status", ""),
                result.get("usefulness", ""),
                json.dumps(result.get("trace", []), ensure_ascii=False),
                json.dumps(result.get("sources", []), ensure_ascii=False),
                classify_query_type(question),
            ),
        )
        conn.commit()


def latest_audits(limit: int = 25):
    path = get_settings().database_file
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM rag_audit ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def _db_path():
    return get_settings().database_file

def _job_db_path():
    # Share the exact SQLite file used by LangGraph's SqliteSaver checkpointer.
    return Path(__file__).resolve().parents[1] / "data" / "langgraph_memory.sqlite"

def create_ingestion_job(job_id: str, filename: str):
    now = datetime.now(timezone.utc).isoformat()
    _job_db_path().parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(_job_db_path()) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS ingestion_jobs (job_id TEXT PRIMARY KEY, filename TEXT NOT NULL, status TEXT NOT NULL, progress_json TEXT NOT NULL DEFAULT '{}', error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)")
        conn.execute("INSERT INTO ingestion_jobs(job_id,filename,status,progress_json,created_at,updated_at) VALUES(?,?, 'queued', ?, ?, ?)", (job_id, filename, json.dumps({"stage":"queued","chunks_indexed":0}), now, now))


def update_ingestion_job(job_id: str, status: str, progress=None, error=None):
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(_job_db_path()) as conn:
        conn.execute("UPDATE ingestion_jobs SET status=?,progress_json=?,error=?,updated_at=? WHERE job_id=?", (status, json.dumps(progress or {}, ensure_ascii=False), error, now, job_id))


def get_ingestion_job(job_id: str):
    with sqlite3.connect(_job_db_path()) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM ingestion_jobs WHERE job_id=?", (job_id,)).fetchone()
    if not row: return None
    item = dict(row); item["progress"] = json.loads(item.pop("progress_json")); return item


def log_fallback(query: str, reason: str, result_count: int, query_type: str = "internal"):
    with sqlite3.connect(_db_path()) as conn:
        conn.execute("INSERT INTO fallback_audit(created_at,query,trigger_reason,result_count,query_type) VALUES(?,?,?,?,?)", (datetime.now(timezone.utc).isoformat(), query, reason, result_count, query_type))


def fallback_metrics():
    with sqlite3.connect(_db_path()) as conn:
        total = conn.execute("SELECT COUNT(*) FROM fallback_audit").fetchone()[0]
        fallback_rows = conn.execute("SELECT query_type,COUNT(*) n FROM fallback_audit GROUP BY query_type").fetchall()
        query_rows = conn.execute("SELECT query_type,COUNT(*) n FROM rag_audit GROUP BY query_type").fetchall()
    totals = {k:n for k,n in query_rows}
    by_type = {k: {"fallback_count": n, "query_count": totals.get(k,0), "rate": round(n/max(totals.get(k,0),1),4)} for k,n in fallback_rows}
    for key, count in totals.items():
        by_type.setdefault(key, {"fallback_count":0,"query_count":count,"rate":0.0})
    return {"total_fallback_count": total, "fallback_rate_per_query_type": by_type, "queries_audited": sum(totals.values())}
