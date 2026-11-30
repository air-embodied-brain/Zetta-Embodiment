"""SQLite job/history store with atomic project serialization and durable revisions."""
from __future__ import annotations
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import time
import uuid

class Conflict(ValueError):
    pass

class Store:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "state.sqlite3"
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL, spec TEXT NOT NULL,
                    revision TEXT, created REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id),
                    request TEXT NOT NULL, status TEXT NOT NULL, pid INTEGER,
                    created REAL NOT NULL, updated REAL NOT NULL, error TEXT);
                CREATE UNIQUE INDEX IF NOT EXISTS one_active_job
                    ON jobs(project_id) WHERE status IN ('queued','running');
                CREATE UNIQUE INDEX IF NOT EXISTS one_unfinished_job
                    ON jobs(project_id) WHERE status IN ('queued','running','waiting_for_proposal');
                CREATE TABLE IF NOT EXISTS events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, project_id TEXT NOT NULL,
                    job_id TEXT, kind TEXT NOT NULL, payload TEXT NOT NULL, created REAL NOT NULL);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def project(self, project_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
        if row is None:
            raise KeyError(project_id)
        row = dict(row)
        row["spec"] = json.loads(row["spec"])
        return row

    def create_project(self, spec, revision):
        pid = uuid.uuid4().hex
        try:
            with self.connect() as db:
                db.execute("INSERT INTO projects VALUES (?,?,?,?,?)",
                           (pid, spec["name"], json.dumps(spec), revision, time.time()))
        except sqlite3.IntegrityError as exc:
            raise Conflict("A project with this name already exists") from exc
        return self.project(pid)

    def create_job(self, project_id, request):
        self.project(project_id)
        jid, now = uuid.uuid4().hex, time.time()
        try:
            with self.connect() as db:
                db.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?)",
                           (jid, project_id, json.dumps(request), "queued", None, now, now, None))
        except sqlite3.OperationalError:
            # No schema fallback: an incompatible database must fail explicitly.
            raise
        except sqlite3.IntegrityError as exc:
            raise Conflict("This project already has an active job") from exc
        return self.job(jid)

    def job(self, job_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        row = dict(row); row["request"] = json.loads(row["request"])
        return row

    def update_job(self, job_id, status, *, pid=None, error=None):
        if status not in {"queued", "running", "completed", "failed", "waiting_for_proposal", "interrupted"}:
            raise ValueError("Unknown job state")
        with self.connect() as db:
            db.execute("UPDATE jobs SET status=?,pid=COALESCE(?,pid),updated=?,error=? WHERE id=?",
                       (status, pid, time.time(), error, job_id))

    def set_job_pid(self, job_id, pid):
        with self.connect() as db:
            db.execute("UPDATE jobs SET pid=? WHERE id=?", (pid, job_id))

    def event(self, project_id, job_id, kind, payload):
        with self.connect() as db:
            db.execute("INSERT INTO events(project_id,job_id,kind,payload,created) VALUES(?,?,?,?,?)",
                       (project_id, job_id, kind, json.dumps(payload, allow_nan=False), time.time()))

    def promote(self, project_id, job_id, base_revision, new_revision, gate):
        if not gate.get("passed"):
            raise ValueError("Cannot promote a candidate without a passing gate")
        with self.connect() as db:
            changed = db.execute("UPDATE projects SET revision=? WHERE id=? AND revision=?",
                                 (new_revision, project_id, base_revision)).rowcount
            if changed != 1:
                raise Conflict("Stale candidate revision")
            db.execute("INSERT INTO events(project_id,job_id,kind,payload,created) VALUES(?,?,?,?,?)",
                       (project_id, job_id, "promotion", json.dumps({"before": base_revision,
                        "after": new_revision, "gate": gate}, allow_nan=False), time.time()))

    def history(self, project_id, after=0):
        self.project(project_id)
        with self.connect() as db:
            rows = db.execute("SELECT * FROM events WHERE project_id=? AND seq>? ORDER BY seq",
                              (project_id, after)).fetchall()
        return [{**dict(row), "payload": json.loads(row["payload"])} for row in rows]
