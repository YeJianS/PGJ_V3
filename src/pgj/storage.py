"""SQLite persistence layer for PGJ V3 (teachers, classes, collector tokens, answer keys, submissions, reviews)."""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import secrets
import sqlite3
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_password(password: str, *, salt: str | None = None) -> str:
    s = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), s.encode("utf-8"), 120_000)
    return f"pbkdf2_sha256${s}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    parts = stored.split("$")
    # V3 format: pbkdf2_sha256$<salt>$<hex>
    if len(parts) == 3 and parts[0] == "pbkdf2_sha256":
        expected = hash_password(password, salt=parts[1])
        return hmac.compare_digest(expected, stored)
    # Legacy CAT_pgj_v2 format: pbkdf2-sha256$600000$<hex_salt>$<hex_dk>
    if len(parts) == 4 and parts[0] == "pbkdf2-sha256":
        try:
            rounds = int(parts[1])
            salt_bytes = bytes.fromhex(parts[2])
            actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, rounds).hex()
            return hmac.compare_digest(actual, parts[3])
        except (ValueError, TypeError):
            return False
    return False


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class PGJStore:
    """Thread-safe SQLite store (WAL mode) keeping private data under data_dir."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "photos").mkdir(exist_ok=True)
        (self.data_dir / "highlights").mkdir(exist_ok=True)
        self.db_path = self.data_dir / "pgj_v3.sqlite3"
        self._init_db()

    @contextlib.contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS teachers (
                    id TEXT PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    display_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    is_admin INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    teacher_id TEXT NOT NULL REFERENCES teachers(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS classes (
                    id TEXT PRIMARY KEY,
                    teacher_id TEXT NOT NULL REFERENCES teachers(id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    workbook_id TEXT NOT NULL DEFAULT 'WB-G2A-2025',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS students (
                    id TEXT PRIMARY KEY,
                    class_id TEXT NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
                    seat_no TEXT NOT NULL,
                    name TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1
                );
                CREATE TABLE IF NOT EXISTS device_tokens (
                    token_hash TEXT PRIMARY KEY,
                    device_id TEXT NOT NULL,
                    teacher_id TEXT NOT NULL REFERENCES teachers(id) ON DELETE CASCADE,
                    class_id TEXT NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
                    revoked INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS answer_keys (
                    workbook_id TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    data_json TEXT NOT NULL,
                    approved_by TEXT,
                    approved_at TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (workbook_id, page)
                );
                CREATE TABLE IF NOT EXISTS capture_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT UNIQUE NOT NULL,
                    teacher_id TEXT NOT NULL,
                    class_id TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    captured_at TEXT NOT NULL,
                    roster_sha256 TEXT NOT NULL,
                    original_sha256 TEXT NOT NULL,
                    page_shas_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'received',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS submissions (
                    id TEXT PRIMARY KEY,
                    teacher_id TEXT NOT NULL,
                    class_id TEXT NOT NULL,
                    student_id TEXT,
                    workbook_id TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    photo_sha256 TEXT NOT NULL,
                    status TEXT NOT NULL,
                    run_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS field_overrides (
                    submission_id TEXT NOT NULL REFERENCES submissions(id) ON DELETE CASCADE,
                    field_id TEXT NOT NULL,
                    teacher_verdict TEXT NOT NULL,
                    teacher_note TEXT NOT NULL DEFAULT '',
                    reviewed_by TEXT NOT NULL,
                    reviewed_at TEXT NOT NULL,
                    PRIMARY KEY (submission_id, field_id)
                );
                """
            )

    # --- Teachers & Sessions ---
    def create_teacher(
        self,
        *,
        teacher_id: str,
        username: str,
        display_name: str,
        password: str,
        is_admin: bool = False,
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO teachers(id, username, display_name, password_hash, is_admin, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (teacher_id, username, display_name, hash_password(password), int(is_admin), now),
            )
        return {"id": teacher_id, "username": username, "display_name": display_name, "is_admin": is_admin}

    def authenticate_teacher(self, username: str, password: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM teachers WHERE username = ?", (username,)).fetchone()
        if not row or not verify_password(password, row["password_hash"]):
            return None
        return {
            "id": row["id"],
            "username": row["username"],
            "display_name": row["display_name"],
            "is_admin": bool(row["is_admin"]),
        }

    def create_session(self, teacher_id: str) -> str:
        token = secrets.token_urlsafe(32)
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO sessions(token, teacher_id, created_at) VALUES (?, ?, ?)",
                (token, teacher_id, _utc_now()),
            )
        return token

    def get_teacher_by_session(self, token: str | None) -> dict[str, Any] | None:
        if not token:
            return None
        with self._conn() as conn:
            row = conn.execute(
                "SELECT t.id, t.username, t.display_name, t.is_admin "
                "FROM sessions s JOIN teachers t ON s.teacher_id = t.id WHERE s.token = ?",
                (token,),
            ).fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "username": row["username"],
            "display_name": row["display_name"],
            "is_admin": bool(row["is_admin"]),
        }

    def delete_session(self, token: str | None) -> None:
        if not token:
            return
        with self._conn() as conn:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))

    # --- Classes, Students & Device Tokens ---
    def create_class(
        self,
        *,
        class_id: str,
        teacher_id: str,
        name: str,
        workbook_id: str = "WB-G2A-2025",
    ) -> dict[str, Any]:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO classes(id, teacher_id, name, workbook_id, created_at) VALUES (?, ?, ?, ?, ?)",
                (class_id, teacher_id, name, workbook_id, _utc_now()),
            )
        return {"id": class_id, "teacher_id": teacher_id, "name": name, "workbook_id": workbook_id}

    def add_student(self, *, student_id: str, class_id: str, seat_no: str, name: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO students(id, class_id, seat_no, name, active) VALUES (?, ?, ?, ?, 1)",
                (student_id, class_id, seat_no, name),
            )

    def list_classes_for_teacher(self, teacher_id: str) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, name, workbook_id, created_at FROM classes WHERE teacher_id = ? ORDER BY name",
                (teacher_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def issue_device_token(self, *, device_id: str, teacher_id: str, class_id: str, raw_token: str | None = None) -> str:
        token = raw_token or secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO device_tokens(token_hash, device_id, teacher_id, class_id, revoked, created_at) "
                "VALUES (?, ?, ?, ?, 0, ?)",
                (token_hash, device_id, teacher_id, class_id, _utc_now()),
            )
        return token

    def verify_device_token(self, raw_token: str | None) -> dict[str, Any] | None:
        if not raw_token:
            return None
        token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
        with self._conn() as conn:
            row = conn.execute(
                "SELECT device_id, teacher_id, class_id FROM device_tokens WHERE token_hash = ? AND revoked = 0",
                (token_hash,),
            ).fetchone()
        return dict(row) if row else None

    def get_class_roster(self, class_id: str) -> dict[str, Any]:
        with self._conn() as conn:
            cls = conn.execute("SELECT id, name, workbook_id FROM classes WHERE id = ?", (class_id,)).fetchone()
            if not cls:
                raise KeyError(class_id)
            students = conn.execute(
                "SELECT id, seat_no, name FROM students WHERE class_id = ? AND active = 1 ORDER BY seat_no, id",
                (class_id,),
            ).fetchall()
        student_list = [{"id": s["id"], "number": s["seat_no"], "name": s["name"]} for s in students]
        roster_sha = hashlib.sha256(
            json.dumps(student_list, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return {
            "id": cls["id"],
            "name": cls["name"],
            "workbook_id": cls["workbook_id"],
            "roster_sha256": roster_sha,
            "students": student_list,
        }

    # --- Answer Keys ---
    def save_answer_key(
        self,
        ak: dict[str, Any],
        *,
        approved_by: str | None = None,
    ) -> dict[str, Any]:
        now = _utc_now()
        wb = str(ak.get("workbook_id") or "WB-G2A-2025")
        page = int(ak["page"])
        status = str(ak.get("status") or "draft")
        approved_at = now if status == "teacher_approved" and approved_by else None
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO answer_keys(workbook_id, page, status, data_json, approved_by, approved_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(workbook_id, page) DO UPDATE SET "
                "status=excluded.status, data_json=excluded.data_json, "
                "approved_by=excluded.approved_by, approved_at=excluded.approved_at, updated_at=excluded.updated_at",
                (wb, page, status, json.dumps(ak, ensure_ascii=False), approved_by, approved_at, now),
            )
        return ak

    def get_answer_key(self, workbook_id: str, page: int) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT data_json FROM answer_keys WHERE workbook_id = ? AND page = ?",
                (workbook_id, page),
            ).fetchone()
        return json.loads(row["data_json"]) if row else None

    def list_answer_keys(self, workbook_id: str | None = None) -> list[dict[str, Any]]:
        with self._conn() as conn:
            if workbook_id:
                rows = conn.execute(
                    "SELECT workbook_id, page, status, approved_by, approved_at, updated_at "
                    "FROM answer_keys WHERE workbook_id = ? ORDER BY page",
                    (workbook_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT workbook_id, page, status, approved_by, approved_at, updated_at "
                    "FROM answer_keys ORDER BY workbook_id, page"
                ).fetchall()
        return [dict(r) for r in rows]

    # --- Photos & Capture Events (idempotent) ---
    def store_photo_bytes(self, raw: bytes) -> tuple[str, Path]:
        sha = sha256_bytes(raw)
        path = self.data_dir / "photos" / f"{sha}.jpg"
        if not path.is_file():
            path.write_bytes(raw)
        return sha, path

    def photo_path(self, sha: str) -> Path:
        return self.data_dir / "photos" / f"{sha}.jpg"

    def record_capture_event(
        self,
        *,
        event_id: str,
        teacher_id: str,
        class_id: str,
        device_id: str,
        captured_at: str,
        roster_sha256: str,
        original_bytes: bytes,
        page_bytes_list: list[bytes],
    ) -> dict[str, Any]:
        orig_sha, _ = self.store_photo_bytes(original_bytes)
        page_shas = [self.store_photo_bytes(b)[0] for b in page_bytes_list]
        now = _utc_now()
        with self._conn() as conn:
            existing = conn.execute(
                "SELECT * FROM capture_events WHERE event_id = ?", (event_id,)
            ).fetchone()
            if existing:
                return {
                    "event_id": existing["event_id"],
                    "seq": existing["seq"],
                    "status": existing["status"],
                    "duplicate": True,
                    "original_sha256": existing["original_sha256"],
                    "page_shas": json.loads(existing["page_shas_json"]),
                }
            cur = conn.execute(
                "INSERT INTO capture_events(event_id, teacher_id, class_id, device_id, captured_at, "
                "roster_sha256, original_sha256, page_shas_json, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'received', ?)",
                (
                    event_id,
                    teacher_id,
                    class_id,
                    device_id,
                    captured_at,
                    roster_sha256,
                    orig_sha,
                    json.dumps(page_shas),
                    now,
                ),
            )
            seq = cur.lastrowid
        return {
            "event_id": event_id,
            "seq": seq,
            "status": "received",
            "duplicate": False,
            "original_sha256": orig_sha,
            "page_shas": page_shas,
        }

    def get_capture_event(self, event_id: str, *, class_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM capture_events WHERE event_id = ? AND class_id = ?",
                (event_id, class_id),
            ).fetchone()
        if not row:
            return None
        return {
            "event_id": row["event_id"],
            "seq": row["seq"],
            "status": row["status"],
            "captured_at": row["captured_at"],
            "original_sha256": row["original_sha256"],
            "page_shas": json.loads(row["page_shas_json"]),
        }

    def list_capture_updates(self, *, class_id: str, after: int = 0) -> dict[str, Any]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT seq, event_id, status, captured_at FROM capture_events "
                "WHERE class_id = ? AND seq > ? ORDER BY seq ASC LIMIT 100",
                (class_id, after),
            ).fetchall()
        events = [dict(r) for r in rows]
        cursor = events[-1]["seq"] if events else after
        return {"cursor": cursor, "events": events, "source_entry": None}

    def claim_next_received_event(self) -> dict[str, Any] | None:
        """Atomically claim one 'received' capture event for background grading."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM capture_events WHERE status = 'received' ORDER BY seq ASC LIMIT 1"
            ).fetchone()
            if not row:
                return None
            cur = conn.execute(
                "UPDATE capture_events SET status = 'grading' WHERE seq = ? AND status = 'received'",
                (row["seq"],),
            )
            if cur.rowcount != 1:
                return None
        return {
            "seq": row["seq"],
            "event_id": row["event_id"],
            "teacher_id": row["teacher_id"],
            "class_id": row["class_id"],
            "device_id": row["device_id"],
            "captured_at": row["captured_at"],
            "original_sha256": row["original_sha256"],
            "page_shas": json.loads(row["page_shas_json"]),
        }

    def update_capture_event_status(self, event_id: str, status: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE capture_events SET status = ? WHERE event_id = ?",
                (status, event_id),
            )

    def get_class_workbook_id(self, class_id: str) -> str:
        with self._conn() as conn:
            row = conn.execute("SELECT workbook_id FROM classes WHERE id = ?", (class_id,)).fetchone()
        return str(row["workbook_id"]) if row else "WB-G2A-2025"

    def find_student_by_seat_no(self, class_id: str, seat_no: str | None) -> str | None:
        if not seat_no:
            return None
        norm = seat_no.strip().lstrip("0") or "0"
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, seat_no FROM students WHERE class_id = ? AND active = 1",
                (class_id,),
            ).fetchall()
        for r in rows:
            s = str(r["seat_no"]).strip()
            if s == seat_no.strip() or (s.lstrip("0") or "0") == norm:
                return str(r["id"])
        return None

    def get_students_map(self, teacher_id: str) -> dict[str, dict[str, str]]:
        """Map student_id -> {number, name, label} for all classes owned by teacher."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT s.id, s.seat_no, s.name FROM students s "
                "JOIN classes c ON s.class_id = c.id WHERE c.teacher_id = ?",
                (teacher_id,),
            ).fetchall()
        out: dict[str, dict[str, str]] = {}
        for r in rows:
            num = str(r["seat_no"]).strip()
            name = str(r["name"]).strip()
            out[str(r["id"])] = {"number": num, "name": name, "label": f"{num}号 {name}"}
        return out

    # --- Submissions & Teacher Overrides ---
    def save_submission(
        self,
        *,
        submission_id: str,
        teacher_id: str,
        class_id: str,
        student_id: str | None,
        run: dict[str, Any],
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO submissions(id, teacher_id, class_id, student_id, workbook_id, page, "
                "photo_sha256, status, run_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'graded', ?, ?)",
                (
                    submission_id,
                    teacher_id,
                    class_id,
                    student_id,
                    run.get("workbook_id") or "WB-G2A-2025",
                    int(run["page"]),
                    run["frozen_inputs"]["photo_sha256"],
                    json.dumps(run, ensure_ascii=False),
                    run.get("created_at") or _utc_now(),
                ),
            )

    def get_submission(self, submission_id: str, *, teacher_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM submissions WHERE id = ? AND teacher_id = ?",
                (submission_id, teacher_id),
            ).fetchone()
            if not row:
                return None
            ov_rows = conn.execute(
                "SELECT field_id, teacher_verdict, teacher_note, reviewed_by, reviewed_at "
                "FROM field_overrides WHERE submission_id = ?",
                (submission_id,),
            ).fetchall()
        run = json.loads(row["run_json"])
        overrides = {r["field_id"]: dict(r) for r in ov_rows}
        return {
            "id": row["id"],
            "class_id": row["class_id"],
            "student_id": row["student_id"],
            "workbook_id": row["workbook_id"],
            "page": row["page"],
            "photo_sha256": row["photo_sha256"],
            "run": run,
            "overrides": overrides,
        }

    def list_submissions_for_teacher(
        self,
        teacher_id: str,
        *,
        class_id: str | None = None,
        page: int | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT id FROM submissions WHERE teacher_id = ?"
        params: list[Any] = [teacher_id]
        if class_id:
            query += " AND class_id = ?"
            params.append(class_id)
        if page is not None:
            query += " AND page = ?"
            params.append(page)
        query += " ORDER BY created_at DESC"
        with self._conn() as conn:
            ids = [r["id"] for r in conn.execute(query, params).fetchall()]
        out = []
        for sid in ids:
            sub = self.get_submission(sid, teacher_id=teacher_id)
            if sub:
                out.append(sub)
        return out

    def save_field_override(
        self,
        *,
        submission_id: str,
        field_id: str,
        teacher_verdict: str,
        teacher_note: str,
        reviewed_by: str,
    ) -> dict[str, Any]:
        if teacher_verdict not in ("correct", "incorrect"):
            raise ValueError("teacher_verdict must be 'correct' or 'incorrect'")
        now = _utc_now()
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO field_overrides(submission_id, field_id, teacher_verdict, "
                "teacher_note, reviewed_by, reviewed_at) VALUES (?, ?, ?, ?, ?, ?)",
                (submission_id, field_id, teacher_verdict, teacher_note, reviewed_by, now),
            )
        return {
            "submission_id": submission_id,
            "field_id": field_id,
            "teacher_verdict": teacher_verdict,
            "teacher_note": teacher_note,
            "reviewed_by": reviewed_by,
            "reviewed_at": now,
        }
