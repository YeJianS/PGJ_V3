"""SQLite persistence layer for PGJ V3 (teachers, classes, collector tokens, answer keys, submissions, reviews)."""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import unicodedata
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .collector_feedback import device_summary, display_questions, student_verdicts
from .response_units import UnitPlan, project_units, unit_plan
from .time_utils import beijing_now_iso, iso_to_epoch_seconds, to_beijing_iso

# Statuses that appear in the teacher's actionable "待处理照片" inbox badge
ACTIONABLE_CAPTURE_STATUSES = (
    "unknown_class",
    "unknown_student",
    "unknown_page",
    "unknown_workbook",
    "awaiting_answer_key",
    "failed",
)


def _resolved_receipt(event: sqlite3.Row, pages: list[sqlite3.Row]) -> str:
    """Reconcile an old inbox receipt without masking a lost page or a pending sibling."""
    original = event["status"]
    if original not in ("blank_candidate", *ACTIONABLE_CAPTURE_STATUSES) or not pages:
        return original
    if original == "failed" and len(pages) < max(1, len(json.loads(event["page_shas_json"]))):
        return original
    statuses = {p["status"] for p in pages}
    order = ("processing", "requeued", "failed", "unknown_class", "unknown_student", "unknown_page",
             "unknown_workbook", "awaiting_answer_key", "graded", "archived_marked", "blank_candidate", "discarded")
    return next((s for s in order if s in statuses), original)


DEFAULT_WORKBOOKS = [
    ("WB-G2A-2025", "二年级上册数学课堂作业本", 2, "curriculum-g2a.json", ""),
]
UNASSIGNED_WORKBOOK_ID = "__UNASSIGNED__"
PRECHECK_FAILED = "PrecheckFailed"

# Collector and teacher reports share the same eligible scans. A scan can
# arrive late, be reassigned, or be withdrawn after a submission was saved.
GRADED_SCAN_HISTORY = """
    SELECT sub.id, sub.workbook_id, sub.page, sub.student_id,
           COALESCE(e.captured_at, sub.created_at) AS captured_at
    FROM submissions sub
    JOIN students s ON s.id=sub.student_id AND s.class_id=sub.class_id AND s.active=1
    LEFT JOIN capture_pages p ON p.id=sub.id OR p.submission_id=sub.id
    LEFT JOIN capture_events e ON e.event_id=p.event_id
    WHERE sub.class_id=? AND sub.status='graded' AND (p.id IS NULL OR (p.status='graded'
          AND p.class_id=sub.class_id AND p.student_id=sub.student_id))
"""

UNSCORED_SCAN_HISTORY = """
    SELECT p.id, p.workbook_id, p.page, p.student_id, p.status, p.updated_at,
           COALESCE(e.captured_at, p.created_at) AS captured_at
    FROM capture_pages p JOIN students s ON s.id=p.student_id AND s.class_id=p.class_id AND s.active=1
    LEFT JOIN capture_events e ON e.event_id=p.event_id
    WHERE p.class_id=? AND p.page IS NOT NULL AND p.workbook_id IS NOT NULL
      AND p.status IN ('archived_marked','awaiting_answer_key','requeued','processing','failed')
    ORDER BY julianday(COALESCE(e.captured_at, p.created_at)), p.id
"""


def _normalize_class_digits(label: str | None) -> str:
    if not label:
        return ""
    s = re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(label)))
    match = re.fullmatch(r"(?:班级:?)?([0-9]+)班?", s)
    if match:
        return match[1]
    match = re.fullmatch(r"([一二三四五六])(?:年级)?\(([0-9]{1,2})\)班?", s)
    if match:
        return f"{'一二三四五六'.index(match[1]) + 1}{int(match[2]):02}"
    return s.casefold()


def workbook_by_prefix(workbooks: list[dict[str, Any]], prefix: str) -> str | None:
    def normalize(tag: str) -> str:
        return "".join(unicodedata.normalize("NFKC", tag).split()).casefold()

    matches = [w["id"] for w in workbooks if w.get("prefix_tag") and normalize(w["prefix_tag"]) == normalize(prefix)]
    return matches[0] if len(matches) == 1 else None


def _normalize_seat_no(raw: str) -> str:
    """Pad single-digit numeric student numbers to 2 digits (e.g. '1' -> '01')."""
    s = str(raw).strip()
    if s.isdigit() and len(s) < 2:
        return s.zfill(2)
    return s


def _bj_ts(value: str | None) -> str | None:
    return to_beijing_iso(value) if value else value


def decode_answer_key(data_json: str) -> dict[str, Any]:
    """Normalize the same document used to compute a submission's frozen key hash."""
    ak = json.loads(data_json)
    dm = ak.get("draft_meta")
    if isinstance(dm, dict) and dm.get("created_at"):
        dm["created_at"] = _bj_ts(dm.get("created_at"))
    return ak


class ReviewConflict(ValueError):
    """A teacher acted on a stale submission or on an answer no longer visible."""


def decode_submission(raw: str, review_plan: str | None) -> dict:
    run = json.loads(raw)
    if review_plan and "answer_units" not in run:
        saved = json.loads(review_plan)
        if saved["digest"] == run.get("frozen_inputs", {}).get("answer_key_sha256"):
            run["answer_units"] = saved["groups"]
            if "display_questions" not in run:
                run["display_questions"] = saved["questions"]
    return run


def legacy_unit_plan(conn: sqlite3.Connection, workbook: str, page: int) -> UnitPlan:
    """Read only the boundaries for a legacy scan within the caller's transaction."""
    row = conn.execute("SELECT data_json FROM answer_keys WHERE workbook_id=? AND page=? AND status='teacher_approved'",
                       (workbook, page)).fetchone()
    return unit_plan(decode_answer_key(row[0]) if row else None)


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
                CREATE TABLE IF NOT EXISTS workbooks (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    grade INTEGER NOT NULL DEFAULT 2,
                    curriculum_file TEXT NOT NULL DEFAULT 'curriculum-g2a.json',
                    prefix_tag TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS class_workbooks (
                    class_id TEXT NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
                    workbook_id TEXT NOT NULL REFERENCES workbooks(id) ON DELETE CASCADE,
                    is_default INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (class_id, workbook_id)
                );
                CREATE TABLE IF NOT EXISTS capture_pages (
                    id TEXT PRIMARY KEY,
                    event_id TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    teacher_id TEXT NOT NULL,
                    class_id TEXT,
                    workbook_id TEXT,
                    page INTEGER,
                    student_id TEXT,
                    photo_sha256 TEXT NOT NULL,
                    status TEXT NOT NULL,
                    detected_class TEXT,
                    detected_student_no TEXT,
                    detected_prefix TEXT,
                    has_blue_star INTEGER NOT NULL DEFAULT 0,
                    force_unmarked INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT NOT NULL DEFAULT '',
                    submission_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS blank_candidate_runs (
                    id INTEGER PRIMARY KEY,
                    capture_page_id TEXT NOT NULL REFERENCES capture_pages(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL,
                    run_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS page_corrections (
                    previous_id TEXT PRIMARY KEY,
                    capture_page_id TEXT NOT NULL,
                    replacement_id TEXT UNIQUE NOT NULL,
                    target_page INTEGER NOT NULL,
                    corrected_by TEXT NOT NULL,
                    corrected_at TEXT NOT NULL,
                    submission_json TEXT NOT NULL,
                    overrides_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS corrections_by_capture ON page_corrections(capture_page_id);
                CREATE TABLE IF NOT EXISTS source_batches (
                    batch_id TEXT PRIMARY KEY,
                    device_id TEXT NOT NULL,
                    teacher_id TEXT NOT NULL,
                    class_id TEXT NOT NULL,
                    workbook_id TEXT,
                    state TEXT NOT NULL DEFAULT 'open',
                    created_at TEXT NOT NULL,
                    closed_at TEXT
                );
                CREATE INDEX IF NOT EXISTS capture_pages_by_submission ON capture_pages(submission_id);
                CREATE INDEX IF NOT EXISTS capture_pages_by_event ON capture_pages(event_id, position);
                CREATE INDEX IF NOT EXISTS submissions_by_class ON submissions(class_id, workbook_id, page, student_id);
                CREATE TABLE IF NOT EXISTS source_spreads (
                    batch_id TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    captured_at TEXT NOT NULL,
                    page_shas_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (batch_id, position)
                );
                """
            )
            self._ensure_columns(conn)
            self._ensure_feedback_triggers(conn)
            # Only seed default workbook when table is completely empty (never resurrect deleted workbooks)
            wb_cnt = int(conn.execute("SELECT COUNT(*) FROM workbooks").fetchone()[0])
            if wb_cnt == 0:
                now = beijing_now_iso()
                for wb_id, name, grade, cur_file, prefix in DEFAULT_WORKBOOKS:
                    conn.execute(
                        "INSERT OR IGNORE INTO workbooks(id, name, grade, curriculum_file, prefix_tag, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (wb_id, name, grade, cur_file, prefix, now),
                    )

    @staticmethod
    def _ensure_columns(conn: sqlite3.Connection) -> None:
        migrations = [
            ("submissions", "review_plan_json", "TEXT"),
            ("classes", "feedback_revision", "INTEGER NOT NULL DEFAULT 1"),
            ("teachers", "enabled", "INTEGER NOT NULL DEFAULT 1"),
            ("device_tokens", "allowed_class_ids_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("device_tokens", "unlabeled_class_id", "TEXT"),
            ("capture_events", "device_token_hash", "TEXT"),
            ("capture_events", "manual_class_id", "TEXT"),
            ("capture_events", "manual_pages_json", "TEXT"),
            ("source_batches", "workbook_id", "TEXT"),
            ("device_tokens", "last_seen_at", "TEXT"),
            ("device_tokens", "upload_count", "INTEGER NOT NULL DEFAULT 0"),
        ]
        for table, col, ddl in migrations:
            existing = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
            if col not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")

    @staticmethod
    def _ensure_feedback_triggers(conn: sqlite3.Connection) -> None:
        # Bump in the same transaction, including repeat edits, deletions and class transfers.
        for table in ("students", "capture_events", "capture_pages", "submissions", "field_overrides"):
            for op, refs in (("INSERT", ["NEW"]), ("DELETE", ["OLD"]), ("UPDATE", ["OLD", "NEW"])):
                class_ids = ", ".join(f"{ref}.class_id" for ref in refs)
                if table == "field_overrides":
                    ids = ", ".join(f"{ref}.submission_id" for ref in refs)
                    class_ids = f"SELECT class_id FROM submissions WHERE id IN ({ids})"
                conn.execute(
                    f"CREATE TRIGGER IF NOT EXISTS feedback_{table}_{op} AFTER {op} ON {table} "
                    f"BEGIN UPDATE classes SET feedback_revision = feedback_revision + 1 "
                    f"WHERE id IN ({class_ids}); END"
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
        now = beijing_now_iso()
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
        if not row or not int(row["enabled"]) or not verify_password(password, row["password_hash"]):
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
                (token, teacher_id, beijing_now_iso()),
            )
        return token

    def get_teacher_by_session(self, token: str | None) -> dict[str, Any] | None:
        if not token:
            return None
        with self._conn() as conn:
            row = conn.execute(
                "SELECT t.id, t.username, t.display_name, t.is_admin, t.enabled "
                "FROM sessions s JOIN teachers t ON s.teacher_id = t.id WHERE s.token = ?",
                (token,),
            ).fetchone()
        if not row or not int(row["enabled"]):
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
                (class_id, teacher_id, name, workbook_id, beijing_now_iso()),
            )
        return {"id": class_id, "teacher_id": teacher_id, "name": name, "workbook_id": workbook_id}

    def add_student(self, *, student_id: str, class_id: str, seat_no: str, name: str) -> None:
        norm_seat = _normalize_seat_no(seat_no)
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO students(id, class_id, seat_no, name, active) VALUES (?, ?, ?, ?, 1)",
                (student_id, class_id, norm_seat, name.strip()),
            )

    def list_classes_for_teacher(self, teacher_id: str) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, name, workbook_id, created_at FROM classes WHERE teacher_id = ? ORDER BY name",
                (teacher_id,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["created_at"] = _bj_ts(d.get("created_at"))
            out.append(d)
        return out

    def update_class(
        self,
        class_id: str,
        *,
        actor_teacher_id: str,
        is_admin: bool,
        name: str | None = None,
        owner_teacher_id: str | None = None,
    ) -> dict[str, Any]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT id, teacher_id, name, workbook_id FROM classes WHERE id = ?",
                (class_id,),
            ).fetchone()
            if not row or (not is_admin and row["teacher_id"] != actor_teacher_id):
                raise KeyError(class_id)
            new_name = name.strip() if name is not None else str(row["name"])
            if not new_name:
                raise ValueError("班级名称不能为空")
            new_owner = (
                owner_teacher_id.strip()
                if (is_admin and owner_teacher_id and owner_teacher_id.strip())
                else str(row["teacher_id"])
            )
            dup = conn.execute(
                "SELECT id FROM classes WHERE teacher_id = ? AND name = ? AND id != ?",
                (new_owner, new_name, class_id),
            ).fetchone()
            if dup:
                raise ValueError(f"目标教师名下已存在同名班级「{new_name}」")
            conn.execute(
                "UPDATE classes SET name = ?, teacher_id = ? WHERE id = ?",
                (new_name, new_owner, class_id),
            )
            if new_owner != str(row["teacher_id"]):
                conn.execute("UPDATE submissions SET teacher_id = ? WHERE class_id = ?", (new_owner, class_id))
                conn.execute("UPDATE capture_pages SET teacher_id = ? WHERE class_id = ?", (new_owner, class_id))
        return {"id": class_id, "teacher_id": new_owner, "name": new_name, "workbook_id": row["workbook_id"]}

    def list_all_classes(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, teacher_id, name, workbook_id, created_at FROM classes ORDER BY name"
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["created_at"] = _bj_ts(d.get("created_at"))
            out.append(d)
        return out

    def delete_class(self, class_id: str, *, teacher_id: str, is_admin: bool = False) -> bool:
        """Delete a class (and its roster/device bindings via cascade; preserves historical submissions)."""
        with self._conn() as conn:
            if is_admin:
                cur = conn.execute("DELETE FROM classes WHERE id = ?", (class_id,))
            else:
                cur = conn.execute(
                    "DELETE FROM classes WHERE id = ? AND teacher_id = ?",
                    (class_id, teacher_id),
                )
            return cur.rowcount == 1

    def issue_device_token(
        self,
        *,
        device_id: str,
        teacher_id: str,
        class_id: str,
        raw_token: str | None = None,
        allowed_class_ids: list[str] | None = None,
        unlabeled_class_id: str | None = None,
    ) -> str:
        token = raw_token or secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        allowed = list(dict.fromkeys([class_id, *(allowed_class_ids or [])]))
        if unlabeled_class_id is not None and unlabeled_class_id not in allowed:
            raise ValueError("只写学号的默认班须在设备授权范围内")
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO device_tokens(token_hash, device_id, teacher_id, class_id, "
                "allowed_class_ids_json, unlabeled_class_id, revoked, created_at) VALUES (?, ?, ?, ?, ?, ?, 0, ?)",
                (token_hash, device_id, teacher_id, class_id, json.dumps(allowed), unlabeled_class_id, beijing_now_iso()),
            )
        return token

    def verify_device_token(self, raw_token: str | None) -> dict[str, Any] | None:
        if not raw_token:
            return None
        token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
        now = beijing_now_iso()
        with self._conn() as conn:
            row = conn.execute(
                "SELECT device_id, teacher_id, class_id, allowed_class_ids_json "
                "FROM device_tokens WHERE token_hash = ? AND revoked = 0",
                (token_hash,),
            ).fetchone()
            if not row:
                return None
            conn.execute(
                "UPDATE device_tokens SET last_seen_at = ? WHERE token_hash = ?",
                (now, token_hash),
            )
        try:
            allowed = json.loads(row["allowed_class_ids_json"] or "[]")
        except Exception:
            allowed = []
        if row["class_id"] not in allowed:
            allowed = [row["class_id"], *allowed]
        return {
            "token_hash": token_hash,
            "device_id": row["device_id"],
            "teacher_id": row["teacher_id"],
            "class_id": row["class_id"],
            "allowed_class_ids": allowed,
        }

    def get_class_roster(self, class_id: str) -> dict[str, Any]:
        with self._conn() as conn:
            cls = conn.execute("SELECT id, name, workbook_id FROM classes WHERE id = ?", (class_id,)).fetchone()
            if not cls:
                raise KeyError(class_id)
            students = conn.execute(
                "SELECT id, seat_no, name FROM students WHERE class_id = ? AND active = 1 ORDER BY seat_no, id",
                (class_id,),
            ).fetchall()
            approved_rows = conn.execute(
                "SELECT page FROM answer_keys WHERE workbook_id = ? AND status = 'teacher_approved' ORDER BY page ASC",
                (cls["workbook_id"],),
            ).fetchall()
        student_list = [{"id": s["id"], "number": s["seat_no"], "name": s["name"]} for s in students]
        approved_pages = [int(r["page"]) for r in approved_rows]
        roster_sha = hashlib.sha256(
            json.dumps(student_list, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return {
            "id": cls["id"],
            "name": cls["name"],
            "workbook_id": cls["workbook_id"],
            "roster_sha256": roster_sha,
            "students": student_list,
            "approved_pages": approved_pages,
        }

    # --- Answer Keys ---
    def save_answer_key(
        self,
        ak: dict[str, Any],
        *,
        approved_by: str | None = None,
    ) -> dict[str, Any]:
        now = beijing_now_iso()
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
        if not row:
            return None
        return decode_answer_key(row["data_json"])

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
        out = []
        for r in rows:
            d = dict(r)
            d["approved_at"] = _bj_ts(d.get("approved_at"))
            d["updated_at"] = _bj_ts(d.get("updated_at"))
            out.append(d)
        return out

    def delete_answer_key(self, workbook_id: str, page: int) -> bool:
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM answer_keys WHERE workbook_id = ? AND page = ?",
                (workbook_id, int(page)),
            )
            return cur.rowcount == 1

    def reassign_answer_key(
        self,
        *,
        old_workbook_id: str,
        page: int,
        target_workbook_id: str,
        target_page: int | None = None,
    ) -> dict[str, Any]:
        """Move an answer key page to another workbook (or UNASSIGNED_WORKBOOK_ID) without losing its content."""
        new_wb = target_workbook_id.strip() or UNASSIGNED_WORKBOOK_ID
        new_pg = int(target_page) if target_page is not None else int(page)
        if new_wb == old_workbook_id and new_pg == int(page):
            ak = self.get_answer_key(old_workbook_id, page)
            if not ak:
                raise KeyError((old_workbook_id, page))
            return ak

        now = beijing_now_iso()
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM answer_keys WHERE workbook_id = ? AND page = ?",
                (old_workbook_id, int(page)),
            ).fetchone()
            if not row:
                raise KeyError((old_workbook_id, page))
            conflict = conn.execute(
                "SELECT 1 FROM answer_keys WHERE workbook_id = ? AND page = ?",
                (new_wb, new_pg),
            ).fetchone()
            if conflict:
                raise ValueError(f"目标作业本（{new_wb}）已存在第 {new_pg} 页，请先处理冲突页")

            ak = json.loads(row["data_json"])
            ak["workbook_id"] = new_wb
            ak["page"] = new_pg
            conn.execute(
                "UPDATE answer_keys SET workbook_id = ?, page = ?, data_json = ?, updated_at = ? "
                "WHERE workbook_id = ? AND page = ?",
                (new_wb, new_pg, json.dumps(ak, ensure_ascii=False), now, old_workbook_id, int(page)),
            )
            # Keep existing submissions & capture_pages linked to the reassigned answer key
            sub_rows = conn.execute(
                "SELECT id, run_json FROM submissions WHERE workbook_id = ? AND page = ?",
                (old_workbook_id, int(page)),
            ).fetchall()
            for sr in sub_rows:
                try:
                    rj = json.loads(sr["run_json"])
                    rj["workbook_id"] = new_wb
                    rj["page"] = new_pg
                    new_rj = json.dumps(rj, ensure_ascii=False)
                except Exception:
                    new_rj = sr["run_json"]
                conn.execute(
                    "UPDATE submissions SET workbook_id = ?, page = ?, run_json = ? WHERE id = ?",
                    (new_wb, new_pg, new_rj, sr["id"]),
                )
            conn.execute(
                "UPDATE capture_pages SET workbook_id = ?, page = ? WHERE workbook_id = ? AND page = ?",
                (new_wb, new_pg, old_workbook_id, int(page)),
            )
        return ak

    # --- Photos & Capture Events (idempotent) ---
    def store_photo_bytes(self, raw: bytes) -> tuple[str, Path]:
        sha = sha256_bytes(raw)
        path = self.data_dir / "photos" / f"{sha}.jpg"
        if not path.is_file():
            partial = path.with_suffix(f".{secrets.token_hex(12)}.tmp")
            try:
                partial.write_bytes(raw)
                partial.replace(path)
            finally:
                partial.unlink(missing_ok=True)
        return sha, path

    def photo_path(self, sha: str) -> Path:
        return self.data_dir / "photos" / f"{sha}.jpg"

    def delete_capture_page(self, page_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM capture_pages WHERE id = ?", (page_id,))
            return cur.rowcount > 0

    def delete_photo_if_unreferenced(self, sha: str) -> bool:
        """Delete a stored photo file only when no active DB record still references it."""
        sha = (sha or "").strip()
        if not sha:
            return False
        with self._conn() as conn:
            if conn.execute(
                "SELECT 1 FROM capture_pages WHERE photo_sha256 = ? LIMIT 1", (sha,)
            ).fetchone():
                return False
            if conn.execute(
                "SELECT 1 FROM submissions WHERE photo_sha256 = ? LIMIT 1", (sha,)
            ).fetchone():
                return False
            if conn.execute(
                "SELECT 1 FROM capture_events WHERE status != 'skipped_blank' AND original_sha256 = ? LIMIT 1",
                (sha,),
            ).fetchone():
                return False
            for r in conn.execute("SELECT data_json FROM answer_keys").fetchall():
                try:
                    if json.loads(r["data_json"] or "{}").get("blank_photo_sha256") == sha:
                        return False
                except Exception:
                    pass
            for r in conn.execute("SELECT page_shas_json FROM source_spreads").fetchall():
                try:
                    if sha in json.loads(r["page_shas_json"] or "[]"):
                        return False
                except Exception:
                    pass
        path = self.photo_path(sha)
        if path.is_file():
            path.unlink(missing_ok=True)
            if re.fullmatch(r"[0-9a-f]{64}", sha):
                derived = self.data_dir / "highlights" / "jpeg" / sha
                for crop in derived.glob("*.jpg"):
                    crop.unlink(missing_ok=True)
            return True
        return False

    def purge_skipped_blank_pages(self) -> dict[str, int]:
        """Remove all legacy skipped_blank capture_pages rows and their unreferenced photo files."""
        with self._conn() as conn:
            page_rows = conn.execute(
                "SELECT id, photo_sha256 FROM capture_pages WHERE status = 'skipped_blank'"
            ).fetchall()
            event_rows = conn.execute(
                "SELECT original_sha256 FROM capture_events WHERE status = 'skipped_blank'"
            ).fetchall()
            cur = conn.execute("DELETE FROM capture_pages WHERE status = 'skipped_blank'")
            deleted_pages = int(cur.rowcount)
        cand_shas = {
            str(r["photo_sha256"]) for r in page_rows if r["photo_sha256"]
        } | {
            str(r["original_sha256"]) for r in event_rows if r["original_sha256"]
        }
        deleted_photos = 0
        for sha in cand_shas:
            if self.delete_photo_if_unreferenced(sha):
                deleted_photos += 1
        return {"deleted_pages": deleted_pages, "deleted_photos": deleted_photos}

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
        device_token_hash: str | None = None,
        manual_class_id: str | None = None,
        manual_pages: list[int] | None = None,
    ) -> dict[str, Any]:
        orig_sha = sha256_bytes(original_bytes)
        page_shas = [sha256_bytes(b) for b in page_bytes_list]
        norm_pages = sorted({int(p) for p in manual_pages}) if manual_pages else None
        manual_pages_json = json.dumps(norm_pages) if norm_pages else None
        now = beijing_now_iso()
        captured_at_bj = to_beijing_iso(captured_at)
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT * FROM capture_events WHERE event_id = ?", (event_id,)
            ).fetchone()
            if existing and (
                existing["device_id"] != device_id or existing["class_id"] != class_id
                or existing["manual_class_id"] != manual_class_id
                or existing["manual_pages_json"] != manual_pages_json
                or existing["original_sha256"] != orig_sha or json.loads(existing["page_shas_json"]) != page_shas
                or _bj_ts(existing["captured_at"]) != captured_at_bj or existing["roster_sha256"] != roster_sha256
            ):
                raise ValueError("该事件编号已用于其他采集记录")
            for raw in [original_bytes, *page_bytes_list]:
                self.store_photo_bytes(raw)
            if existing:
                return {
                    "accepted": True,
                    "id": event_id,
                    "event_id": existing["event_id"],
                    "seq": existing["seq"],
                    "status": existing["status"],
                    "duplicate": True,
                    "original_sha256": existing["original_sha256"],
                    "page_shas": json.loads(existing["page_shas_json"]),
                }
            cur = conn.execute(
                "INSERT INTO capture_events(event_id, teacher_id, class_id, device_id, captured_at, "
                "roster_sha256, original_sha256, page_shas_json, status, created_at, device_token_hash, "
                "manual_class_id, manual_pages_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'received', ?, ?, ?, ?)",
                (
                    event_id,
                    teacher_id,
                    class_id,
                    device_id,
                    captured_at_bj,
                    roster_sha256,
                    orig_sha,
                    json.dumps(page_shas),
                    now,
                    device_token_hash,
                    manual_class_id,
                    manual_pages_json,
                ),
            )
            seq = cur.lastrowid
        return {
            "accepted": True,
            "id": event_id,
            "event_id": event_id,
            "seq": seq,
            "status": "received",
            "duplicate": False,
            "original_sha256": orig_sha,
            "page_shas": page_shas,
        }

    def get_capture_event(
        self, event_id: str, *, class_id: str, device_id: str | None = None,
        allowed_class_ids: set[str] | None = None,
    ) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM capture_events WHERE event_id = ? AND class_id = ?",
                (event_id, class_id),
            ).fetchone()
            if not row or (device_id is not None and row["device_id"] != device_id):
                return None
            # A manual assignment or correction does not rewrite the scanner's
            # original detection. Report the actual graded seat to the device.
            pages = conn.execute(
                "SELECT p.position, p.page, p.class_id, p.status, p.submission_id, "
                "p.student_id, p.detected_student_no, s.seat_no "
                "FROM capture_pages p LEFT JOIN students s ON s.id=p.student_id AND s.class_id=p.class_id "
                "WHERE p.event_id = ? ORDER BY p.position", (event_id,),
            ).fetchall()

        statuses = {p["status"] for p in pages}
        if row["status"] == "received":
            state = "queued"
        elif row["status"] == "grading" or statuses & {"requeued", "processing"}:
            state = "processing"
        elif "failed" in statuses or (row["status"] == "failed" and not pages):
            state = "failed"
        elif statuses & {"unknown_student", "unknown_class"}:
            state = "identity_review"
        elif statuses & {"unknown_page", "unknown_workbook", "awaiting_answer_key"}:
            state = "page_review"
        elif row["status"] == "failed" and len(pages) < max(1, len(json.loads(row["page_shas_json"]))):
            state = "failed"
        else:
            state = "complete"

        page_shas = json.loads(row["page_shas_json"])
        assets = []
        for i, sha in enumerate([row["original_sha256"], *page_shas]):
            # The N150 can expire its local copy after this receipt. Attest only intact files.
            try:
                with self.photo_path(sha).open("rb") as photo:
                    if hashlib.file_digest(photo, "sha256").hexdigest() == sha:
                        assets.append({"position": i, "sha256": sha, "bytes": photo.seek(0, 2)})
            except FileNotFoundError:
                continue
        visible = [p for p in pages if allowed_class_ids is None or p["class_id"] in allowed_class_ids]
        # An archived sibling can retain the old number. Never report it over
        # an assignment, or pick a single student when a spread has two.
        graded = {(p["class_id"], p["student_id"]): p["seat_no"] for p in visible if p["status"] == "graded"}
        if graded:
            number = next(iter(graded.values())) if len(graded) == 1 else None
        else:
            number = next((p["detected_student_no"] for p in visible if p["detected_student_no"]), None)
        return {
            "id": event_id, "event_id": event_id, "seq": row["seq"],
            "status": _resolved_receipt(row, pages), "state": state,
            "number": number,
            "pages": [
                {"position": max(0, p["position"] - 1), "page": p["page"], "state": p["status"],
                 "submission_id": p["submission_id"]}
                for p in visible
            ],
            "assets": assets,
            "captured_at": _bj_ts(row["captured_at"]),
            "original_sha256": row["original_sha256"], "page_shas": page_shas,
        }

    # --- Collector Blank Source Batches (source_entry compatibility) ---
    def open_source_batch(
        self,
        *,
        batch_id: str,
        device_id: str,
        teacher_id: str,
        class_id: str,
        workbook_id: str | None,
    ) -> dict[str, Any]:
        now = beijing_now_iso()
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT device_id, teacher_id, workbook_id FROM source_batches WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
            if row:
                if row["device_id"] != device_id or row["teacher_id"] != teacher_id:
                    raise ValueError("原稿批次属于其他采集设备")
                if row["workbook_id"] != workbook_id:
                    raise ValueError("原稿批次不能换册，请结束本批后重新选册")
                return {"accepted": True, "id": batch_id, "workbook_id": workbook_id}
            if not workbook_id:
                raise ValueError("采集底页前请先选择作业本")
            conn.execute(
                "INSERT INTO source_batches(batch_id, device_id, teacher_id, class_id, workbook_id, state, created_at) "
                "VALUES (?, ?, ?, ?, ?, 'open', ?)",
                (batch_id, device_id, teacher_id, class_id, workbook_id, now),
            )
        return {"accepted": True, "id": batch_id, "workbook_id": workbook_id}

    def record_source_spread(
        self,
        *,
        batch_id: str,
        position: int,
        captured_at: str,
        device_id: str,
        teacher_id: str,
        allowed_workbook_ids: set[str],
        original_bytes: bytes,
        page_bytes_list: list[bytes],
    ) -> dict[str, Any]:
        now = beijing_now_iso()
        captured_at_bj = to_beijing_iso(captured_at)
        page_shas = [sha256_bytes(b) for b in page_bytes_list]
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            batch = conn.execute(
                "SELECT device_id, teacher_id, workbook_id, state FROM source_batches WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
            if not batch or batch["device_id"] != device_id or batch["teacher_id"] != teacher_id:
                raise KeyError(batch_id)
            workbook_id = batch["workbook_id"]
            if workbook_id and workbook_id not in allowed_workbook_ids:
                raise PermissionError("所选作业本已不在设备授权范围内")
            existing = conn.execute(
                "SELECT page_shas_json FROM source_spreads WHERE batch_id = ? AND position = ?",
                (batch_id, int(position)),
            ).fetchone()
            if existing:
                old_shas = json.loads(existing["page_shas_json"] or "[]")
                if old_shas != page_shas:
                    raise ValueError("同一开页位置对应不同照片，不能覆盖")
                return {
                    "accepted": True,
                    "id": batch_id,
                    "position": int(position),
                    "duplicate": True,
                    "pages": [],
                }
            # Only acknowledge already saved spreads of pre-selection batches.
            if not workbook_id:
                raise ValueError("旧原稿批次未选册，请结束本批后重新选册")
            if batch["state"] != "open":
                raise ValueError("原稿批次已结束")
            if original_bytes:
                self.store_photo_bytes(original_bytes)
            stored_pages = [self.store_photo_bytes(b) for b in page_bytes_list]
            conn.execute(
                "INSERT INTO source_spreads(batch_id, position, captured_at, page_shas_json, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (batch_id, int(position), captured_at_bj, json.dumps(page_shas), now),
            )
        return {
            "accepted": True,
            "id": batch_id,
            "position": int(position),
            "duplicate": False,
            "workbook_id": workbook_id,
            "pages": [(sha, str(path)) for sha, path in stored_pages],
        }

    def finish_source_batch(self, *, batch_id: str, device_id: str, teacher_id: str) -> dict[str, Any]:
        now = beijing_now_iso()
        with self._conn() as conn:
            batch = conn.execute(
                "SELECT device_id, teacher_id, state FROM source_batches WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
            if not batch or batch["device_id"] != device_id or batch["teacher_id"] != teacher_id:
                raise KeyError(batch_id)
            if batch["state"] != "closed":
                conn.execute(
                    "UPDATE source_batches SET state = 'closed', closed_at = ? WHERE batch_id = ?",
                    (now, batch_id),
                )
        return {"closed": True, "id": batch_id}

    def allocate_unassigned_page(self, preferred_page: int | None = None) -> int:
        base = int(preferred_page) if (preferred_page and preferred_page > 0) else 1
        with self._conn() as conn:
            candidate = base
            while conn.execute(
                "SELECT 1 FROM answer_keys WHERE workbook_id = ? AND page = ?",
                (UNASSIGNED_WORKBOOK_ID, candidate),
            ).fetchone():
                candidate = candidate + 1000 if preferred_page else candidate + 1
        return candidate

    def get_feedback_revision(self, class_id: str) -> int:
        with self._conn() as conn:
            row = conn.execute("SELECT feedback_revision FROM classes WHERE id = ?", (class_id,)).fetchone()
        return row[0] if row else 0

    def list_capture_updates(self, *, class_id: str, after: int = 0) -> dict[str, Any]:
        with self._conn() as conn:
            conn.execute("BEGIN")
            revision = conn.execute("SELECT feedback_revision FROM classes WHERE id = ?", (class_id,)).fetchone()
            rows = conn.execute(
                "SELECT seq, event_id, status, captured_at FROM capture_events "
                "WHERE class_id = ? AND seq > ? ORDER BY seq LIMIT 100", (class_id, after),
            ).fetchall()
        events = [{**dict(r), "captured_at": _bj_ts(r["captured_at"])} for r in rows]
        # V3 reads event pagination via cursor. The N150 uses revision for all board changes.
        return {"cursor": events[-1]["seq"] if events else after, "revision": revision[0] if revision else 0,
                "events": events, "source_entry": None}

    def build_device_feedback(self, class_id: str) -> dict[str, Any]:
        """Project the first unmarked scan and latest teacher-marked archive per student/page."""
        with self._conn() as conn:
            conn.execute("BEGIN")
            names = dict(conn.execute("SELECT id, name FROM workbooks"))
            # Rank by capture time, including late uploads, before loading large run documents.
            first_scans = conn.execute(f"""
                WITH history AS ({GRADED_SCAN_HISTORY}), ranked AS (
                    SELECT *, ROW_NUMBER() OVER (PARTITION BY workbook_id, page, student_id
                                  ORDER BY julianday(captured_at), id) AS scan_number,
                           FIRST_VALUE(captured_at) OVER (PARTITION BY workbook_id, page, student_id
                                  ORDER BY julianday(captured_at) DESC, id DESC) AS last_capture
                    FROM history
                )
                SELECT r.*, sub.created_at, sub.run_json, sub.review_plan_json FROM ranked r
                JOIN submissions sub ON sub.id=r.id WHERE scan_number=1
            """, (class_id,)).fetchall()
            overrides: dict[str, dict[str, str]] = {}
            last_review: dict[str, float] = {}
            for row in conn.execute("""
                SELECT o.* FROM field_overrides o JOIN submissions s ON s.id=o.submission_id
                WHERE s.class_id=?
            """, (class_id,)):
                sid = row["submission_id"]
                overrides.setdefault(sid, {})[row["field_id"]] = row["teacher_verdict"]
                last_review[sid] = max(last_review.get(sid, 0.0), iso_to_epoch_seconds(row["reviewed_at"]))

            pages = conn.execute(UNSCORED_SCAN_HISTORY, (class_id,)).fetchall()

            results = {}
            legacy_plans = {}
            for row in first_scans:
                wb, page, student, sid = row["workbook_id"], row["page"], row["student_id"], row["id"]
                run = decode_submission(row["run_json"], row["review_plan_json"])
                key = (wb, page)
                if ("answer_units" not in run or "display_questions" not in run) and key not in legacy_plans:
                    legacy_plans[key] = legacy_unit_plan(conn, wb, page)
                plan = legacy_plans.get(key)
                run, decisions = project_units(run, overrides.get(sid, {}), plan)
                frozen = run.get("frozen_inputs", {}).get("answer_key_sha256")
                matching = plan and (not frozen or frozen == plan.digest)
                questions = run.get("display_questions", plan.questions if matching else [])
                verdicts = student_verdicts(run, decisions)
                summary = device_summary(run, questions, verdicts)
                omission = summary.pop("omission", None)
                captured = iso_to_epoch_seconds(row["captured_at"])
                latest = iso_to_epoch_seconds(row["last_capture"])
                results[wb, page, student] = {
                    "student_id": student, "submission_id": sid,
                    "first_scan": {"submission_id": sid, "page": page, "grade": summary.pop("grade"),
                                   "candidate": False, **({"omission": omission} if omission else {})},
                    "archive_scan": None, "created": captured, "captured_at": latest,
                    "updated_at": max(latest, iso_to_epoch_seconds(row["created_at"]), last_review.get(sid, 0.0)), **summary,
                }

        page_states = {
            "archived_marked": ("archived", "教师已批，照片已存档", None),
            "failed": ("error", "本页处理失败，照片已保留", "待处理"),
            "awaiting_answer_key": ("ungraded", "等待教师发布答案表", "待定"),
            "processing": ("grading", "本页批改中", "批改中"),
            "requeued": ("grading", "本页批改中", "批改中"),
        }
        for row in pages:
            key = (row["workbook_id"], row["page"], row["student_id"])
            captured = iso_to_epoch_seconds(row["captured_at"])
            result = results.setdefault(key, {
                "student_id": row["student_id"], "submission_id": None, "first_scan": None, "archive_scan": None,
                "incorrect_questions": [], "review_questions": [], "created": captured, "captured_at": captured,
                "updated_at": 0.0,
            })
            archive = row["status"] == "archived_marked"
            if archive:
                result["archive_scan"] = {"submission_id": f"cp_{row['id']}", "archived": True, "page": row["page"]}
            if not (result["first_scan"] or {}).get("submission_id") and (not archive or not result["first_scan"]):
                state, summary, grade = page_states[row["status"]]
                result.update(state=state, summary=summary)
                if grade:
                    result["first_scan"] = {"submission_id": None, "grade": grade, "candidate": False}
                    result["submission_id"] = None
                elif archive:
                    result["submission_id"] = result["archive_scan"]["submission_id"]
            result["captured_at"] = max(result["captured_at"], captured)
            result["updated_at"] = max(result["updated_at"], captured, iso_to_epoch_seconds(row["updated_at"]))

        groups = {}
        for (wb, page, _student), result in sorted(results.items()):
            assignment = groups.setdefault((wb, page), {
                "id": f"{wb}:P{page}", "title": f"{names.get(wb, wb)} · 第 {page} 页",
                "page": page, "updated_at": 0.0, "results": [],
            })
            assignment["results"].append(result)
            assignment["updated_at"] = max(assignment["updated_at"], result["updated_at"])
        return {"class_id": class_id, "assignments": sorted(groups.values(), key=lambda a: -a["updated_at"])}

    def get_device_scan_record(
        self,
        identifier: str,
        *,
        allowed_class_ids: set[str],
    ) -> dict[str, Any] | None:
        """Resolve either a graded submission or an archived capture page ('cp_<id>') for collector scan viewer."""
        if not allowed_class_ids:
            return None
        placeholders = ",".join("?" for _ in allowed_class_ids)
        if identifier.startswith("cp_"):
            cp_id = identifier[3:]
            with self._conn() as conn:
                row = conn.execute(
                    f"SELECT p.* FROM capture_pages p "
                    f"JOIN students s ON p.student_id = s.id AND p.class_id = s.class_id "
                    f"WHERE p.id = ? AND p.status = 'archived_marked' AND p.class_id IN ({placeholders}) AND s.active = 1",
                    [cp_id, *allowed_class_ids],
                ).fetchone()
            if row:
                return {
                    "kind": "archive", "id": identifier, "class_id": row["class_id"],
                    "workbook_id": row["workbook_id"], "page": row["page"], "photo_sha256": row["photo_sha256"],
                }

        with self._conn() as conn:
            row = conn.execute(
                f"SELECT sub.* FROM submissions sub "
                f"JOIN students s ON sub.student_id = s.id AND sub.class_id = s.class_id "
                f"LEFT JOIN capture_pages p ON p.id = sub.id OR p.submission_id = sub.id "
                f"WHERE sub.id = ? AND sub.status='graded' AND sub.class_id IN ({placeholders}) AND s.active = 1 "
                f"AND (p.id IS NULL OR (p.status = 'graded' AND p.class_id = s.class_id AND p.student_id = s.id))",
                [identifier, *allowed_class_ids],
            ).fetchone()
            if not row:
                return None
            ov_rows = conn.execute(
                "SELECT field_id, teacher_verdict FROM field_overrides WHERE submission_id = ?",
                (identifier,),
            ).fetchall()
        return {
            "kind": "submission",
            "id": str(row["id"]),
            "class_id": str(row["class_id"]),
            "student_id": str(row["student_id"]),
            "workbook_id": str(row["workbook_id"]),
            "page": int(row["page"]),
            "photo_sha256": str(row["photo_sha256"]),
            "run": decode_submission(row["run_json"], row["review_plan_json"]),
            "overrides": {str(r["field_id"]): str(r["teacher_verdict"]) for r in ov_rows},
        }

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
            "captured_at": _bj_ts(row["captured_at"]),
            "device_token_hash": row["device_token_hash"],
            "manual_class_id": row["manual_class_id"],
            "manual_pages": json.loads(row["manual_pages_json"]) if row["manual_pages_json"] else None,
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
        matches = [str(r["id"]) for r in rows if (str(r["seat_no"]).strip().lstrip("0") or "0") == norm]
        return matches[0] if len(matches) == 1 else None

    def get_students_map(self, teacher_id: str, *, is_admin: bool = False) -> dict[str, dict[str, str]]:
        """Map student_id -> {number, name, label} for classes owned by teacher (or all classes for admin)."""
        with self._conn() as conn:
            if is_admin:
                rows = conn.execute("SELECT s.id, s.seat_no, s.name FROM students s").fetchall()
            else:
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
        created_at = to_beijing_iso(run["created_at"]) if run.get("created_at") else beijing_now_iso()
        run_to_save = dict(run)
        if run_to_save.get("created_at"):
            run_to_save["created_at"] = created_at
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
                    json.dumps(run_to_save, ensure_ascii=False),
                    created_at,
                ),
            )

    def get_submission(
        self,
        submission_id: str,
        *,
        teacher_id: str,
        is_admin: bool = False,
    ) -> dict[str, Any] | None:
        with self._conn() as conn:
            if is_admin:
                row = conn.execute(
                    "SELECT * FROM submissions WHERE id = ? AND status='graded'",
                    (submission_id,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM submissions WHERE id = ? AND teacher_id = ? AND status='graded'",
                    (submission_id, teacher_id),
                ).fetchone()
            if not row:
                return None
            ov_rows = conn.execute(
                "SELECT field_id, teacher_verdict, teacher_note, reviewed_by, reviewed_at "
                "FROM field_overrides WHERE submission_id = ?",
                (submission_id,),
            ).fetchall()
        run = decode_submission(row["run_json"], row["review_plan_json"])
        if run.get("created_at"):
            run["created_at"] = _bj_ts(run.get("created_at"))
        overrides = {}
        for r in ov_rows:
            od = dict(r)
            od["reviewed_at"] = _bj_ts(od.get("reviewed_at"))
            overrides[r["field_id"]] = od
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
        workbook_id: str | None = None,
        page: int | None = None,
        is_admin: bool = False,
    ) -> list[dict[str, Any]]:
        if is_admin:
            query = "SELECT id FROM submissions WHERE status='graded'"
            params: list[Any] = []
        else:
            query = "SELECT id FROM submissions WHERE status='graded' AND teacher_id = ?"
            params = [teacher_id]
        if class_id:
            query += " AND class_id = ?"
            params.append(class_id)
        if workbook_id:
            query += " AND workbook_id = ?"
            params.append(workbook_id)
        if page is not None:
            query += " AND page = ?"
            params.append(page)
        query += " ORDER BY created_at DESC"
        with self._conn() as conn:
            ids = [r["id"] for r in conn.execute(query, params).fetchall()]
        out = []
        for sid in ids:
            sub = self.get_submission(sid, teacher_id=teacher_id, is_admin=is_admin)
            if sub:
                out.append(sub)
        return out

    def list_submission_workbooks_for_teacher(
        self,
        teacher_id: str,
        *,
        class_id: str | None = None,
        is_admin: bool = False,
    ) -> list[dict[str, Any]]:
        """Return distinct submission workbooks ordered by most recently submitted first."""
        if is_admin:
            query = (
                "SELECT s.workbook_id, COUNT(*) AS submission_count, MAX(s.created_at) AS latest_at, "
                "w.name AS workbook_name, w.prefix_tag AS prefix_tag "
                "FROM submissions s LEFT JOIN workbooks w ON w.id = s.workbook_id "
                "WHERE s.status='graded'"
            )
            params: list[Any] = []
        else:
            query = (
                "SELECT s.workbook_id, COUNT(*) AS submission_count, MAX(s.created_at) AS latest_at, "
                "w.name AS workbook_name, w.prefix_tag AS prefix_tag "
                "FROM submissions s LEFT JOIN workbooks w ON w.id = s.workbook_id "
                "WHERE s.status='graded' AND s.teacher_id = ?"
            )
            params = [teacher_id]
        if class_id:
            query += " AND s.class_id = ?"
            params.append(class_id)
        query += " GROUP BY s.workbook_id ORDER BY latest_at DESC, s.workbook_id ASC"
        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            wb_id = str(r["workbook_id"])
            wb_name = str(r["workbook_name"] or wb_id).strip() or wb_id
            prefix_tag = str(r["prefix_tag"] or "").strip()
            out.append(
                {
                    "id": wb_id,
                    "name": wb_name,
                    "prefix_tag": prefix_tag,
                    "submission_count": int(r["submission_count"]),
                    "latest_at": _bj_ts(r["latest_at"]),
                }
            )
        return out

    def list_submission_pages_for_teacher(
        self,
        teacher_id: str,
        *,
        class_id: str | None = None,
        workbook_id: str | None = None,
        is_admin: bool = False,
    ) -> list[int]:
        """Return distinct submission pages ordered by most recently submitted first."""
        if is_admin:
            query = "SELECT page, MAX(created_at) AS latest_at FROM submissions WHERE status='graded'"
            params: list[Any] = []
        else:
            query = "SELECT page, MAX(created_at) AS latest_at FROM submissions WHERE status='graded' AND teacher_id = ?"
            params = [teacher_id]
        if class_id:
            query += " AND class_id = ?"
            params.append(class_id)
        if workbook_id:
            query += " AND workbook_id = ?"
            params.append(workbook_id)
        query += " GROUP BY page ORDER BY latest_at DESC, page DESC"
        with self._conn() as conn:
            return [int(r["page"]) for r in conn.execute(query, params).fetchall()]

    def save_field_override(
        self,
        *,
        submission_id: str,
        field_id: str,
        teacher_verdict: str,
        teacher_note: str,
        reviewed_by: str,
        unit_review: tuple[str, str, list[str]] | None = None,
    ) -> dict[str, Any]:
        if teacher_verdict not in ("correct", "incorrect", "uncertain"):
            raise ValueError("invalid review verdict")
        now = beijing_now_iso()
        with self._conn() as conn:
            if unit_review:
                # Freeze a legacy review's boundaries alongside the decision, never in run_json.
                expected_key, expected_photo, members = unit_review
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT * FROM submissions WHERE id=? AND status='graded' AND photo_sha256=?",
                    (submission_id, expected_photo),
                ).fetchone()
                if not row:
                    raise ReviewConflict
                run = decode_submission(row["run_json"], row["review_plan_json"])
                if run.get("frozen_inputs", {}).get("answer_key_sha256") != expected_key:
                    raise ReviewConflict
                groups = run.get("answer_units")
                if groups is None:
                    plan = legacy_unit_plan(conn, row["workbook_id"], row["page"])
                    if not plan.digest or plan.digest != expected_key:
                        raise ReviewConflict
                    groups = plan.groups
                    snapshot = {"digest": plan.digest, "groups": groups}
                    if "display_questions" not in run:
                        snapshot["questions"] = display_questions({"questions": plan.questions})
                    conn.execute("UPDATE submissions SET review_plan_json=? WHERE id=?",
                                 (json.dumps(snapshot, ensure_ascii=False), submission_id))
                if not any(g["field_ids"] == members for g in groups):
                    raise ReviewConflict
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

    # --- Workbooks & Class Bindings ---
    def list_workbooks(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, name, grade, curriculum_file, prefix_tag, created_at "
                "FROM workbooks ORDER BY grade, created_at"
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["created_at"] = _bj_ts(d.get("created_at"))
            out.append(d)
        return out

    def upsert_workbook(
        self,
        *,
        workbook_id: str,
        name: str,
        grade: int = 2,
        curriculum_file: str = "curriculum-g2a.json",
        prefix_tag: str = "",
    ) -> dict[str, Any]:
        now = beijing_now_iso()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO workbooks(id, name, grade, curriculum_file, prefix_tag, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET name=excluded.name, grade=excluded.grade, "
                "curriculum_file=excluded.curriculum_file, prefix_tag=excluded.prefix_tag",
                (workbook_id.strip(), name.strip(), int(grade), curriculum_file.strip(), prefix_tag.strip(), now),
            )
        return {
            "id": workbook_id.strip(),
            "name": name.strip(),
            "grade": int(grade),
            "curriculum_file": curriculum_file.strip(),
            "prefix_tag": prefix_tag.strip(),
        }

    def delete_workbook(self, workbook_id: str) -> dict[str, Any]:
        """Delete a workbook directory entry while preserving its answer-key pages as unassigned standalone pages."""
        with self._conn() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM workbooks").fetchone()[0])
            if total <= 1:
                raise ValueError("系统至少需要保留 1 册作业本")
            in_use = conn.execute(
                "SELECT 1 FROM classes WHERE workbook_id = ? LIMIT 1",
                (workbook_id,),
            ).fetchone()
            if in_use:
                raise ValueError("该作业本正被班级设为默认作业本，请先为班级切换其他默认作业本后再删除")

            # Detach pages into UNASSIGNED_WORKBOOK_ID instead of deleting or orphaning them
            rows = conn.execute(
                "SELECT page, data_json FROM answer_keys WHERE workbook_id = ? ORDER BY page",
                (workbook_id,),
            ).fetchall()
            detached = 0
            now = beijing_now_iso()
            for r in rows:
                pg = int(r["page"])
                target_pg = pg
                while conn.execute(
                    "SELECT 1 FROM answer_keys WHERE workbook_id = ? AND page = ?",
                    (UNASSIGNED_WORKBOOK_ID, target_pg),
                ).fetchone():
                    target_pg += 1000
                ak = json.loads(r["data_json"])
                ak["workbook_id"] = UNASSIGNED_WORKBOOK_ID
                ak["page"] = target_pg
                conn.execute(
                    "UPDATE answer_keys SET workbook_id = ?, page = ?, data_json = ?, updated_at = ? "
                    "WHERE workbook_id = ? AND page = ?",
                    (UNASSIGNED_WORKBOOK_ID, target_pg, json.dumps(ak, ensure_ascii=False), now, workbook_id, pg),
                )
                detached += 1

            cur = conn.execute("DELETE FROM workbooks WHERE id = ?", (workbook_id,))
            return {"deleted": cur.rowcount == 1, "detached_pages": detached}

    def get_class_workbooks(self, class_id: str) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT w.id, w.name, w.grade, w.curriculum_file, w.prefix_tag, cw.is_default "
                "FROM class_workbooks cw JOIN workbooks w ON cw.workbook_id = w.id "
                "WHERE cw.class_id = ? ORDER BY cw.is_default DESC, w.name",
                (class_id,),
            ).fetchall()
            if rows:
                return [dict(r) for r in rows]
            # Fallback to classes.workbook_id for existing classes created before class_workbooks
            cls = conn.execute("SELECT workbook_id FROM classes WHERE id = ?", (class_id,)).fetchone()
            wb_id = str(cls["workbook_id"]) if cls else "WB-G2A-2025"
            wb = conn.execute(
                "SELECT id, name, grade, curriculum_file, prefix_tag FROM workbooks WHERE id = ?",
                (wb_id,),
            ).fetchone()
            if wb:
                d = dict(wb)
                d["is_default"] = 1
                return [d]
        return []

    def set_class_workbooks(
        self,
        class_id: str,
        workbook_ids: list[str],
        *,
        default_workbook_id: str | None = None,
    ) -> list[dict[str, Any]]:
        clean_ids = list(dict.fromkeys([w.strip() for w in workbook_ids if w.strip()]))
        if not clean_ids:
            clean_ids = ["WB-G2A-2025"]
        default_id = default_workbook_id if default_workbook_id in clean_ids else clean_ids[0]
        with self._conn() as conn:
            conn.execute("DELETE FROM class_workbooks WHERE class_id = ?", (class_id,))
            for wid in clean_ids:
                conn.execute(
                    "INSERT INTO class_workbooks(class_id, workbook_id, is_default) VALUES (?, ?, ?)",
                    (class_id, wid, 1 if wid == default_id else 0),
                )
            conn.execute("UPDATE classes SET workbook_id = ? WHERE id = ?", (default_id, class_id))
        return self.get_class_workbooks(class_id)

    def resolve_workbook_for_class(self, class_id: str, detected_prefix: str | None) -> str | None:
        """Resolve workbook by handwritten prefix tag (e.g. '经典'), defaulting to class default workbook."""
        wbs = self.get_class_workbooks(class_id)
        if detected_prefix:
            return workbook_by_prefix(wbs, detected_prefix)
        if not wbs:
            return self.get_class_workbook_id(class_id)
        for wb in wbs:
            if wb.get("is_default"):
                return str(wb["id"])
        return str(wbs[0]["id"])

    # --- Admin: Teachers & Roster Management ---
    def list_teachers(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, username, display_name, is_admin, enabled, created_at FROM teachers ORDER BY created_at"
            ).fetchall()
        return [
            {
                "id": r["id"],
                "username": r["username"],
                "display_name": r["display_name"],
                "is_admin": bool(r["is_admin"]),
                "enabled": bool(r["enabled"]),
                "created_at": _bj_ts(r["created_at"]),
            }
            for r in rows
        ]

    def set_teacher_enabled(self, teacher_id: str, enabled: bool) -> bool:
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE teachers SET enabled = ? WHERE id = ?",
                (1 if enabled else 0, teacher_id),
            )
            if not enabled:
                conn.execute("DELETE FROM sessions WHERE teacher_id = ?", (teacher_id,))
            return cur.rowcount == 1

    def reset_teacher_password(self, teacher_id: str, new_password: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE teachers SET password_hash = ? WHERE id = ?",
                (hash_password(new_password), teacher_id),
            )
            conn.execute("DELETE FROM sessions WHERE teacher_id = ?", (teacher_id,))
            return cur.rowcount == 1

    def list_students_for_class(self, class_id: str, *, include_inactive: bool = True) -> list[dict[str, Any]]:
        q = "SELECT id, class_id, seat_no, name, active FROM students WHERE class_id = ?"
        if not include_inactive:
            q += " AND active = 1"
        q += " ORDER BY active DESC, seat_no, id"
        with self._conn() as conn:
            rows = conn.execute(q, (class_id,)).fetchall()
        return [
            {
                "id": r["id"],
                "class_id": r["class_id"],
                "seat_no": r["seat_no"],
                "name": r["name"],
                "active": bool(r["active"]),
            }
            for r in rows
        ]

    def bulk_import_students(self, class_id: str, rows: list[tuple[str, str]]) -> dict[str, Any]:
        """Import (seat_no, name) pairs preserving leading zeros; skip exact duplicates, reject seat conflicts."""
        existing = self.list_students_for_class(class_id, include_inactive=True)
        by_seat = {_normalize_seat_no(s["seat_no"]): s for s in existing}
        conflicts: list[str] = []
        to_insert: list[tuple[str, str]] = []
        skipped = 0
        seen_in_batch: set[str] = set()

        for raw_seat, raw_name in rows:
            seat = _normalize_seat_no(raw_seat)
            name = str(raw_name).strip()
            if not seat or not name:
                continue
            if seat in seen_in_batch:
                conflicts.append(f"导入清单内学号重复：{seat}")
                continue
            seen_in_batch.add(seat)
            if seat in by_seat:
                cur = by_seat[seat]
                if cur["name"].strip() == name and cur["active"]:
                    skipped += 1
                    continue
                conflicts.append(f"学号 {seat} 冲突（已有：{cur['name']}，状态：{'在册' if cur['active'] else '已移出'}）")
                continue
            to_insert.append((seat, name))

        if conflicts:
            return {"added": 0, "skipped": skipped, "conflicts": conflicts}

        with self._conn() as conn:
            for seat, name in to_insert:
                sid = f"stu-{secrets.token_hex(6)}"
                conn.execute(
                    "INSERT INTO students(id, class_id, seat_no, name, active) VALUES (?, ?, ?, ?, 1)",
                    (sid, class_id, seat, name),
                )
        return {"added": len(to_insert), "skipped": skipped, "conflicts": []}

    def update_student(
        self, student_id: str, *, teacher_id: str, seat_no: str, name: str, is_admin: bool = False
    ) -> dict[str, Any]:
        seat = _normalize_seat_no(seat_no)
        nm = name.strip()
        if not seat or not nm:
            raise ValueError("学号和姓名不能为空")
        with self._conn() as conn:
            if is_admin:
                row = conn.execute(
                    "SELECT id, class_id FROM students WHERE id = ?", (student_id,)
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT s.id, s.class_id FROM students s JOIN classes c ON s.class_id = c.id "
                    "WHERE s.id = ? AND c.teacher_id = ?",
                    (student_id, teacher_id),
                ).fetchone()
            if not row:
                raise KeyError(student_id)
            dup = conn.execute(
                "SELECT id FROM students WHERE class_id = ? AND seat_no = ? AND id != ?",
                (row["class_id"], seat, student_id),
            ).fetchone()
            if dup:
                raise ValueError(f"同班已存在学号 {seat}")
            conn.execute("UPDATE students SET seat_no = ?, name = ? WHERE id = ?", (seat, nm, student_id))
        return {"id": student_id, "class_id": row["class_id"], "seat_no": seat, "name": nm}

    def set_student_active(
        self, student_id: str, *, teacher_id: str, active: bool, is_admin: bool = False
    ) -> dict[str, Any]:
        """Deactivate (or restore) student; never hard-delete if student has submission history."""
        with self._conn() as conn:
            if is_admin:
                row = conn.execute(
                    "SELECT id, class_id, seat_no, name FROM students WHERE id = ?", (student_id,)
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT s.id, s.class_id, s.seat_no, s.name FROM students s JOIN classes c ON s.class_id = c.id "
                    "WHERE s.id = ? AND c.teacher_id = ?",
                    (student_id, teacher_id),
                ).fetchone()
            if not row:
                raise KeyError(student_id)
            if not active:
                has_sub = conn.execute(
                    "SELECT 1 FROM submissions WHERE student_id = ? LIMIT 1", (student_id,)
                ).fetchone()
                if has_sub:
                    conn.execute("UPDATE students SET active = 0 WHERE id = ?", (student_id,))
                    return {"id": student_id, "action": "archived", "active": False}
                conn.execute("DELETE FROM students WHERE id = ?", (student_id,))
                return {"id": student_id, "action": "deleted", "active": False}
            conn.execute("UPDATE students SET active = 1 WHERE id = ?", (student_id,))
            return {"id": student_id, "action": "restored", "active": True}

    # --- Devices (Multi-class & Heartbeat) ---
    def list_devices_for_teacher(
        self,
        teacher_id: str,
        *,
        is_admin: bool = False,
        include_revoked: bool = False,
    ) -> list[dict[str, Any]]:
        revoked_clause = "" if include_revoked else "revoked = 0"
        with self._conn() as conn:
            if is_admin:
                where = f"WHERE {revoked_clause} " if revoked_clause else ""
                rows = conn.execute(
                    "SELECT device_id, class_id, allowed_class_ids_json, unlabeled_class_id, revoked, last_seen_at, upload_count, created_at "
                    f"FROM device_tokens {where}ORDER BY revoked ASC, created_at DESC"
                ).fetchall()
            else:
                where = f"WHERE teacher_id = ? AND {revoked_clause} " if revoked_clause else "WHERE teacher_id = ? "
                rows = conn.execute(
                    "SELECT device_id, class_id, allowed_class_ids_json, unlabeled_class_id, revoked, last_seen_at, upload_count, created_at "
                    f"FROM device_tokens {where}ORDER BY revoked ASC, created_at DESC",
                    (teacher_id,),
                ).fetchall()
        out = []
        for r in rows:
            try:
                allowed = json.loads(r["allowed_class_ids_json"] or "[]")
            except Exception:
                allowed = []
            if r["class_id"] not in allowed:
                allowed = [r["class_id"], *allowed]
            out.append(
                {
                    "device_id": r["device_id"],
                    "class_id": r["class_id"],
                    "allowed_class_ids": allowed,
                    "unlabeled_class_id": r["unlabeled_class_id"],
                    "revoked": bool(r["revoked"]),
                    "last_seen_at": _bj_ts(r["last_seen_at"]),
                    "upload_count": int(r["upload_count"] or 0),
                    "created_at": _bj_ts(r["created_at"]),
                }
            )
        return out

    def update_device_classes(
        self,
        device_id: str,
        *,
        teacher_id: str,
        class_id: str,
        allowed_class_ids: list[str],
        is_admin: bool = False,
        unlabeled_class_id: str | None = None,
        preserve_unlabeled: bool = False,
    ) -> dict[str, Any]:
        allowed = list(dict.fromkeys([class_id, *(allowed_class_ids or [])]))
        if unlabeled_class_id is not None and unlabeled_class_id not in allowed:
            raise ValueError("只写学号的默认班须在设备授权范围内")
        default_expr = "?"
        default_args = [unlabeled_class_id]
        if preserve_unlabeled:
            placeholders = ",".join("?" for _ in allowed)
            default_expr = f"CASE WHEN unlabeled_class_id IN ({placeholders}) THEN unlabeled_class_id END"
            default_args = allowed
        scope = "device_id = ? AND revoked = 0"
        scope_args = [device_id]
        if not is_admin:
            scope += " AND teacher_id = ?"
            scope_args.append(teacher_id)
        with self._conn() as conn:
            cur = conn.execute(
                f"UPDATE device_tokens SET class_id = ?, allowed_class_ids_json = ?, unlabeled_class_id = {default_expr} "
                f"WHERE {scope}", [class_id, json.dumps(allowed), *default_args, *scope_args],
            )
            if cur.rowcount == 0:
                raise KeyError(device_id)
        return {"device_id": device_id, "class_id": class_id, "allowed_class_ids": allowed}

    def revoke_device(self, device_id: str, *, teacher_id: str, is_admin: bool = False) -> bool:
        with self._conn() as conn:
            if is_admin:
                cur = conn.execute(
                    "UPDATE device_tokens SET revoked = 1 WHERE device_id = ? AND revoked = 0",
                    (device_id,),
                )
            else:
                cur = conn.execute(
                    "UPDATE device_tokens SET revoked = 1 WHERE device_id = ? AND teacher_id = ? AND revoked = 0",
                    (device_id, teacher_id),
                )
            return cur.rowcount > 0

    def increment_device_upload(self, device_id: str, teacher_id: str) -> None:
        now = beijing_now_iso()
        with self._conn() as conn:
            conn.execute(
                "UPDATE device_tokens SET upload_count = COALESCE(upload_count, 0) + 1, last_seen_at = ? "
                "WHERE device_id = ? AND teacher_id = ? AND revoked = 0",
                (now, device_id, teacher_id),
            )

    def get_device_allowed_classes(self, device_id: str, teacher_id: str, fallback_class_id: str,
                                   *, token_hash: str | None = None) -> list[dict[str, Any]]:
        with self._conn() as conn:
            predicate = " AND token_hash = ?" if token_hash is not None else ""
            params = (device_id, teacher_id, token_hash) if token_hash is not None else (device_id, teacher_id)
            row = conn.execute(
                "SELECT class_id, allowed_class_ids_json, unlabeled_class_id FROM device_tokens "
                f"WHERE device_id = ? AND teacher_id = ? AND revoked = 0{predicate} ORDER BY created_at DESC LIMIT 1",
                params,
            ).fetchone()
            if token_hash is not None and not row:
                return []
            allowed = [fallback_class_id]
            if row:
                try:
                    parsed = json.loads(row["allowed_class_ids_json"] or "[]")
                except Exception:
                    parsed = []
                allowed = list(dict.fromkeys([row["class_id"], *parsed]))
            placeholders = ",".join("?" for _ in allowed)
            cls_rows = conn.execute(
                f"SELECT id, name, teacher_id, workbook_id FROM classes WHERE id IN ({placeholders})",
                allowed,
            ).fetchall()
        return [{**dict(r), "unlabeled_default": bool(row and r["id"] == row["unlabeled_class_id"])} for r in cls_rows]

    def match_class_label(self, allowed_classes: list[dict[str, Any]], detected_class: str | None) -> str | None:
        """Match handwritten class_label (e.g. '205', '二(5)') strictly within device's allowed classes."""
        if not allowed_classes:
            return None
        if not detected_class:
            if len(allowed_classes) == 1:
                return str(allowed_classes[0]["id"])
            return next((c["id"] for c in allowed_classes if c.get("unlabeled_default")), None)
        target = _normalize_class_digits(detected_class)
        matches = [
            str(c["id"])
            for c in allowed_classes
            if _normalize_class_digits(c["name"]) == target or str(c["name"]).strip() == detected_class.strip()
        ]
        return matches[0] if len(matches) == 1 else None

    # --- Per-page Capture Inbox (capture_pages) ---
    @staticmethod
    def _sync_inbox_receipt(conn: sqlite3.Connection, event_id: str) -> None:
        # Duplicate uploads also read the stored status directly. Only persist a
        # settled result, keeping the original reason until all workers finish.
        event = conn.execute(
            "SELECT status, page_shas_json FROM capture_events WHERE event_id=?", (event_id,)
        ).fetchone()
        if not event or event["status"] not in ("blank_candidate", *ACTIONABLE_CAPTURE_STATUSES):
            return
        pages = conn.execute("SELECT status FROM capture_pages WHERE event_id=?", (event_id,)).fetchall()
        resolved = _resolved_receipt(event, pages)
        if resolved not in ("processing", "requeued", event["status"]):
            conn.execute("UPDATE capture_events SET status=? WHERE event_id=?", (resolved, event_id))

    def settle_fixed_page_retry(self, page_id: str) -> None:
        """Prove the missing sibling was outside the assignment before clearing a failed receipt."""
        from .blank_routing import approved_source, matches_blank_layout

        def snapshot(conn: sqlite3.Connection) -> sqlite3.Row | None:
            return conn.execute(
                """SELECT e.event_id, e.manual_pages_json, e.page_shas_json, p.position,
                          p.photo_sha256, p.page, p.class_id, p.workbook_id, p.submission_id, k.data_json
                   FROM capture_pages p JOIN capture_events e ON e.event_id=p.event_id
                   JOIN submissions s ON s.id=p.submission_id AND s.status='graded'
                        AND s.photo_sha256=p.photo_sha256 AND s.student_id=p.student_id
                        AND s.class_id=p.class_id AND s.workbook_id=p.workbook_id AND s.page=p.page
                   JOIN answer_keys k ON k.workbook_id=p.workbook_id AND k.page=p.page
                   WHERE p.id=? AND p.status='graded' AND e.status='failed'
                        AND e.manual_class_id=p.class_id AND k.status='teacher_approved'
                        AND NOT EXISTS (SELECT 1 FROM capture_pages other
                                        WHERE other.event_id=p.event_id AND other.id<>p.id)""", (page_id,)
            ).fetchone()

        with self._conn() as conn:
            row = snapshot(conn)
        if not row or json.loads(row["manual_pages_json"] or "null") != [row["page"]]:
            return
        photos = json.loads(row["page_shas_json"])
        pos = row["position"] - 1
        if (not isinstance(photos, list) or len(photos) != 2 or pos not in (0, 1)
                or photos[pos] != row["photo_sha256"] or photos[0] == photos[1]):
            return
        # Registration is local and can be slow. Do not hold a SQLite write lock here.
        blank = approved_source(decode_answer_key(row["data_json"]), self.photo_path)
        if not blank:
            return
        for index, digest in enumerate(photos):
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                return
            data = self.photo_path(digest).read_bytes()
            if sha256_bytes(data) != digest or matches_blank_layout(blank, data) is not (index == pos):
                return
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if snapshot(conn) == row:
                conn.execute("UPDATE capture_events SET status='graded' WHERE event_id=?", (row["event_id"],))

    def upsert_capture_page(
        self,
        *,
        page_id: str,
        event_id: str,
        position: int,
        teacher_id: str,
        class_id: str | None,
        workbook_id: str | None,
        page: int | None,
        student_id: str | None,
        photo_sha256: str,
        status: str,
        detected_class: str | None = None,
        detected_student_no: str | None = None,
        detected_prefix: str | None = None,
        has_blue_star: bool = False,
        force_unmarked: bool = False,
        error_message: str = "",
        submission_id: str | None = None,
        blank_run: dict | None = None,
    ) -> dict[str, Any]:
        if blank_run is not None and (status != "blank_candidate" or submission_id is not None):
            raise ValueError("空白回执只能随疑似空白页保存")
        now = beijing_now_iso()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO capture_pages(id, event_id, position, teacher_id, class_id, workbook_id, page, "
                "student_id, photo_sha256, status, detected_class, detected_student_no, detected_prefix, "
                "has_blue_star, force_unmarked, error_message, submission_id, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET teacher_id=excluded.teacher_id, class_id=excluded.class_id, workbook_id=excluded.workbook_id, "
                "page=excluded.page, student_id=excluded.student_id, status=excluded.status, "
                "detected_class=excluded.detected_class, detected_student_no=excluded.detected_student_no, "
                "detected_prefix=excluded.detected_prefix, has_blue_star=excluded.has_blue_star, "
                "force_unmarked=excluded.force_unmarked, error_message=excluded.error_message, "
                "submission_id=excluded.submission_id, updated_at=excluded.updated_at",
                (
                    page_id,
                    event_id,
                    position,
                    teacher_id,
                    class_id,
                    workbook_id,
                    page,
                    student_id,
                    photo_sha256,
                    status,
                    detected_class,
                    detected_student_no,
                    detected_prefix,
                    1 if has_blue_star else 0,
                    1 if force_unmarked else 0,
                    error_message,
                    submission_id,
                    now,
                    now,
                ),
            )
            if blank_run is not None:
                conn.execute(
                    "INSERT INTO blank_candidate_runs(capture_page_id, created_at, run_json) VALUES (?, ?, ?)",
                    (page_id, now, json.dumps(blank_run, ensure_ascii=False)),
                )
            if status not in ("processing", "requeued"):
                self._sync_inbox_receipt(conn, event_id)
        return {"id": page_id, "status": status, "updated_at": now}

    def _shared_device_ids_for_teacher(self, conn: sqlite3.Connection, teacher_id: str) -> list[str]:
        """Return active device_ids whose allowed classes include any class owned by teacher_id."""
        owned_class_ids = {
            str(r["id"])
            for r in conn.execute("SELECT id FROM classes WHERE teacher_id = ?", (teacher_id,)).fetchall()
        }
        if not owned_class_ids:
            return []
        rows = conn.execute(
            "SELECT device_id, class_id, allowed_class_ids_json FROM device_tokens WHERE revoked = 0"
        ).fetchall()
        shared: list[str] = []
        seen: set[str] = set()
        for r in rows:
            dev_id = str(r["device_id"])
            if dev_id in seen:
                continue
            allowed = {str(r["class_id"])}
            try:
                for cid in json.loads(r["allowed_class_ids_json"] or "[]"):
                    allowed.add(str(cid))
            except Exception:
                pass
            if allowed & owned_class_ids:
                seen.add(dev_id)
                shared.append(dev_id)
        return shared

    def _capture_page_scope_sql(
        self, conn: sqlite3.Connection, teacher_id: str
    ) -> tuple[str, list[Any]]:
        """SQL predicate + params for capture_pages visible to a non-admin teacher.

        Includes pages owned by the teacher AND 'unknown_class' pages uploaded by any
        multi-class capture device authorized for one of this teacher's classes.
        """
        shared_devices = self._shared_device_ids_for_teacher(conn, teacher_id)
        if not shared_devices:
            return "teacher_id = ?", [teacher_id]
        dev_ph = ",".join("?" for _ in shared_devices)
        sql = (
            "(teacher_id = ? OR (status = 'unknown_class' AND event_id IN "
            f"(SELECT event_id FROM capture_events WHERE device_id IN ({dev_ph}))))"
        )
        return sql, [teacher_id, *shared_devices]

    def get_capture_event_queue_counts(
        self,
        teacher_id: str,
        *,
        is_admin: bool = False,
    ) -> dict[str, int]:
        with self._conn() as conn:
            if is_admin:
                rows = conn.execute(
                    "SELECT status, COUNT(*) as cnt FROM capture_events "
                    "WHERE status IN ('received', 'grading') GROUP BY status"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT status, COUNT(*) as cnt FROM capture_events "
                    "WHERE status IN ('received', 'grading') "
                    "AND (teacher_id = ? OR class_id IN (SELECT id FROM classes WHERE teacher_id = ?) "
                    "OR manual_class_id IN (SELECT id FROM classes WHERE teacher_id = ?)) "
                    "GROUP BY status",
                    (teacher_id, teacher_id, teacher_id),
                ).fetchall()
        out = {"received": 0, "grading": 0}
        for r in rows:
            out[str(r["status"])] = int(r["cnt"])
        return out

    def list_capture_pages(
        self,
        teacher_id: str,
        *,
        status_filter: str = "actionable",
        is_admin: bool = False,
        offset: int = 0,
    ) -> dict[str, Any]:
        with self._conn() as conn:
            scope, params = ("1", []) if is_admin else self._capture_page_scope_sql(conn, teacher_id)
            counts_rows = conn.execute(
                f"SELECT status, COUNT(*) as cnt FROM capture_pages WHERE {scope} GROUP BY status", params,
            ).fetchall()
            counts = {r["status"]: int(r["cnt"]) for r in counts_rows}
            actionable_count = sum(counts.get(st, 0) for st in ACTIONABLE_CAPTURE_STATUSES)
            if status_filter == "actionable":
                placeholders = ",".join("?" for _ in ACTIONABLE_CAPTURE_STATUSES)
                scope += f" AND status IN ({placeholders})"
                params.extend(ACTIONABLE_CAPTURE_STATUSES)
            elif status_filter != "all":
                scope += " AND status = ?"
                params.append(status_filter)
            rows = conn.execute(
                f"SELECT * FROM capture_pages WHERE {scope} ORDER BY updated_at DESC, id DESC LIMIT 200 OFFSET ?",
                [*params, offset],
            ).fetchall()
        items = []
        for r in rows:
            d = dict(r)
            d["has_blue_star"] = bool(d["has_blue_star"])
            d["force_unmarked"] = bool(d["force_unmarked"])
            d["created_at"] = _bj_ts(d.get("created_at"))
            d["updated_at"] = _bj_ts(d.get("updated_at"))
            items.append(d)
        return {"actionable_count": actionable_count, "counts": counts, "items": items}

    def get_capture_page(
        self,
        page_id: str,
        *,
        teacher_id: str,
        is_admin: bool = False,
    ) -> dict[str, Any] | None:
        with self._conn() as conn:
            if is_admin:
                row = conn.execute(
                    "SELECT * FROM capture_pages WHERE id = ?",
                    (page_id,),
                ).fetchone()
            else:
                scope_sql, scope_params = self._capture_page_scope_sql(conn, teacher_id)
                row = conn.execute(
                    f"SELECT * FROM capture_pages WHERE id = ? AND {scope_sql}",
                    [page_id, *scope_params],
                ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["has_blue_star"] = bool(d["has_blue_star"])
        d["force_unmarked"] = bool(d["force_unmarked"])
        d["created_at"] = _bj_ts(d.get("created_at"))
        d["updated_at"] = _bj_ts(d.get("updated_at"))
        return d

    def pending_left_headers(
        self, page_ids: list[str], *, teacher_id: str, is_admin: bool = False,
    ) -> dict[str, str]:
        """Identify skipped left photos only for unresolved, class-locked right pages."""
        if not page_ids:
            return {}
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT p.id, p.photo_sha256, p.page, e.page_shas_json, e.manual_pages_json "
                "FROM capture_pages p JOIN capture_events e ON e.event_id=p.event_id "
                "JOIN classes c ON c.id=p.class_id AND c.teacher_id=p.teacher_id "
                f"WHERE p.id IN ({','.join('?' for _ in page_ids)}) AND (? OR p.teacher_id=?) "
                "AND p.status='unknown_student' AND p.student_id IS NULL AND p.submission_id IS NULL "
                "AND p.position=2 AND p.class_id=e.manual_class_id AND p.page IS NOT NULL "
                "AND NOT EXISTS (SELECT 1 FROM capture_pages s WHERE s.event_id=p.event_id AND s.position=1)",
                [*page_ids, is_admin, teacher_id],
            ).fetchall()
        sources = {}
        for row in rows:
            try:
                photos = json.loads(row["page_shas_json"])
                targets = json.loads(row["manual_pages_json"] or "null")
            except (TypeError, ValueError):
                continue
            if (targets == [row["page"]] and isinstance(photos, list) and len(photos) == 2
                    and photos[1] == row["photo_sha256"] and photos[0] != photos[1]
                    and isinstance(photos[0], str) and re.fullmatch("[0-9a-f]{64}", photos[0])
                    and self.photo_path(photos[0]).is_file()):
                sources[row["id"]] = photos[0]
        return sources

    def discard_duplicate_submission(
        self, submission_id: str, *, teacher_id: str, is_admin: bool,
        class_id: str, student_id: str, workbook_id: str, page: int,
    ) -> bool:
        """Withdraw one duplicate, preserving the scan, grading run and teacher decisions."""
        with self._conn() as conn:
            # Serialize competing deletions so at least one eligible scan always remains.
            conn.execute("BEGIN IMMEDIATE")
            sub = conn.execute(
                "SELECT s.*, c.teacher_id AS owner FROM submissions s JOIN classes c ON c.id=s.class_id "
                "WHERE s.id=? AND s.status='graded'", (submission_id,),
            ).fetchone()
            if not sub or (not is_admin and (sub["teacher_id"] != teacher_id or sub["owner"] != teacher_id)):
                return False
            eligible = conn.execute(
                f"SELECT DISTINCT id FROM ({GRADED_SCAN_HISTORY}) WHERE student_id=? AND workbook_id=? AND page=?",
                (class_id, student_id, workbook_id, page),
            ).fetchall()
            if submission_id not in {row["id"] for row in eligible}:
                raise ValueError("这份作业的归属或状态已变化，请刷新后核对")
            if len(eligible) < 2:
                raise ValueError("该页只剩一份有效作业，不能删除")
            # Historical imports may have no capture page. Never follow the spread or photo hash.
            pages = conn.execute(
                "SELECT * FROM capture_pages WHERE id=? OR submission_id=?", (submission_id, submission_id)
            ).fetchall()
            if pages:
                cp = pages[0]
                if len(pages) != 1 or cp["submission_id"] not in (None, submission_id) or any(
                    cp[k] != sub[k] for k in ("teacher_id", "class_id", "student_id", "workbook_id", "page",
                                             "photo_sha256", "status")
                ):
                    raise ValueError("采集页与作业记录不一致，请刷新后核对原图")
                # Retain the link even for a legacy ID-only match to prevent accidental requeue.
                conn.execute("UPDATE capture_pages SET status='discarded', submission_id=?, updated_at=? WHERE id=?",
                             (submission_id, beijing_now_iso(), cp["id"]))
            conn.execute("UPDATE submissions SET status='discarded' WHERE id=?", (submission_id,))
            return True

    def correct_submission_page(
        self, submission_id: str, *, teacher_id: str, is_admin: bool, page: int,
    ) -> dict[str, Any] | None:
        """Retire the wrong rubric and its decisions atomically. Never relabel graded answers."""
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            old = conn.execute("SELECT * FROM submissions WHERE id=? AND status='graded'", (submission_id,)).fetchone()
            if not old or (not is_admin and old["teacher_id"] != teacher_id):
                return None
            if page < 1 or page == old["page"]:
                raise ValueError("请填写与原页不同的正整数页码")
            pages = conn.execute(
                "SELECT * FROM capture_pages WHERE submission_id=?", (submission_id,)
            ).fetchall()
            if len(pages) != 1 or pages[0]["status"] != "graded" or any(
                pages[0][k] != old[k] for k in
                ("teacher_id", "class_id", "student_id", "workbook_id", "page", "photo_sha256")
            ):
                raise ValueError("无法唯一对应已批采集页，请刷新后核对原图")
            if not self.photo_path(old["photo_sha256"]).is_file():
                raise ValueError("原图缺失，无法重批")
            cp = pages[0]
            overrides = conn.execute(
                "SELECT * FROM field_overrides WHERE submission_id=?", (submission_id,)
            ).fetchall()
            now = beijing_now_iso()
            conn.execute(
                "INSERT INTO page_corrections(previous_id,capture_page_id,replacement_id,target_page,"
                "corrected_by,corrected_at,submission_json,overrides_json) VALUES (?,?,?,?,?,?,?,?)",
                (submission_id, cp["id"], "regrade-" + secrets.token_hex(16), page, teacher_id, now,
                 json.dumps(dict(old), ensure_ascii=False),
                 json.dumps([dict(row) for row in overrides], ensure_ascii=False)),
            )
            approved = conn.execute(
                "SELECT 1 FROM answer_keys WHERE workbook_id=? AND page=? AND status='teacher_approved'",
                (old["workbook_id"], page),
            ).fetchone()
            status = "requeued" if approved else "awaiting_answer_key"
            conn.execute(
                "UPDATE capture_pages SET page=?, submission_id=NULL, status=?, updated_at=?, "
                "error_message='' WHERE id=?", (page, status, now, cp["id"]),
            )
            conn.execute("DELETE FROM submissions WHERE id=?", (submission_id,))
            return {"page": page, "status": status, "capture_page_id": cp["id"]}

    def resolve_capture_page(
        self,
        page_id: str,
        *,
        teacher_id: str,
        is_admin: bool = False,
        class_id: str | None = None,
        student_id: str | None = None,
        workbook_id: str | None = None,
        page: int | None = None,
        force_unmarked: bool | None = None,
    ) -> dict[str, Any] | None:
        cur = self.get_capture_page(page_id, teacher_id=teacher_id, is_admin=is_admin)
        if not cur:
            return None
        new_cls = class_id if class_id is not None else cur["class_id"]
        new_stu = student_id if student_id is not None else cur["student_id"]
        if new_cls != cur["class_id"] and not student_id:
            raise ValueError("变更班级后请重新选择学生")
        new_wb = workbook_id if workbook_id is not None else cur["workbook_id"]
        new_pg = page if page is not None else cur["page"]
        new_force = force_unmarked if force_unmarked is not None else cur["force_unmarked"]
        if cur["error_message"] == PRECHECK_FAILED:
            if not (new_cls and new_stu and new_wb and new_pg and force_unmarked is True):
                raise ValueError("预检失败，请核对归属并确认有作答且未经教师批改")
        if cur["status"] == "blank_candidate":
            # The teacher has explicitly requested grading, even if the page looks empty.
            new_force = True
        target_teacher_id = cur["teacher_id"]
        now = beijing_now_iso()
        with self._conn() as conn:
            if new_stu and not conn.execute(
                "SELECT 1 FROM students WHERE id=? AND class_id=? AND active=1", (new_stu, new_cls)
            ).fetchone():
                raise ValueError("学生不在所选班级的有效名单中")
            if new_cls:
                cls_row = conn.execute("SELECT teacher_id FROM classes WHERE id = ?", (new_cls,)).fetchone()
                if cls_row and cls_row["teacher_id"]:
                    target_teacher_id = str(cls_row["teacher_id"])
            updated = conn.execute(
                "UPDATE capture_pages SET teacher_id=?, class_id=?, student_id=?, workbook_id=?, page=?, "
                "force_unmarked=?, status='requeued', error_message='', updated_at=? "
                "WHERE id=? AND submission_id IS NULL AND status NOT IN ('graded','processing','requeued') "
                "AND status=? AND teacher_id=? AND class_id IS ? AND student_id IS ? AND error_message=?",
                (target_teacher_id, new_cls, new_stu, new_wb, new_pg, 1 if new_force else 0, now, page_id,
                 cur["status"], cur["teacher_id"], cur["class_id"], cur["student_id"], cur["error_message"]),
            )
            if not updated.rowcount:
                return None
        return self.get_capture_page(page_id, teacher_id=target_teacher_id if not is_admin else teacher_id, is_admin=is_admin)

    def discard_capture_page(self, page_id: str, *, teacher_id: str, is_admin: bool = False) -> bool:
        cur = self.get_capture_page(page_id, teacher_id=teacher_id, is_admin=is_admin)
        if not cur:
            return False
        with self._conn() as conn:
            cur_upd = conn.execute(
                "UPDATE capture_pages SET status='discarded', updated_at=? WHERE id=? AND status=? "
                "AND teacher_id=? AND class_id IS ? AND status NOT IN ('processing','requeued')",
                (beijing_now_iso(), page_id, cur["status"], cur["teacher_id"], cur["class_id"]),
            )
            if cur_upd.rowcount:
                self._sync_inbox_receipt(conn, cur["event_id"])
            return cur_upd.rowcount == 1

    def reassign_submission_student(
        self,
        submission_id: str,
        *,
        new_student_id: str,
        new_class_id: str | None = None,
        include_sibling_pages: bool = True,
    ) -> dict[str, Any] | None:
        """Reassign a graded submission (and optionally its sibling spread pages) to another student without re-grading."""
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            sub = conn.execute(
                "SELECT id, teacher_id, class_id, student_id, page FROM submissions WHERE id = ? AND status='graded'",
                (submission_id,),
            ).fetchone()
            if not sub:
                return None
            target_class_id = new_class_id or str(sub["class_id"])
            cls_row = conn.execute(
                "SELECT id, teacher_id FROM classes WHERE id = ?", (target_class_id,)
            ).fetchone()
            if not cls_row:
                raise ValueError("目标班级不存在")
            stu_row = conn.execute(
                "SELECT id, class_id, seat_no, name FROM students WHERE id = ?",
                (new_student_id,),
            ).fetchone()
            if not stu_row or str(stu_row["class_id"]) != target_class_id:
                raise ValueError("目标学生不属于所选班级")

            target_teacher_id = str(cls_row["teacher_id"])
            old_student_id = sub["student_id"]
            sub_ids: list[str] = [submission_id]
            cp_ids: list[str] = []

            cp = conn.execute(
                "SELECT id, event_id FROM capture_pages WHERE submission_id = ?",
                (submission_id,),
            ).fetchone()
            if cp:
                if include_sibling_pages and cp["event_id"]:
                    sibs = conn.execute(
                        "SELECT id, submission_id, student_id FROM capture_pages WHERE event_id = ? AND status!='discarded'",
                        (cp["event_id"],),
                    ).fetchall()
                    for s in sibs:
                        if s["id"] == cp["id"] or (old_student_id is not None and s["student_id"] == old_student_id):
                            cp_ids.append(str(s["id"]))
                            if s["submission_id"] and str(s["submission_id"]) not in sub_ids:
                                sub_ids.append(str(s["submission_id"]))
                else:
                    cp_ids.append(str(cp["id"]))

            now = beijing_now_iso()
            sub_ph = ",".join("?" for _ in sub_ids)
            conn.execute(
                f"UPDATE submissions SET teacher_id = ?, class_id = ?, student_id = ? WHERE id IN ({sub_ph})",
                [target_teacher_id, target_class_id, new_student_id, *sub_ids],
            )
            if cp_ids:
                cp_ph = ",".join("?" for _ in cp_ids)
                conn.execute(
                    f"UPDATE capture_pages SET teacher_id = ?, class_id = ?, student_id = ?, updated_at = ? "
                    f"WHERE id IN ({cp_ph})",
                    [target_teacher_id, target_class_id, new_student_id, now, *cp_ids],
                )
        return {
            "submission_id": submission_id,
            "updated_submission_ids": sub_ids,
            "updated_capture_page_ids": cp_ids,
            "class_id": target_class_id,
            "student_id": new_student_id,
            "student_seat_no": str(stu_row["seat_no"]),
            "student_name": str(stu_row["name"]),
        }

    def requeue_awaiting_answer_key(
        self,
        workbook_id: str,
        page: int,
        *,
        teacher_id: str,
        is_admin: bool = False,
    ) -> int:
        with self._conn() as conn:
            if is_admin:
                cur = conn.execute(
                    "UPDATE capture_pages SET status='requeued', error_message='', updated_at=? "
                    "WHERE workbook_id=? AND page=? AND status='awaiting_answer_key'",
                    (beijing_now_iso(), workbook_id, int(page)),
                )
            else:
                cur = conn.execute(
                    "UPDATE capture_pages SET status='requeued', error_message='', updated_at=? "
                    "WHERE teacher_id=? AND workbook_id=? AND page=? AND status='awaiting_answer_key'",
                    (beijing_now_iso(), teacher_id, workbook_id, int(page)),
                )
            return cur.rowcount

    def claim_next_requeued_capture_page(self) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT p.*, (SELECT replacement_id FROM page_corrections WHERE capture_page_id=p.id "
                "ORDER BY rowid DESC LIMIT 1) AS replacement_id FROM capture_pages p "
                "WHERE status = 'requeued' ORDER BY updated_at ASC LIMIT 1"
            ).fetchone()
            if not row:
                return None
            cur = conn.execute(
                "UPDATE capture_pages SET status = 'processing', updated_at = ? WHERE id = ? AND status = 'requeued'",
                (beijing_now_iso(), row["id"]),
            )
            if cur.rowcount != 1:
                return None
        d = dict(row)
        d["has_blue_star"] = bool(d["has_blue_star"])
        d["force_unmarked"] = bool(d["force_unmarked"])
        d["created_at"] = _bj_ts(d.get("created_at"))
        d["updated_at"] = _bj_ts(d.get("updated_at"))
        return d
