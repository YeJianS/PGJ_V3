"""Read-only migration tool: import teachers, classes, students, and device token hashes from legacy SQLite."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from pgj.storage import PGJStore, _normalize_seat_no
from pgj.time_utils import beijing_now_iso


def import_legacy_sqlite(
    legacy_db: Path,
    target_data_dir: Path,
    *,
    default_workbook_id: str = "WB-G2A-2025",
) -> dict[str, int]:
    """Read-only import from CAT_pgj_v2 SQLite into PGJ V3 store.

    Preserves teacher password hashes (pbkdf2-sha256), class/student IDs,
    and N150 collector device token_hash so existing teachers and collectors
    switch over without resetting passwords or device credentials.
    """
    if not legacy_db.is_file():
        raise FileNotFoundError(f"Legacy database not found: {legacy_db}")

    uri = f"file:{legacy_db.resolve().as_posix()}?mode=ro"
    src = sqlite3.connect(uri, uri=True)
    src.row_factory = sqlite3.Row

    store = PGJStore(target_data_dir)
    now = beijing_now_iso()
    counts = {"teachers": 0, "classes": 0, "students": 0, "devices": 0}

    try:
        tables = {
            r["name"]
            for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }

        with store._conn() as dst:
            if "users" in tables:
                for u in src.execute(
                    "SELECT id, username, display_name, password_hash, system_admin FROM users WHERE enabled = 1"
                ).fetchall():
                    dst.execute(
                        "INSERT OR IGNORE INTO teachers(id, username, display_name, password_hash, is_admin, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (u["id"], u["username"], u["display_name"], u["password_hash"], int(u["system_admin"]), now),
                    )
                    counts["teachers"] += 1

            if "teacher_classes" in tables:
                for c in src.execute(
                    "SELECT id, owner_id, name FROM teacher_classes WHERE owner_id IS NOT NULL"
                ).fetchall():
                    dst.execute(
                        "INSERT OR IGNORE INTO classes(id, teacher_id, name, workbook_id, created_at) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (c["id"], c["owner_id"], c["name"], default_workbook_id, now),
                    )
                    counts["classes"] += 1

            if "teacher_students" in tables:
                for s in src.execute(
                    "SELECT s.id, s.class_id, s.number, s.name FROM teacher_students s "
                    "JOIN teacher_classes c ON s.class_id = c.id WHERE c.owner_id IS NOT NULL"
                ).fetchall():
                    dst.execute(
                        "INSERT OR IGNORE INTO students(id, class_id, seat_no, name, active) "
                        "VALUES (?, ?, ?, ?, 1)",
                        (s["id"], s["class_id"], _normalize_seat_no(str(s["number"])), s["name"]),
                    )
                    counts["students"] += 1

            if "capture_devices" in tables:
                for d in src.execute(
                    "SELECT id, owner_id, class_id, token_hash FROM capture_devices WHERE revoked = 0"
                ).fetchall():
                    allowed_json = json.dumps([d["class_id"]])
                    dst.execute(
                        "INSERT OR IGNORE INTO device_tokens"
                        "(token_hash, device_id, teacher_id, class_id, allowed_class_ids_json, revoked, created_at) "
                        "VALUES (?, ?, ?, ?, ?, 0, ?)",
                        (d["token_hash"], d["id"], d["owner_id"], d["class_id"], allowed_json, now),
                    )
                    counts["devices"] += 1
    finally:
        src.close()

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only import from legacy CAT_pgj_v2 SQLite to PGJ V3.")
    parser.add_argument("--legacy-db", required=True, type=Path, help="Path to legacy SQLite file (opened read-only)")
    parser.add_argument("--data-dir", default=Path("data/runtime"), type=Path, help="Target PGJ V3 data directory")
    parser.add_argument("--default-workbook-id", default="WB-G2A-2025", help="Default workbook ID for imported classes")
    args = parser.parse_args()

    counts = import_legacy_sqlite(args.legacy_db, args.data_dir, default_workbook_id=args.default_workbook_id)
    print(
        f"Imported (read-only): teachers={counts['teachers']}, classes={counts['classes']}, "
        f"students={counts['students']}, devices={counts['devices']}"
    )


if __name__ == "__main__":
    main()
