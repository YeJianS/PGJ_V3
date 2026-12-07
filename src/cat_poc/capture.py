"""CaptureProvider contract and durable offline spool; hardware adapters are pending."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from PIL import Image


@dataclass(frozen=True)
class CaptureBundle:
    provider: str
    event_id: str
    captured_at: str
    original: Path
    pages: tuple[Path, ...]


class CaptureProvider(Protocol):
    def capture(self) -> CaptureBundle: ...


class FileCaptureProvider:
    """Import existing original/final assets without claiming a real camera integration."""
    def __init__(self, original: Path, pages: list[Path], event_id: str):
        self.original, self.pages, self.event_id = original, pages, event_id

    def capture(self):
        timestamp = datetime.fromtimestamp(self.original.stat().st_mtime, timezone.utc).isoformat()
        return CaptureBundle("file-import", self.event_id, timestamp, self.original, tuple(self.pages))


class Transport(Protocol):
    def send(self, manifest: dict, assets: dict[str, bytes]) -> dict: ...


class CaptureSpool:
    def __init__(self, root: Path):
        self.root = root.resolve()
        (self.root / "assets").mkdir(parents=True, exist_ok=True)
        self.database = self.root / "queue.sqlite3"
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS capture_job (
                capture_id TEXT PRIMARY KEY, event_key TEXT UNIQUE NOT NULL,
                payload TEXT NOT NULL, state TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
                due REAL NOT NULL, lease_token TEXT, lease_until REAL,
                last_error TEXT, delivered_at REAL)""")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.database, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db: yield db
        finally:
            db.close()

    def asset(self, path: Path, jpeg_quality=None, page_limit=False, capacity=True):
        """Store one image. Historical retries pass capacity=False to keep their saved hash."""
        from cat_images import encode
        with Image.open(path) as image:
            image.verify()
        content = path.read_bytes()
        if page_limit:
            from .page_image import encode_page
            content = encode_page(content)
        elif jpeg_quality is not None:
            import io
            from PIL import ImageOps
            with Image.open(io.BytesIO(content)) as image:
                output = io.BytesIO()
                ImageOps.exif_transpose(image).convert('RGB').save(
                    output, format='JPEG', quality=jpeg_quality, optimize=True, subsampling=0)
            candidate = output.getvalue()
            if len(candidate) < len(content):
                content = candidate
        if capacity:
            content = encode(content)
        digest = hashlib.sha256(content).hexdigest()
        target = self.root / "assets" / digest
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise ValueError("本地缓存图像损坏")
        else:
            import os
            temporary = target.with_suffix("." + uuid.uuid4().hex + ".partial")
            try:
                with temporary.open("xb") as stream:
                    stream.write(content)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
        return {"sha256": digest, "bytes": len(content)}

    def enqueue(self, bundle: CaptureBundle, school_id: str, class_id: str, student_id: str, now=None):
        for value in (school_id, class_id, student_id, bundle.event_id, bundle.provider):
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", value):
                raise ValueError("组织、学生、事件及提供者标识仅允许英文字母数字、点、短横线、下划线")
        if not bundle.pages or len(bundle.pages) > 2:
            raise ValueError("一次采集应包含1～2张已分页图")
        moment = datetime.fromisoformat(bundle.captured_at)
        if moment.tzinfo is None:
            raise ValueError("拍照时间必须包含时区")
        payload = {"school_id": school_id, "class_id": class_id, "student_id": student_id,
                   "provider": bundle.provider, "event_id": bundle.event_id, "captured_at": bundle.captured_at,
                   "original": self.asset(bundle.original), "pages": [self.asset(p) for p in bundle.pages]}
        serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False)
        key = f"{bundle.provider}:{bundle.event_id}"
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT capture_id,payload FROM capture_job WHERE event_key=?", (key,)).fetchone()
            if existing:
                if existing["payload"] != serialized:
                    raise ValueError("同一采集事件的身份或图像内容冲突，不能覆盖原记录")
                return existing["capture_id"]
            identifier = str(uuid.uuid4())
            db.execute("INSERT INTO capture_job(capture_id,event_key,payload,state,due) VALUES(?,?,?,'pending',?)", (
                identifier, key, serialized, time.time() if now is None else now))
        return identifier

    def claim(self, now=None, lease_seconds=120):
        now = time.time() if now is None else now
        if lease_seconds <= 0:
            raise ValueError("租约时间必须为正数")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""SELECT * FROM capture_job WHERE
                (state IN ('pending','retry') AND due<=?) OR (state='leased' AND lease_until<=?)
                ORDER BY due,capture_id LIMIT 1""", (now, now)).fetchone()
            if row is None: return None
            token = uuid.uuid4().hex
            db.execute("UPDATE capture_job SET state='leased',lease_token=?,lease_until=?,attempts=attempts+1 WHERE capture_id=?", (
                token, now + lease_seconds, row["capture_id"]))
            return {"capture_id": row["capture_id"], "lease_token": token,
                    "idempotency_key": row["capture_id"], **json.loads(row["payload"])}

    def finish(self, capture_id, token, accepted, error_type=None, now=None):
        now = time.time() if now is None else now
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM capture_job WHERE capture_id=? AND state='leased' AND lease_token=? AND lease_until>?", (capture_id, token, now)).fetchone()
            if row is None:
                raise ValueError("上传租约已失效，旧任务不得覆盖新任务状态")
            delay = min(300, 5 * 2 ** min(row["attempts"], 6))
            safe_error = error_type if error_type and re.fullmatch(r"[A-Za-z0-9_]{1,80}", error_type) else None
            db.execute("UPDATE capture_job SET state=?,due=?,lease_token=NULL,lease_until=NULL,last_error=?,delivered_at=? WHERE capture_id=?", (
                "delivered" if accepted else "retry", now + delay,
                None if accepted else safe_error, now if accepted else None, capture_id))

    def assets(self, manifest):
        result = {}
        for asset in [manifest["original"], *manifest["pages"]]:
            digest = asset["sha256"]
            if not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ValueError("缓存资产标识无效")
            data = (self.root / "assets" / digest).read_bytes()
            if len(data) != asset["bytes"] or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("本地缓存图像损坏，停止发送")
            result[digest] = data
        return result

    def status(self):
        with self.connect() as db:
            return [dict(row) for row in db.execute("SELECT capture_id,state,attempts,due,last_error,delivered_at FROM capture_job ORDER BY due")]


def deliver_one(spool: CaptureSpool, transport: Transport, now=None):
    job = spool.claim(now)
    if job is None: return False
    token = job.pop("lease_token")
    try:
        receipt = transport.send(job, spool.assets(job))
        if receipt.get("accepted") is not True or receipt.get("capture_id") != job["capture_id"]:
            raise ValueError("服务端确认不匹配")
    except Exception as error:
        spool.finish(job["capture_id"], token, False, type(error).__name__, now)
        return False
    spool.finish(job["capture_id"], token, True, now=now)
    return True


def main():
    parser = argparse.ArgumentParser(description="CAT 本地采集缓存（文件导入提供者；不调用真实相机）")
    parser.add_argument("--spool", type=Path, default=Path("data/capture-spool"))
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest")
    ingest.add_argument("original", type=Path)
    ingest.add_argument("pages", type=Path, nargs="+")
    ingest.add_argument("--event-id", required=True)
    ingest.add_argument("--school-id", required=True)
    ingest.add_argument("--class-id", required=True)
    ingest.add_argument("--student-id", required=True)
    sub.add_parser("status")
    args = parser.parse_args()
    try:
        spool = CaptureSpool(args.spool)
        if args.command == "status":
            print(json.dumps(spool.status(), ensure_ascii=False, indent=2))
        else:
            provider = FileCaptureProvider(args.original, args.pages, args.event_id)
            print(spool.enqueue(provider.capture(), args.school_id, args.class_id, args.student_id))
    except (ValueError, OSError) as error:
        parser.exit(2, f"采集缓存操作失败：{error}\n")


if __name__ == "__main__": main()
