"""Persistent class binding, volatile identity and immutable capture intents.

Trusted adapters use observe/begin_paper_capture/stage_paper_capture. Identity is
resolved per saved event, never inherited from a previous book or the screen.
Legacy named capture helpers remain internal for historical records/tests only.
Students cannot inject hardware or recognition events over HTTP.
"""
from collections import deque
from contextlib import contextmanager
import json
from pathlib import Path
import secrets
import shutil
import sqlite3
import threading
import time
import uuid
from urllib.error import HTTPError

from cat_poc.capture import CaptureBundle, CaptureSpool
from .identity import IDENTITY_VERSION, resolve_identity, validate_marks, roster_digest

PAPER_QUEUED = '本页已保存并进入提交队列，可以取书或翻页。'
PAPER_CAPTURING = '正在拍摄，请保持作业本平稳。'
PAPER_SAVED = '原图已保存，可以翻页或换下一本。'
PAPER_PROCESSING = '原图已保存，正在检查分页，请稍候。'
PAPER_HELD = '原图已保存，分页未完成，尚未提交，请教师处理。'
PAPER_FAILED = '原图已保存，后续处理失败，尚未提交，请教师处理。'
CLASS_UNAVAILABLE = '所选班级不可用，已暂停采集。请重新选班或关闭手动选班'


class CaptureClassUnavailable(ValueError):
    """A manual selection lost its roster. Never fall back to an automatic shot."""


class Collector:
    def __init__(self, root, clock=time.monotonic, recover_inflight=True):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.database = self.root/'collector.sqlite3'
        self.clock = clock
        self.lock = threading.RLock()
        self.spool = CaptureSpool(self.root/'spool')
        key_file = self.root/'maintenance-key.txt'
        if not key_file.exists():
            try:
                with key_file.open('x', encoding='utf-8') as stream:
                    stream.write(secrets.token_urlsafe(32))
            except FileExistsError:
                pass
        self.maintenance_key = key_file.read_text(encoding='utf-8').strip()
        with self.db() as db:
            db.executescript('''
CREATE TABLE IF NOT EXISTS config(id INTEGER PRIMARY KEY CHECK(id=1), document TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS roster(id INTEGER PRIMARY KEY CHECK(id=1), document TEXT NOT NULL, synced REAL NOT NULL);
CREATE TABLE IF NOT EXISTS queries(id INTEGER PRIMARY KEY CHECK(id=1), document TEXT NOT NULL, synced REAL NOT NULL);
CREATE TABLE IF NOT EXISTS class_boards(
 class_id TEXT PRIMARY KEY, name TEXT NOT NULL, students_json TEXT NOT NULL,
 assignments_json TEXT NOT NULL, sort_order INTEGER NOT NULL DEFAULT 0, synced REAL NOT NULL);
CREATE TABLE IF NOT EXISTS captures(
 id TEXT PRIMARY KEY, student_id TEXT NOT NULL, class_id TEXT NOT NULL,
 session_id TEXT NOT NULL, device_id TEXT NOT NULL, created REAL NOT NULL,
 state TEXT NOT NULL, spool_id TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS paper_captures(
 id TEXT PRIMARY KEY, class_id TEXT NOT NULL, device_id TEXT NOT NULL,
 created REAL NOT NULL, state TEXT NOT NULL, document TEXT NOT NULL,
 observation TEXT, resolution TEXT, spool_id TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS paper_intents(
 id TEXT PRIMARY KEY, context TEXT NOT NULL, created REAL NOT NULL, state TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS paper_uploads(
 capture_id TEXT PRIMARY KEY REFERENCES paper_captures(id),state TEXT NOT NULL,attempts INTEGER NOT NULL DEFAULT 0,
 due REAL NOT NULL,lease_token TEXT,lease_until REAL,backend_id TEXT,error TEXT);
CREATE TABLE IF NOT EXISTS raw_photos(id TEXT PRIMARY KEY,document TEXT NOT NULL,created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS paging_jobs(
 id TEXT PRIMARY KEY REFERENCES paper_intents(id),document TEXT NOT NULL,due REAL NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS paper_recovery_actions(
 capture_id TEXT PRIMARY KEY REFERENCES paper_captures(id),document TEXT NOT NULL,created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS source_batches(
 id TEXT PRIMARY KEY, state TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS source_batch_books(
 batch_id TEXT PRIMARY KEY REFERENCES source_batches(id),
 workbook_id TEXT, workbook_name TEXT, retry_after REAL NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS source_spreads(
 batch_id TEXT NOT NULL, position INTEGER NOT NULL, document TEXT NOT NULL,
 upload_state TEXT NOT NULL, created REAL NOT NULL,
 PRIMARY KEY(batch_id, position));
''')
            # Startup must not silently re-trigger a physical capture from the previous process.
            if recover_inflight:
                db.execute("UPDATE captures SET state='interrupted',error='Restarted' WHERE state='capturing'")
                db.execute("UPDATE paper_intents SET state='interrupted' WHERE state='capturing'")
            open_batch = db.execute("""SELECT id,workbook_id,workbook_name FROM source_batches
                LEFT JOIN source_batch_books ON batch_id=id WHERE state='open' ORDER BY created DESC LIMIT 1""").fetchone()
        self.source_id = open_batch[0] if open_batch else None
        self.source_workbook_id = open_batch['workbook_id'] if open_batch else None
        self.source_workbook_name = open_batch['workbook_name'] if open_batch else None
        self.storage_status = dict(retention_hours=24,freed_bytes=0,message='上传确认后保留24小时')
        from .retention import initialize
        initialize(self)
        self.session = None
        # A new process starts in automatic mode. Only saved shots retain the override.
        self.manual_class_id = None
        self.manual_class_unavailable = False
        self.manual_pages = None
        self.manual_pages_day = None
        self.view = 'results'
        self.presence = 'unknown'
        self.empty_since = None
        self.last_frame = None
        self.last_sequence = None
        self.seen_occupied = False
        self.clear_required = True
        self.armed = False
        self.connected = False
        self.calibrated = False
        self.device_id = None
        self.inflight = None
        self.last_activity = self.clock()
        self.automatic_empty_since = None
        self.automatic_presence = 'unknown'
        self.data_connected = False
        self.events = deque(maxlen=30)
        self.event_seq = 0
        self.last_hint = ''
        self.prompt = self.source_line() if self.source_id else '请放书。'
        if self.source_id:
            self.view = 'capture'
        from .erasure import replay
        self.erasure_pending=False
        try:replay(self)
        except (OSError,sqlite3.Error,ValueError):
            self.erasure_pending=True
            with self.db() as db:db.execute('DELETE FROM queries')
            self.data_connected=False

    @contextmanager
    def db(self):
        connection = sqlite3.connect(self.database, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def hint(self, text):
        if text == self.last_hint:
            return
        self.last_hint = text
        self.event_seq += 1
        self.events.append(dict(id=self.event_seq, text=text))

    def config(self):
        with self.db() as db:
            row = db.execute('SELECT document FROM config WHERE id=1').fetchone()
        return json.loads(row[0]) if row else None

    def cached_roster(self):
        with self.db() as db:
            row = db.execute('SELECT document,synced FROM roster WHERE id=1').fetchone()
        return (json.loads(row[0]), row[1]) if row else (None, None)

    def bind(self, classroom):
        with self.lock:
            if self.session or self.inflight:
                raise ValueError('当前正在操作，不能更换班级')
            current = self.config()
            if current and current['class_id'] != classroom['id']:
                raise ValueError('本机已绑定班级；跨班迁移需专门维护流程，不能直接覆盖')
            configuration = dict(class_id=classroom['id'], class_name=classroom['name'],
                                 device_id=current['device_id'] if current else uuid.uuid4().hex,
                                 empty_seconds=1.0, idle_seconds=60)
            with self.db() as db:
                db.execute('INSERT OR REPLACE INTO config VALUES(1,?)', (json.dumps(configuration, ensure_ascii=False),))
            self.cache(classroom)

    def cache(self, classroom):
        with self.lock:
            cfg = self.config()
            if not cfg or cfg['class_id'] != classroom['id']:
                raise ValueError('名单不属于绑定班级')
            with self.db() as db:
                db.execute('INSERT OR REPLACE INTO roster VALUES(1,?,?)', (json.dumps(classroom, ensure_ascii=False), time.time()))
            if self.manual_class_id == classroom['id'] and not classroom.get('students'):
                self.manual_class_unavailable = True
            self.data_connected = True

    def cache_boards(self, boards):
        now = time.time()
        with self.lock:
            with self.db() as db:
                db.execute('DELETE FROM class_boards')
                for idx, board in enumerate(boards or []):
                    db.execute(
                        'INSERT INTO class_boards(class_id,name,students_json,assignments_json,sort_order,synced) VALUES(?,?,?,?,?,?)',
                        (
                            str(board['class_id']),
                            str(board.get('name') or board['class_id']),
                            json.dumps(board.get('students') or [], ensure_ascii=False),
                            json.dumps(board.get('assignments') or [], ensure_ascii=False),
                            idx,
                            now,
                        ),
                    )
            if self.manual_class_id and not any(
                b['class_id'] == self.manual_class_id and b.get('students') for b in boards or []
            ):
                self.manual_class_unavailable = True

    def _capture_roster(self, manual_class_id):
        roster, _ = self.cached_roster()
        if not manual_class_id or not roster or manual_class_id == roster['id']:
            return roster
        with self.db() as db:
            row = db.execute(
                'SELECT students_json FROM class_boards WHERE class_id=?', (manual_class_id,)
            ).fetchone()
        return dict(id=manual_class_id, students=json.loads(row[0])) if row else None

    def revoke_rosters(self, class_id=None):
        """An explicit authorization error invalidates the cached grant, even offline."""
        with self.lock:
            cfg = self.config()
            all_classes = class_id is None or not cfg or class_id == cfg['class_id']
            with self.db() as db:
                if all_classes:
                    db.execute('DELETE FROM queries')
                    db.execute('DELETE FROM roster')
                    db.execute('DELETE FROM class_boards')
                else:
                    db.execute('DELETE FROM class_boards WHERE class_id=?', (class_id,))
            if self.manual_class_id and (all_classes or class_id == self.manual_class_id):
                self.manual_class_unavailable = True
            if all_classes:
                self.reset_identity('results')

    def _active_manual_pages(self):
        """Auto-reset fixed grading pages when the calendar day rolls over."""
        if not self.manual_pages:
            return None
        from datetime import date
        today = date.today().isoformat()
        if self.manual_pages_day != today:
            self.manual_pages = None
            self.manual_pages_day = None
            return None
        return list(self.manual_pages)

    def set_capture_pages(self, manual_pages):
        with self.lock:
            if manual_pages is None or len(manual_pages) == 0:
                self.manual_pages = None
                self.manual_pages_day = None
                return None
            cleaned = sorted({int(p) for p in manual_pages})
            if len(cleaned) > 2 or any(p < 1 or p > 999 for p in cleaned):
                raise ValueError('指定批改页须为 1～2 个有效页码（1-999）')
            from datetime import date
            self.manual_pages = cleaned
            self.manual_pages_day = date.today().isoformat()
            return list(self.manual_pages)

    def set_capture_class(self, manual_class_id):
        with self.lock:
            if manual_class_id is not None:
                roster = self._capture_roster(manual_class_id)
                if not self.config() or not roster or not roster.get('students'):
                    raise ValueError('所选班级未授权或名单为空，请同步后重新选择')
            self.manual_class_id = manual_class_id
            self.manual_class_unavailable = False

    def _capture_context(self):
        """Freeze routing and its matching roster before the shutter, under self.lock."""
        cfg = self.config()
        roster = self._capture_roster(self.manual_class_id)
        if self.manual_class_id and (self.manual_class_unavailable or not (roster or {}).get('students')):
            self.manual_class_unavailable = True
            raise CaptureClassUnavailable(CLASS_UNAVAILABLE)
        if not cfg or not roster or not roster.get('students'):
            raise ValueError('请先绑定班级并同步名单')
        if roster['id'] != (self.manual_class_id or cfg['class_id']):
            raise ValueError('名单与采集班级不一致')
        return dict(
            config=cfg,
            roster=roster,
            manual_class_id=self.manual_class_id,
            manual_pages=self._active_manual_pages(),
        )

    def cached_boards(self):
        with self.db() as db:
            rows = db.execute(
                'SELECT class_id,name,students_json,assignments_json,synced FROM class_boards ORDER BY sort_order,name,class_id'
            ).fetchall()
        return [
            dict(
                class_id=r['class_id'],
                class_name=r['name'],
                students=json.loads(r['students_json']),
                assignments=json.loads(r['assignments_json']),
                updated_at=r['synced'],
            )
            for r in rows
        ]

    def source_count(self):
        if not self.source_id:
            return 0
        with self.db() as db:
            return db.execute('SELECT count(*) FROM source_spreads WHERE batch_id=?', (self.source_id,)).fetchone()[0]

    def source_line(self):
        name = self.source_workbook_name or '旧批次未选册，请先完成本次录页'
        return f'{name}，已拍{self.source_count()}开页。'

    def begin_source(self, workbook_id, workbook_name):
        with self.lock:
            if not workbook_id or not workbook_id.strip() or not workbook_name:
                raise ValueError('请先选择作业本')
            if self.source_id:
                if workbook_id != self.source_workbook_id:
                    raise ValueError('更换作业本前请先完成本次录页')
                self.view = 'capture'
                self.prompt = self.source_line()
                return self.source_id
            if not self.config():
                raise ValueError('请先在数据端连接本机采集端')
            if self.inflight:
                raise ValueError('请等待当前拍摄结束')
            if shutil.disk_usage(self.root).free < 512 * 1024 * 1024:
                raise ValueError('本地空间不足')
            identifier = uuid.uuid4().hex
            with self.db() as db:
                db.execute("INSERT INTO source_batches(id,state,created) VALUES(?,?,?)", (identifier, 'open', time.time()))
                db.execute("INSERT INTO source_batch_books(batch_id,workbook_id,workbook_name) VALUES(?,?,?)",
                           (identifier, workbook_id, workbook_name))
            self.source_id = identifier
            self.source_workbook_id = workbook_id
            self.source_workbook_name = workbook_name
            self.view = 'capture'
            self.prompt = self.source_line()
            return identifier

    def save_source_spread(self, bundle: CaptureBundle):
        with self.lock:
            if not self.source_id:
                raise ValueError('当前没有原稿采集')
            if not self.source_workbook_id:
                raise ValueError('旧批次未选册，请先完成本次录页')
            if len(bundle.pages) != 2:
                raise ValueError('一开页需要左右两页')
            batch_id = self.source_id
        # Image verification/copy/fsync must not block state polling or UI actions.
        document = dict(captured_at=bundle.captured_at, original=self.spool.asset(bundle.original),
                        pages=[self.spool.asset(page) for page in bundle.pages])
        with self.lock:
            if self.source_id != batch_id:
                raise ValueError('原稿批次已变化，图片已保留，不归入新批次')
            with self.db() as db:
                db.execute('BEGIN IMMEDIATE')
                position = (db.execute('SELECT max(position) FROM source_spreads WHERE batch_id=?', (self.source_id,)).fetchone()[0] or 0) + 1
                db.execute('INSERT INTO source_spreads VALUES(?,?,?,?,?)',
                           (self.source_id, position, json.dumps(document, ensure_ascii=False, sort_keys=True), 'pending', time.time()))
            self.prompt = self.source_line()
            return position

    def finish_source(self):
        with self.lock:
            if not self.source_id:
                raise ValueError('当前没有原稿采集')
            with self.db() as db:
                # Empty batches have never been opened remotely, including pre-upgrade ones.
                db.execute("""UPDATE source_batches SET state=CASE WHEN EXISTS(
                            SELECT 1 FROM source_spreads WHERE batch_id=source_batches.id)
                            THEN 'closed' ELSE 'uploaded' END WHERE id=?""", (self.source_id,))
            self.source_id = None
            self.source_workbook_id = self.source_workbook_name = None
            self.view = 'results'
            self.prompt = '请放书。'

    def upload_source(self, source):
        # Do not let a rejected batch block later uploads or change its workbook.
        with self.db() as db:
            row = db.execute("""SELECT b.id,b.state,w.workbook_id,s.position,s.document
                FROM source_batches b LEFT JOIN source_batch_books w ON w.batch_id=b.id
                LEFT JOIN source_spreads s ON s.batch_id=b.id AND s.upload_state='pending'
                WHERE (s.position IS NOT NULL OR b.state='closed') AND COALESCE(w.retry_after,0)<=?
                ORDER BY b.created,s.position LIMIT 1""", (time.time(),)).fetchone()
        if not row:
            return False
        batch_id = row['id']
        if row['position'] is not None:
            document = json.loads(row['document'])
            verified = self.spool.assets(document)
            assets = [verified[item['sha256']] for item in [document['original'], *document['pages']]]
        try:
            source.open_source_batch(batch_id, row['workbook_id'])
            if row['position'] is None:
                source.finish_source_batch(batch_id)
            else:
                source.upload_source_spread(batch_id, row['position'], document['captured_at'], assets)
        except HTTPError as exc:
            if exc.code not in (403, 409):
                raise
            with self.db() as db:
                db.execute("""INSERT INTO source_batch_books(batch_id,retry_after) VALUES(?,?)
                    ON CONFLICT(batch_id) DO UPDATE SET retry_after=excluded.retry_after""",
                           (batch_id, time.time() + 300))
            return False
        with self.db() as db:
            db.execute("UPDATE source_batch_books SET retry_after=0 WHERE batch_id=?", (batch_id,))
            if row['position'] is None:
                db.execute("UPDATE source_batches SET state='uploaded' WHERE id=?", (batch_id,))
            else:
                db.execute("UPDATE source_spreads SET upload_state='uploaded' WHERE batch_id=? AND position=?",
                           (batch_id, row['position']))
        return True

    def choose(self):
        with self.lock:
            if self.source_id:
                raise ValueError('教师原稿采集中')
            if not self.config():
                raise ValueError('请教师先初始化班级')
            if self.session:
                raise ValueError('当前学生尚未结束')
            self.view = 'capture'
            self.last_activity = self.clock()
            self.prompt = '请放书。'
            self.hint(self.prompt)

    def _paper_assets(self, bundle, stored):
        """New events use the current capacity profile. A retry keeps the saved profile's bytes."""
        from cat_images import PROFILE
        profile = stored.get('compression_profile') if stored else None
        if stored is None or profile == PROFILE:
            return (self.spool.asset(bundle.original),
                    [self.spool.asset(page) for page in bundle.pages], PROFILE)
        if profile == 'jpeg-original85-page90-v1':
            return (self.spool.asset(bundle.original, jpeg_quality=85, capacity=False),
                    [self.spool.asset(page, jpeg_quality=90, capacity=False) for page in bundle.pages], profile)
        if profile == 'jpeg-page500-v2':
            return (self.spool.asset(bundle.original, jpeg_quality=85, capacity=False),
                    [self.spool.asset(page, page_limit=True, capacity=False) for page in bundle.pages], profile)
        if profile is None:
            return (self.spool.asset(bundle.original, capacity=False),
                    [self.spool.asset(page, capacity=False) for page in bundle.pages], None)
        raise ValueError('同一采集事件的照片、名单或班级冲突')

    def stage_paper_capture(self, bundle: CaptureBundle, *, recovery=None, background=False):
        """Trusted adapter/maintenance CLI only. Save before knowing a student."""
        with self.lock:
            with self.db() as db:
                intent = db.execute('SELECT context FROM paper_intents WHERE id=?', (bundle.event_id,)).fetchone()
                existing = db.execute('SELECT * FROM paper_captures WHERE id=?', (bundle.event_id,)).fetchone()
            stored = json.loads(existing['document']) if existing else None
            if not intent and existing:
                # A repeated maintenance import must keep its original selection.
                cfg = self.config()
                roster = dict(id=existing['class_id'], students=stored['roster'])
                manual_class_id = stored.get('manual_class_id')
                manual_pages = stored.get('manual_pages')
            else:
                context = json.loads(intent['context']) if intent else self._capture_context()
                cfg, roster = context['config'], context['roster']
                manual_class_id = context.get('manual_class_id')
                manual_pages = context.get('manual_pages')
            if not cfg or not roster or not roster.get('students'):
                raise ValueError('请教师先绑定班级并同步有效名单')
            if roster['id'] != (manual_class_id or cfg['class_id']):
                raise ValueError('名单与采集班级不一致')
            # Reuse the durable asset store without creating an upload job or student.
            if not bundle.pages or len(bundle.pages) > 2:
                raise ValueError('一次采集应包含1～2张处理页')
            from datetime import datetime
            if datetime.fromisoformat(bundle.captured_at).tzinfo is None:
                raise ValueError('拍摄时间必须包含时区')
            import re
            if not re.fullmatch(r'[A-Za-z0-9_.-]{1,100}', bundle.event_id):
                raise ValueError('采集事件标识无效')
            original, pages, profile = self._paper_assets(bundle, stored)
            document = dict(provider=bundle.provider, captured_at=bundle.captured_at,
                            original=original, pages=pages,
                            roster=[dict(id=s['id'], number=s['number']) for s in roster['students']],
                            version=IDENTITY_VERSION)
            if manual_class_id:
                document['manual_class_id'] = manual_class_id
            if manual_pages:
                document['manual_pages'] = manual_pages
            if profile:
                document['compression_profile'] = profile
            serialized = json.dumps(document, ensure_ascii=False, sort_keys=True)
            with self.db() as db:
                db.execute('BEGIN IMMEDIATE')
                row = db.execute('SELECT * FROM paper_captures WHERE id=?', (bundle.event_id,)).fetchone()
                if row:
                    if row['document'] != serialized or row['class_id'] != roster['id']:
                        raise ValueError('同一采集事件的照片、名单或班级冲突')
                    return bundle.event_id
                db.execute("INSERT INTO paper_captures VALUES(?,?,?,?, 'identity_pending', ?,NULL,NULL,NULL,NULL)",
                           (bundle.event_id, roster['id'], cfg['device_id'], time.time(), serialized))
                db.execute("UPDATE paper_intents SET state='saved' WHERE id=?", (bundle.event_id,))
                db.execute("INSERT OR IGNORE INTO paper_uploads(capture_id,state,due) VALUES(?,'pending',?)", (bundle.event_id,time.time()))
                if recovery is not None:
                    db.execute('INSERT INTO paper_recovery_actions VALUES(?,?,?)',
                        (bundle.event_id,json.dumps(recovery,ensure_ascii=False),time.time()))
            if self.inflight == bundle.event_id:
                self.inflight = None
            if not background:
                self.prompt = PAPER_QUEUED
                self.hint(self.prompt)
            return bundle.event_id

    def begin_maintenance_capture(self):
        """Teacher maintenance physically triggers a shot; never a fake event."""
        with self.lock:
            if self.source_id:
                raise ValueError('教师原稿采集中')
            if self.inflight:
                raise ValueError('正在取像，请稍候')
            context = self._capture_context()
            if shutil.disk_usage(self.root).free<512*1024*1024:
                raise ValueError('本地空间不足')
            identifier=uuid.uuid4().hex
            with self.db() as db:
                db.execute("INSERT INTO paper_intents VALUES(?,?,?,'capturing')",(identifier,json.dumps(context),time.time()))
            self.inflight=identifier;self.view='capture'
            self.prompt=PAPER_CAPTURING
            self.hint(self.prompt)
            return identifier

    def save_raw_photo(self,capture_id,path,captured_at, *, notify=True):
        asset=self.spool.asset(path)
        with self.db() as db:
            if not db.execute('SELECT 1 FROM paper_intents WHERE id=?',(capture_id,)).fetchone():
                raise ValueError('原图无对应采集意图')
            document=json.dumps(dict(asset=asset,captured_at=captured_at),sort_keys=True)
            old=db.execute('SELECT document FROM raw_photos WHERE id=?',(capture_id,)).fetchone()
            if old and old[0]!=document:
                raise ValueError('原图事件冲突')
            db.execute('INSERT OR IGNORE INTO raw_photos VALUES(?,?,?)',(capture_id,document,time.time()))
        if notify:
            self.prompt=PAPER_PROCESSING
            self.hint(self.prompt)

    def enqueue_paging(self, capture_id, job):
        with self.lock:
            with self.db() as db:
                db.execute('BEGIN IMMEDIATE')
                raw = db.execute('SELECT document FROM raw_photos WHERE id=?', (capture_id,)).fetchone()
                if not raw or json.loads(raw[0])['asset']['sha256'] != job['relation']['stored']['sha256']:
                    raise ValueError('分页任务与已保存原图不符')
                changed = db.execute("UPDATE paper_intents SET state='paging' WHERE id=? AND state='capturing'",
                                     (capture_id,)).rowcount
                if not changed or self.inflight != capture_id:
                    raise ValueError('分页任务与当前拍摄不符')
                db.execute('INSERT INTO paging_jobs(id,document) VALUES(?,?)', (capture_id,json.dumps(job)))
            self.inflight = None
            self.prompt = PAPER_SAVED
            self.hint(self.prompt)


    def hold_capture(self, capture_id, reason):
        """Keep the saved original for review. Do not ask the student to reshoot."""
        with self.lock:
            with self.db() as db:
                if not db.execute('SELECT 1 FROM raw_photos WHERE id=?', (capture_id,)).fetchone():
                    raise ValueError('没有已保存原图，不能转入待处理')
                db.execute("UPDATE paper_intents SET state='pending' WHERE id=?", (capture_id,))
            if self.inflight == capture_id:
                self.inflight = None
            self.prompt = PAPER_HELD
            self.hint(self.prompt)
            return reason

    def upload_one(self,source):
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute("""SELECT u.*,p.document FROM paper_uploads u JOIN paper_captures p ON p.id=u.capture_id
 WHERE (u.state IN ('pending','retry') AND u.due<=?) OR (u.state='leased' AND u.lease_until<=?)
 ORDER BY p.created LIMIT 1""",(time.time(),time.time())).fetchone()
            if not row:return False
            token=uuid.uuid4().hex
            db.execute("UPDATE paper_uploads SET state='leased',lease_token=?,lease_until=?,attempts=attempts+1 WHERE capture_id=?",
                       (token,time.time()+90,row['capture_id']))
        try:
            document=json.loads(row['document']);manifest=dict(original=document['original'],pages=document['pages'])
            verified=self.spool.assets(manifest)
            assets=[verified[a['sha256']] for a in [document['original'],*document['pages']]]
            event = dict(id=row['capture_id'], captured_at=document['captured_at'],
                         roster_sha256=roster_digest(document['roster']))
            if document.get('manual_class_id'):
                event['manual_class_id'] = document['manual_class_id']
            if document.get('manual_pages'):
                event['manual_pages'] = document['manual_pages']
            receipt = source.upload(event, assets)
            if receipt.get('accepted') is not True or receipt.get('event_id')!=row['capture_id'] or not receipt.get('id'):
                raise ValueError('接收确认与本次事件不一致')
            with self.db() as db:
                db.execute("UPDATE paper_uploads SET state='received',backend_id=?,error=NULL,lease_token=NULL,lease_until=NULL WHERE capture_id=? AND lease_token=?",
                           (receipt['id'],row['capture_id'],token))
        except Exception as exc:
            from urllib.error import HTTPError
            rejected=isinstance(exc,HTTPError) and exc.code in (401,403,409,422)
            if rejected and exc.code in (401, 403):
                self.revoke_rosters(document.get('manual_class_id') if exc.code == 403 else None)
            with self.db() as db:
                db.execute("UPDATE paper_uploads SET state=?,due=?,error='UploadFailed',lease_token=NULL,lease_until=NULL WHERE capture_id=? AND lease_token=?",
                           ('review' if rejected else 'retry',time.time()+min(60,2**min(row['attempts']+1,6)),row['capture_id'],token))
                if rejected:db.execute("UPDATE paper_captures SET state='upload_review',error='UploadRejected' WHERE id=?",(row['capture_id'],))
            raise
        return True

    def refresh_remote_captures(self,source):
        with self.db() as db:
            rows=db.execute("""SELECT u.capture_id,u.backend_id FROM paper_uploads u JOIN paper_captures p ON p.id=u.capture_id
 WHERE u.state='received' AND p.state NOT IN ('complete','identity_review','page_review','remote_failed')""").fetchall()
        for row in rows:
            status=source.status(row['backend_id'])
            if status.get('event_id')!=row['capture_id']:
                raise ValueError('服务端事件不匹配')
            state=status['state']
            if state not in ('queued','processing','retry','complete','identity_review','page_review','failed'):
                raise ValueError('服务端事件状态无效')
            resolution=dict(number=status.get('number'),reason=status.get('reason'),pages=status.get('pages',[]))
            with self.db() as db:
                db.execute('UPDATE paper_captures SET state=?,resolution=?,error=? WHERE id=?',
                           ('remote_failed' if state=='failed' else state,json.dumps(resolution),status.get('error'),row['capture_id']))

    def resolve_paper_identity(self, capture_id, observation):
        """Bind this saved event only; never read or inherit the screen's identity."""
        observation = validate_marks(observation)
        serialized = json.dumps(observation, ensure_ascii=False, sort_keys=True)
        with self.lock:
            with self.db() as db:
                record = db.execute('SELECT * FROM paper_captures WHERE id=?', (capture_id,)).fetchone()
            if not record:
                raise ValueError('采集事件不存在')
            if record['observation'] is not None and record['observation'] != serialized:
                raise ValueError('已有身份识别证据不能改写，请新建采集事件')
            if record['state'] in ('saved', 'identity_review'):
                return json.loads(record['resolution'])
            document = json.loads(record['document'])
            resolution = resolve_identity(observation, document['roster'])
            # A captured roster snapshot fixes the mapping, but revocation/removal is
            # still checked before making a new student upload job.
            cfg = self.config()
            manual_class_id = document.get('manual_class_id')
            current = self._capture_roster(manual_class_id)
            current_students = (current or {}).get('students', [])
            if (not cfg or (manual_class_id or cfg['class_id']) != record['class_id'] or not current
                    or current['id'] != record['class_id']
                    or (resolution['state'] == 'resolved' and not any(
                        s['id'] == resolution['student_id'] and s['number'] == resolution['number']
                        for s in current_students))):
                resolution = dict(state='review', reason='roster_changed', student_id=None, number=None)
            encoded = json.dumps(resolution, ensure_ascii=False, sort_keys=True)
            with self.db() as db:
                db.execute('BEGIN IMMEDIATE')
                latest = db.execute('SELECT observation,state,resolution FROM paper_captures WHERE id=?', (capture_id,)).fetchone()
                if latest['observation'] is not None and latest['observation'] != serialized:
                    raise ValueError('已有身份识别证据不能改写，请新建采集事件')
                if latest['state'] in ('saved', 'identity_review'):
                    return json.loads(latest['resolution'])
                db.execute('UPDATE paper_captures SET observation=?,resolution=?,state=?,error=NULL WHERE id=?',
                           (serialized, encoded, 'identity_resolved' if resolution['state']=='resolved'
                            else 'identity_review', capture_id))
            if resolution['state'] != 'resolved':
                # This may be a late result for a previous book. The event list
                # shows the issue without interrupting the current capture.
                return resolution
            # Verify the durable copies before queuing. Crash after enqueue is safe:
            # retry reuses the same event, immutable student, timestamp and assets.
            self.spool.assets(dict(original=document['original'], pages=document['pages']))
            def asset_path(asset):
                return self.spool.root/'assets'/asset['sha256']
            bundle = CaptureBundle(document['provider'], capture_id, document['captured_at'],
                                   asset_path(document['original']), tuple(asset_path(p) for p in document['pages']))
            spool_id = self.spool.enqueue(bundle, 'local-development', record['class_id'], resolution['student_id'])
            with self.db() as db:
                db.execute("UPDATE paper_captures SET state='saved',spool_id=?,error=NULL WHERE id=?",
                           (spool_id, capture_id))
            return resolution

    def paper_identity_failed(self, capture_id):
        with self.db() as db:
            db.execute("UPDATE paper_captures SET error='IdentityRecognitionFailed' WHERE id=? AND state='identity_pending'",
                       (capture_id,))

    def cache_results(self, class_id, assignments):
        """Trusted data connector only. No student-facing score-write endpoint."""
        with self.lock:
            cfg = self.config()
            roster, _ = self.cached_roster()
            if not cfg or class_id != cfg['class_id']:
                raise ValueError('结果不属于本班')
            allowed_students = {s['id'] for s in roster['students']}
            ids = set()
            for assignment in assignments:
                if (not isinstance(assignment.get('id'), str) or not assignment['id'] or assignment['id'] in ids
                        or not isinstance(assignment.get('title'), str) or not assignment['title']
                        or not isinstance(assignment.get('results'), list)):
                    raise ValueError('作业结果格式无效')
                ids.add(assignment['id'])
                seen = set()
                for result in assignment['results']:
                    if (result.get('student_id') not in allowed_students or result['student_id'] in seen
                            or result.get('state') not in ('not_submitted', 'pending_upload', 'ungraded', 'grading', 'review', 'graded', 'error', 'archived')
                            or not isinstance(result.get('summary', ''), str)):
                        raise ValueError('学生结果格式或班级范围无效')
                    seen.add(result['student_id'])
            with self.db() as db:
                db.execute('INSERT OR REPLACE INTO queries VALUES(1,?,?)', (json.dumps(assignments, ensure_ascii=False), time.time()))

    def confirm(self, student_id):
        with self.lock:
            self.tick()
            if self.session or self.inflight:
                raise ValueError('上一位学生的采集尚未结束')
            if self.connected and self.clear_required:
                raise ValueError('请先清空拍摄区，确认空台后再选名')
            roster, _ = self.cached_roster()
            student = next((s for s in (roster or {}).get('students', []) if s['id'] == student_id), None)
            if not student:
                raise ValueError('学生不在本机绑定名单内')
            self.session = dict(id=uuid.uuid4().hex, student=dict(student), started=self.clock())
            self.view = 'capture'
            self.seen_occupied = self.presence == 'occupied'
            self.armed = self.seen_occupied
            self.last_activity = self.clock()
            self.hint('请放好作业本，保持平稳。')

    def reset_identity(self, target='results'):
        self.session = None
        self.clear_required = True
        self.seen_occupied = self.armed = False
        self.view = target
        self.last_activity = self.clock()

    def observe(self, state, sequence, received_at, stable=False, changed=False):
        """Trusted adapter supplies observations; UNKNOWN cancels the empty debounce."""
        with self.lock:
            now = self.clock()
            if state not in ('empty', 'occupied', 'unknown'):
                raise ValueError('未知台面状态')
            if (received_at > now or now-received_at > .5 or
                    (self.last_sequence is not None and sequence <= self.last_sequence)):
                state = 'unknown'
            else:
                self.last_sequence = sequence
                self.last_frame = received_at
            self.presence = state
            if state == 'empty':
                if self.empty_since is None:
                    self.empty_since = now
                cfg = self.config()
                if cfg and now-self.empty_since >= cfg['empty_seconds']:
                    if self.session and self.seen_occupied:
                        with self.db() as db:
                            saved = db.execute("SELECT count(*) FROM captures WHERE session_id=? AND state='saved'", (self.session['id'],)).fetchone()[0]
                        was_pending = self.inflight is not None
                        self.reset_identity()
                        self.hint('下一位，请选择姓名。' if saved or was_pending else '刚才未拍好，请重新选名再拍。')
                    self.clear_required = False
                    if not self.session and self.seen_occupied:
                        self.seen_occupied = self.armed = False
                        self.view = 'results'
            else:
                self.empty_since = None
                if state == 'occupied':
                    if self.view == 'results' and not self.session and self.config():
                        self.choose()
                    if self.session:
                        self.last_activity = now
                        if not self.seen_occupied or changed:
                            self.armed = True
                        self.seen_occupied = True
                    else:
                        self.last_activity = now
                        if not self.seen_occupied or changed:
                            self.armed = True
                        self.seen_occupied = True
                # The adapter may request capture only after its separate quality/stability gate.
            self.tick()
            return bool(state == 'occupied' and stable and self.armed and not self.inflight
                        and not self.clear_required and self.connected and self.calibrated and self.config())

    def tick(self):
        now = self.clock()
        if self.last_frame is None or now-self.last_frame > .5:
            self.presence = 'unknown'
            self.empty_since = None
        cfg = self.config()
        if cfg and not self.source_id and not self.inflight and now-self.last_activity >= cfg['idle_seconds']:
            self.reset_identity('results')

    def automatic_observation(self, presence, received_at, changed=False):
        """Display transitions only. Returning to results never disables acquisition."""
        with self.lock:
            self.last_frame = received_at
            self.presence = presence
            if self.source_id:
                return
            now = self.clock()
            if presence == 'occupied':
                if changed or self.automatic_presence == 'empty':
                    self.view = 'capture'
                    self.last_activity = now
                self.automatic_empty_since = None
            elif presence == 'empty':
                if self.automatic_empty_since is None:
                    self.automatic_empty_since = now
                if not self.inflight and now-self.automatic_empty_since >= 3:
                    self.view = 'results'
            else:
                self.automatic_empty_since = None
            self.automatic_presence = presence
            self.tick()

    def begin_capture(self):
        with self.lock:
            self.tick()
            if not (self.connected and self.calibrated and self.session and self.armed
                    and self.presence == 'occupied' and not self.inflight and not self.clear_required):
                raise ValueError('设备、身份或拍摄条件尚未就绪')
            if shutil.disk_usage(self.root).free < 512*1024*1024:
                raise ValueError('本地空间不足，请联系教师')
            cfg = self.config()
            identifier = uuid.uuid4().hex
            with self.db() as db:
                db.execute('INSERT INTO captures VALUES(?,?,?,?,?,?,\'capturing\',NULL,NULL)',
                           (identifier, self.session['student']['id'], cfg['class_id'], self.session['id'],
                            cfg['device_id'], time.time()))
            self.inflight = identifier
            self.armed = False
            return identifier

    def begin_paper_capture(self):
        """Allocate immutable class/event context before capture; student is unknown."""
        with self.lock:
            self.tick()
            if not (self.connected and self.calibrated and self.armed and self.presence == 'occupied'
                    and not self.inflight and not self.clear_required):
                raise ValueError('设备或拍摄条件尚未就绪')
            context = self._capture_context()
            if shutil.disk_usage(self.root).free < 512*1024*1024:
                raise ValueError('本地空间不足，请联系教师')
            identifier = uuid.uuid4().hex
            with self.db() as db:
                db.execute("INSERT INTO paper_intents VALUES(?,?,?,'capturing')", (identifier, json.dumps(context), time.time()))
            self.inflight = identifier
            self.armed = False
            return identifier

    def complete_capture(self, capture_id, bundle: CaptureBundle):
        with self.lock:
            with self.db() as db:
                record = db.execute('SELECT * FROM captures WHERE id=?', (capture_id,)).fetchone()
            if not record:
                raise ValueError('采集任务不存在')
            # Event identity is allocated by us, never by the currently selected student.
            fixed = CaptureBundle(bundle.provider, capture_id, bundle.captured_at, bundle.original, bundle.pages)
            spool_id = self.spool.enqueue(fixed, 'local-development', record['class_id'], record['student_id'])
            with self.db() as db:
                db.execute("UPDATE captures SET state='saved',spool_id=?,error=NULL WHERE id=?", (spool_id, capture_id))
            if self.inflight == capture_id:
                self.inflight = None
            if self.session and self.session['id'] == record['session_id']:
                self.hint('拍好了，继续请直接翻页，完成请取走作业本。')
            return spool_id

    def fail_capture(self, capture_id):
        with self.lock:
            with self.db() as db:
                db.execute("UPDATE captures SET state='failed',error='CaptureFailed' WHERE id=? AND state='capturing'", (capture_id,))
                db.execute("UPDATE paper_intents SET state='failed' WHERE id=? AND state='capturing'", (capture_id,))
                has_raw=db.execute('SELECT 1 FROM raw_photos WHERE id=?',(capture_id,)).fetchone() is not None
            if self.inflight == capture_id:
                self.inflight = None
                self.armed = False
                if not has_raw:
                    self.prompt = '请放书。'
                    self.hint('刚才未拍好，请重新放好作业本。')
                else:
                    self.prompt = PAPER_FAILED
                    self.hint(self.prompt)

    def snapshot(self):
        with self.lock:
            self.tick()
            cfg = self.config()
            roster, synced = self.cached_roster()
            with self.db() as db:
                rows = [dict(r) for r in db.execute('SELECT id,state,created,error,session_id FROM captures ORDER BY created DESC LIMIT 20')]
                paper = [dict(r) for r in db.execute('SELECT id,state,created,error,resolution FROM paper_captures ORDER BY created DESC LIMIT 20')]
                pending = [dict(r) for r in db.execute('''SELECT i.id,i.state,i.created,r.id AS raw_id FROM paper_intents i
 LEFT JOIN raw_photos r ON r.id=i.id WHERE NOT EXISTS(SELECT 1 FROM paper_captures p WHERE p.id=i.id)
 ORDER BY i.created DESC LIMIT 20''')]
                query = db.execute('SELECT document,synced FROM queries WHERE id=1').fetchone()
                blocked_batches = db.execute('SELECT count(*) FROM source_batch_books WHERE retry_after>0').fetchone()[0]
                paging_counts = dict(db.execute('''SELECT i.state,count(*) FROM raw_photos r
 JOIN paper_intents i ON i.id=r.id WHERE i.state IN ('paging','pending','interrupted','failed')
 AND NOT EXISTS (SELECT 1 FROM paper_captures p WHERE p.id=i.id) GROUP BY i.state'''))
            pending_paging = paging_counts.pop('paging',0)
            for row in paper:
                resolution = json.loads(row.pop('resolution') or '{}')
                row['number'] = resolution.get('number')
                row['reason'] = resolution.get('reason')
                row['pages'] = resolution.get('pages',[])
            for row in pending:
                raw=row.pop('raw_id')
                if raw:
                    if row['state'] in ('failed','interrupted'):row['state']='raw_processing_failed'
                    elif row['state']=='pending':row['state']='raw_pending'
                    else:row['state']='raw_saved'
                row.update(number=None,reason=None,error=None,resolution=None)
            paper=sorted(paper+pending,key=lambda r:r['created'],reverse=True)[:20]
            default_class_id = cfg['class_id'] if cfg else None
            default_assignments = json.loads(query['document']) if query else []
            boards = self.cached_boards()
            if not boards and cfg:
                boards = [dict(
                    class_id=cfg['class_id'],
                    class_name=cfg.get('class_name') or cfg['class_id'],
                    students=(roster or {}).get('students', []),
                    assignments=default_assignments,
                    updated_at=query['synced'] if query else synced,
                )]
            for b in boards:
                b['default'] = (b['class_id'] == default_class_id)
            return dict(config=cfg, view=self.view if cfg else 'setup', identity_mode='blue_stamp_number',
                        default_class_id=default_class_id, boards=boards,
                        manual_class_id=self.manual_class_id, manual_class_unavailable=self.manual_class_unavailable,
                        manual_pages=self._active_manual_pages(),
                        approved_pages=(roster or {}).get('approved_pages') or [],
                        students=(roster or {}).get('students', []), session=self.session,
                        device=dict(connected=self.connected, calibrated=self.calibrated, presence=self.presence,
                                    clear_required=self.clear_required,
                                    capture_available=self.connected and self.calibrated,
                                    message='设备预览已连接' if self.connected else '设备预览未连接，请由教师开启并校准'),
                        sync=dict(connected=self.data_connected, updated_at=synced, development=True),
                        assignments=default_assignments,
                        results_available=query is not None, results_updated_at=query['synced'] if query else None, captures=rows,
                        paper_captures=paper, prompt=self.prompt,
                        source=dict(active=bool(self.source_id), count=self.source_count(), blocked_batches=blocked_batches,
                                    workbook_id=self.source_workbook_id, workbook_name=self.source_workbook_name,
                                    message=self.source_line() if self.source_id else ''),
                        pending_paging=pending_paging, held_photos=sum(paging_counts.values()),
                        pending_upload=self.upload_count(),
                        storage={**self.storage_status,'free_bytes':shutil.disk_usage(self.root).free},
                        voice=list(self.events))

    def upload_count(self):
        with self.db() as db:
            pending=db.execute("SELECT count(*) FROM paper_uploads WHERE state!='received'").fetchone()[0]
        return pending+sum(r['state']!='delivered' for r in self.spool.status())
