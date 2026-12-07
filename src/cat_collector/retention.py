"""24-hour local retention only after authenticated, exact server asset receipts."""
import json
import re
import time
from urllib.error import HTTPError

RETENTION_SECONDS = 24 * 60 * 60


def initialize(runtime):
    with runtime.db() as db:
        db.executescript('''
CREATE TABLE IF NOT EXISTS upload_receipts(capture_id TEXT PRIMARY KEY,document TEXT NOT NULL,confirmed REAL NOT NULL);
CREATE TABLE IF NOT EXISTS local_image_expirations(capture_id TEXT PRIMARY KEY,state TEXT NOT NULL,updated REAL NOT NULL);
''')


def confirm(runtime, capture_id, status, now=None):
    with runtime.db() as db:
        row = db.execute('SELECT p.document,u.backend_id,u.state FROM paper_captures p JOIN paper_uploads u ON u.capture_id=p.id WHERE p.id=?', (capture_id,)).fetchone()
        if not row or row['state'] != 'received' or status.get('id') != row['backend_id'] or status.get('event_id') != capture_id:
            return False
        doc = json.loads(row['document'])
        expected = [dict(position=i, **asset) for i, asset in enumerate([doc['original'], *doc['pages']]) if asset]
        if len(expected) != 1 + len(doc['pages']) or status.get('assets') != expected:
            return False
        db.execute('INSERT OR IGNORE INTO upload_receipts VALUES(?,?,?)', (capture_id,json.dumps(expected),time.time() if now is None else now))
    return True


def hashes(value):
    if isinstance(value, dict):
        if re.fullmatch('[a-f0-9]{64}', str(value.get('sha256', ''))):
            yield value['sha256']
        for child in value.values():
            yield from hashes(child)
    elif isinstance(value, list):
        for child in value:
            yield from hashes(child)


def expire(runtime, now=None, confirmed_ids=None):
    now = time.time() if now is None else now
    removed = 0
    with runtime.lock:
        if runtime.inflight or runtime.source_id:
            return 0
        with runtime.db() as db:
            due = db.execute('''SELECT r.capture_id FROM upload_receipts r JOIN paper_uploads u ON u.capture_id=r.capture_id
 WHERE r.confirmed<=? AND u.state='received' AND NOT EXISTS(
 SELECT 1 FROM local_image_expirations x WHERE x.capture_id=r.capture_id AND x.state='complete')''', (now-RETENTION_SECONDS,)).fetchall()
            if confirmed_ids is not None:
                due=[row for row in due if row[0] in confirmed_ids]
            for row in due:
                db.execute("INSERT INTO local_image_expirations VALUES(?,'pending',?) ON CONFLICT(capture_id) DO UPDATE SET state='pending',updated=excluded.updated", (row[0],now))
            expired={r[0] for r in db.execute('SELECT capture_id FROM local_image_expirations')}
            candidates=set();keep=set();expired_spool=set()
            for row in db.execute('SELECT id,document,spool_id FROM paper_captures'):
                (candidates if row['id'] in expired else keep).update(hashes(json.loads(row['document'])))
                if row['id'] in expired and row['spool_id']:expired_spool.add(row['spool_id'])
            for row in db.execute('SELECT id,document FROM raw_photos'):
                (candidates if row['id'] in expired else keep).update(hashes(json.loads(row['document'])))
            for row in db.execute('SELECT document FROM source_spreads'):
                keep.update(hashes(json.loads(row[0])))
        with runtime.spool.connect() as db:
            for row in db.execute('SELECT capture_id,payload FROM capture_job'):
                if row['capture_id'] not in expired_spool:keep.update(hashes(json.loads(row['payload'])))
        if not due:
            return 0
        for row in due:
            identifier=row[0]
            if not re.fullmatch('[A-Za-z0-9_.-]{1,100}',identifier) or identifier in ('.','..'):
                raise ValueError('采集目录标识无效，停止清理')
            folder=runtime.root/'captures'/identifier
            base=(runtime.root/'captures').resolve()
            if folder.exists():
                if folder.is_symlink() or not folder.resolve().is_relative_to(base):
                    raise ValueError('采集目录越界，停止清理')
                for file in folder.rglob('*'):
                    if file.is_file() and not file.is_symlink() and file.suffix.lower() in ('.jpg','.jpeg','.png') and file.resolve().is_relative_to(folder.resolve()):
                        size=file.stat().st_size;file.unlink();removed+=size
        for digest in candidates-keep:
            file=runtime.spool.root/'assets'/digest
            if file.is_file() and not file.is_symlink():
                size=file.stat().st_size;file.unlink();removed+=size
        with runtime.db() as db:
            for row in due:
                db.execute("UPDATE local_image_expirations SET state='complete',updated=? WHERE capture_id=?",(now,row[0]))
    return removed


def maintain(runtime, source):
    with runtime.db() as db:
        rows=db.execute('''SELECT u.capture_id,u.backend_id FROM paper_uploads u WHERE u.state='received'
 AND NOT EXISTS(SELECT 1 FROM upload_receipts r WHERE r.capture_id=u.capture_id) ORDER BY u.due LIMIT 20''').fetchall()
    for row in rows:
        try:
            confirm(runtime,row['capture_id'],source.status(row['backend_id']))
        except HTTPError as exc:
            if exc.code!=404:raise
            # Missing after a backend restore: retain locally and retry, but let
            # other received events reach their own receipt check next tick.
            with runtime.db() as db:db.execute('UPDATE paper_uploads SET due=? WHERE capture_id=?',(time.time(),row['capture_id']))
    # Recheck the server at expiry too: a restored/partial backend must not cause
    # the last surviving local copy to disappear merely because yesterday's ACK exists.
    with runtime.db() as db:
        due=db.execute('''SELECT u.capture_id,u.backend_id FROM paper_uploads u JOIN upload_receipts r ON r.capture_id=u.capture_id
 WHERE u.state='received' AND r.confirmed<=? AND NOT EXISTS(
 SELECT 1 FROM local_image_expirations x WHERE x.capture_id=u.capture_id AND x.state='complete')''',(time.time()-RETENTION_SECONDS,)).fetchall()
    verified=set()
    for row in due:
        try:
            if confirm(runtime,row['capture_id'],source.status(row['backend_id'])):verified.add(row['capture_id'])
        except HTTPError as exc:
            if exc.code!=404:raise
    return expire(runtime,confirmed_ids=verified)
