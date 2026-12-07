"""Page-scoped local copy cleanup, invoked only by an authenticated device command."""
import hashlib
import json
from pathlib import Path
import sqlite3
from contextlib import contextmanager


@contextmanager
def database(path):
    connection=sqlite3.connect(path,timeout=5);connection.row_factory=sqlite3.Row
    try:
        with connection:yield connection
    finally:connection.close()


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
    return h.hexdigest()


def safe_file(path, root):
    path=path.resolve();root=root.resolve()
    if path==root or not path.is_relative_to(root):raise ValueError('清理文件超出登记目录')
    return path


def hashes_in(value):
    if isinstance(value,dict):
        if isinstance(value.get('sha256'),str):yield value['sha256']
        for child in value.values():yield from hashes_in(child)
    elif isinstance(value,list):
        for child in value:yield from hashes_in(child)


def database_hashes(db):
    known={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    result=set()
    for table,column in [('paper_captures','document'),('raw_photos','document'),('source_spreads','document'),('capture_job','payload')]:
        if table in known:
            for row in db.execute('SELECT '+column+' FROM '+table):result.update(hashes_in(json.loads(row[0])))
    return result


def clean_collector_database(db, job):
    known={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    targets={t['event_id']:t for t in job['targets']}
    if 'paper_captures' in known:
        for event,target in targets.items():
            row=db.execute('SELECT document,resolution FROM paper_captures WHERE id=?',(event,)).fetchone()
            if not row:continue
            doc=json.loads(row[0]);doc['original']=None
            for position in target['positions']:
                if position<len(doc.get('pages',[])):doc['pages'][position]=None
            doc['erased_positions']=sorted(set(doc.get('erased_positions',[]))|set(target['positions']))
            resolution=json.loads(row['resolution'] or '{}')
            for page in resolution.get('pages',[]):
                if page.get('position') in target['positions']:page.update(state='deleted',submission_id=None,error=None)
            db.execute("UPDATE paper_captures SET document=?,resolution=?,state='complete',error=NULL WHERE id=?",(json.dumps(doc),json.dumps(resolution),event))
            if 'raw_photos' in known:db.execute('DELETE FROM raw_photos WHERE id=?',(event,))
            if 'paper_uploads' in known:db.execute("UPDATE paper_uploads SET state='received',backend_id=?,lease_token=NULL,lease_until=NULL,error=NULL WHERE capture_id=?",(target['backend_id'],event))
            if 'paper_intents' in known:db.execute("UPDATE paper_intents SET state='purged' WHERE id=?",(event,))
            if 'captures' in known:db.execute("UPDATE captures SET state='erased',error=NULL WHERE id=?",(event,))
    if 'capture_job' in known:
        for row in db.execute('SELECT capture_id,payload FROM capture_job').fetchall():
            doc=json.loads(row['payload']);target=targets.get(doc.get('event_id'))
            if not target:continue
            doc['original']=None
            for position in target['positions']:
                if position<len(doc.get('pages',[])):doc['pages'][position]=None
            db.execute("UPDATE capture_job SET payload=?,state='delivered',lease_token=NULL,lease_until=NULL,last_error=NULL WHERE capture_id=?",(json.dumps(doc),row['capture_id']))
    if 'queries' in known:
        row=db.execute('SELECT document FROM queries WHERE id=1').fetchone()
        if row:
            assignments=json.loads(row[0]);scope=job['scope'];key=scope['resource_id']+':p'+str(scope['page'])
            for a in assignments:
                if a['id']==key:
                    a['results']=[r for r in a['results'] if not (r['student_id'] in scope['student_ids'] and
                        ((r.get('created') or 0)<=scope['cutoff'] or r.get('submission_id') in job.get('submission_ids',[])))]
            db.execute('UPDATE queries SET document=? WHERE id=1',(json.dumps(assignments),))


def clean_files(roots, job, bad_hashes, keep_hashes):
    ids=set(job.get('submission_ids',[]))|{t['backend_id'] for t in job['targets']}|{t['event_id'] for t in job['targets']}
    def redacted(value):
        if isinstance(value,dict):
            if any(value.get(k) in ids for k in ('id','submission_id','capture_id','event_id') if isinstance(value.get(k),str)):return None
            if value.get('sha256') in bad_hashes and value.get('sha256') not in keep_hashes:return None
            return {k:redacted(v) for k,v in value.items() if not (isinstance(v,str) and v in ids)}
        if isinstance(value,list):return [r for v in value if (r:=redacted(v)) is not None]
        return value
    for root in roots:
        root=Path(root).resolve()
        if not root.exists():continue
        registered=set()
        for index in root.rglob('asset-index.json'):
            index=safe_file(index,root);entries=json.loads(index.read_text(encoding='utf-8'));remaining=[]
            for entry in entries:
                if entry.get('submission_id') in ids or entry.get('event_id') in ids:
                    registered.add(safe_file(index.parent/entry['file'],root))
                else:remaining.append(entry)
            index.write_text(json.dumps(remaining,ensure_ascii=False),encoding='utf-8')
        for path in list(root.rglob('*')):
            if not path.is_file() or path.is_symlink():continue
            path=safe_file(path,root)
            if any(part in ('backups','record-deletions') for part in path.relative_to(root).parts):continue
            suffix=path.suffix.lower()
            if suffix in ('.sqlite3','.sqlite','.db','.log','.wav') or path.name.endswith(('-wal','-shm')):continue
            if any(s in path.name.lower() for s in ('key','bootstrap','connection','service','asset-index')):continue
            linked=any(identifier in str(path.relative_to(root)) for identifier in ids)
            image=suffix in ('.jpg','.jpeg','.png','.webp','.bmp') or (len(path.name)==64 and not suffix)
            if image:
                sha=digest(path)
                if sha not in keep_hashes and (sha in bad_hashes or linked or path in registered):path.unlink()
            elif suffix=='.json':
                if linked:path.unlink();continue
                text=path.read_text(encoding='utf-8')
                if any(identifier in text for identifier in ids):
                    value=redacted(json.loads(text))
                    path.write_text(json.dumps(value,ensure_ascii=False),encoding='utf-8')


def apply(runtime, job):
    """Returns only after live storage, spool, SDK copies and known local backups are clear."""
    with runtime.lock:
        journal=runtime.root/'record-deletions';journal.mkdir(exist_ok=True)
        identifier=job['id']
        if len(identifier)!=32 or any(c not in '0123456789abcdef' for c in identifier):raise ValueError('清理任务标识无效')
        path=journal/(identifier+'.json');temporary=path.with_suffix('.tmp')
        temporary.write_text(json.dumps(job,ensure_ascii=False),encoding='utf-8');temporary.replace(path)
        if runtime.inflight and any(t['event_id']==runtime.inflight for t in job['targets']):raise ValueError('仍在保存采集照片')
        with runtime.db() as db:clean_collector_database(db,job)
        with runtime.spool.connect() as db:clean_collector_database(db,job)
        keep=set()
        for path in (runtime.root/'backups').glob('*.sqlite3'):
            with database(path) as db:
                clean_collector_database(db,job);keep.update(database_hashes(db))
        with runtime.db() as db:
            for name in ('paper_captures','raw_photos','source_spreads'):
                for row in db.execute('SELECT document FROM '+name):keep.update(hashes_in(json.loads(row[0])))
        with runtime.spool.connect() as db:
            for row in db.execute('SELECT payload FROM capture_job'):keep.update(hashes_in(json.loads(row[0])))
        clean_files([runtime.root],job,set(job['hashes'])|{h for t in job['targets'] for h in t['hashes']},keep)


def replay(runtime):
    for path in (runtime.root/'record-deletions').glob('*.json'):
        apply(runtime,json.loads(path.read_text(encoding='utf-8')))
