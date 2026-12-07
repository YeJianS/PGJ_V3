"""Teacher recovery from an immutable saved original; no camera or model calls."""
import hashlib
import json
import re

from cat_poc.capture import CaptureBundle
from .page_processing import pages_from_frame


def pending(runtime):
    with runtime.db() as db:
        rows=db.execute('''SELECT i.id,i.created,i.state,r.document FROM paper_intents i
 JOIN raw_photos r ON r.id=i.id WHERE i.state IN ('pending','failed','interrupted')
 AND NOT EXISTS(SELECT 1 FROM paper_captures p WHERE p.id=i.id) ORDER BY i.created''').fetchall()
    return [dict(id=r['id'],created=r['created'],state=r['state'],
                 original_sha256=json.loads(r['document'])['asset']['sha256']) for r in rows]


def original(runtime, identifier):
    if not re.fullmatch(r'[A-Za-z0-9_.-]{1,100}',identifier):raise ValueError('采集记录无效')
    with runtime.db() as db:
        row=db.execute('SELECT document FROM raw_photos WHERE id=?',(identifier,)).fetchone()
    if not row:raise ValueError('未找到保存的原图')
    document=json.loads(row['document']);asset=document['asset']
    if not re.fullmatch(r'[a-f0-9]{64}',asset['sha256']):raise ValueError('原图摘要无效')
    path=runtime.spool.root/'assets'/asset['sha256'];raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=asset['sha256'] or len(raw)!=asset['bytes']:
        raise ValueError('原图校验失败，不能恢复')
    return path,raw,document


def recover(runtime, identifier, expected_sha256):
    with runtime.lock:
        if runtime.inflight or runtime.source_id:raise ValueError('正在拍摄或录页，请结束后恢复')
        path,raw,doc=original(runtime,identifier)
        if doc['asset']['sha256']!=expected_sha256:raise ValueError('原图已变化，请刷新后核对')
        with runtime.db() as db:
            intent=db.execute('SELECT * FROM paper_intents WHERE id=?',(identifier,)).fetchone()
            existing=db.execute('SELECT id FROM paper_captures WHERE id=?',(identifier,)).fetchone()
        if existing:return dict(state='already_queued',message='这张原图已经进入提交队列，不重复提交')
        if not intent or intent['state'] not in ('pending','failed','interrupted'):
            raise ValueError('这张原图当前不能恢复')
        if json.loads(intent['context'])['config']['class_id']!=runtime.config()['class_id']:
            raise ValueError('原采集班级与当前班级不一致，不能转移归属')
        pages,report=pages_from_frame(raw,'flat')
        folder=runtime.root/'captures'/identifier/'saved-original-recovery-v1'
        folder.mkdir(parents=True,exist_ok=True)
        files=[]
        for i,page in enumerate(pages):
            target=folder/f'page-{i}.jpg'
            if target.exists() and target.read_bytes()!=page:raise ValueError('已有恢复文件不同，保留原记录待核查')
            if not target.exists():target.write_bytes(page)
            files.append(target)
        report.update(original_sha256=expected_sha256,source='stored-original',actor='local_authenticated_teacher',
                      new_camera_capture=False,new_model_request=False)
        bundle=CaptureBundle('saved-original-recovery',identifier,doc['captured_at'],path,tuple(files))
        runtime.stage_paper_capture(bundle,recovery=report)
        return dict(state='queued',message='原图已恢复分页并进入提交队列',pages=len(files))
