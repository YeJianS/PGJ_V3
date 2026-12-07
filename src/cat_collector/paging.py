"""Process saved student spreads in capture order, independently of the camera."""
import hashlib
import json
import logging
import time

from .czur import CaptureHeld, CzurSession, cleanup_capture_scratch, sha256_file, split_capture


log = logging.getLogger(__name__)


def process_one(runtime):
    with runtime.db() as db:
        job = db.execute('''SELECT j.id,j.document,i.state FROM paging_jobs j
 JOIN paper_intents i ON i.id=j.id WHERE j.due<=? ORDER BY i.created LIMIT 1''',
                         (time.time(),)).fetchone()
    if job is None:
        return False
    identifier = job['id']
    out = runtime.root/'captures'/identifier
    if job['state'] == 'paging':
        spec = json.loads(job['document'])
        control = CzurSession(runtime.root)
        records = []

        def image_process(method, params, records):
            # Authenticate only when curved-book processing needs the SDK.
            # This connection never opens the camera or its preview stream.
            if control.ws is None:
                control.connect_control()
            return control.call(method, params, records)

        try:
            source = (out/spec['source']).resolve()
            if not source.is_relative_to((out/'runtime').resolve()):
                raise ValueError('分页来源不在本次拍摄目录')
            frame = source.read_bytes()
            relation = spec['relation']
            if (hashlib.sha256(frame).hexdigest() != relation['source']['sha256']
                    or sha256_file(out/'original.jpg') != relation['stored']['sha256']):
                raise CaptureHeld('original_hash_mismatch')
            # A previous process can stop between writing and renaming a page.
            for name in ('final_left.partial', 'final_right.partial'):
                (out/name).unlink(missing_ok=True)
            bundle = split_capture(out, identifier, spec['captured_at'], frame, source,
                                   relation, spec['mode'], image_process, records)
            runtime.stage_paper_capture(bundle, background=True)
        except Exception:
            log.exception('Background paging held for capture %s', identifier)
            with runtime.db() as db:
                db.execute("UPDATE paper_intents SET state='pending' WHERE id=? AND state='paging'",
                           (identifier,))
        finally:
            control.close()
            if records:
                (out/'paging-sdk-records.json').write_text(json.dumps(records), encoding='utf-8')
    # After a restart, committed and held events only need scratch cleanup.
    try:
        cleanup_capture_scratch(out)
    except (OSError, ValueError):
        log.exception('SDK scratch cleanup deferred for capture %s', identifier)
        with runtime.db() as db:
            db.execute('UPDATE paging_jobs SET due=? WHERE id=?', (time.time()+60, identifier))
    else:
        with runtime.db() as db:
            db.execute('DELETE FROM paging_jobs WHERE id=?', (identifier,))
    return True


def run(runtime, stop):
    while not stop.is_set():
        try:
            if not runtime.erasure_pending and process_one(runtime):
                continue
        except Exception:
            log.exception('Could not advance the paging queue')
        stop.wait(.3)
