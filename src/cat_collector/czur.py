"""ET28 Plus capture. The SDK may write a full-size temp; only encoded images are kept."""
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import ssl
import time
import threading
from urllib.parse import urlencode

from PIL import Image

from cat_images import ImagePolicyError
from cat_poc.capture import CaptureBundle

SDK_CA_FILE = 'C:/ProgramData/CZUR/sdk-open/tls/local-runtime-root-ca.crt'


def ca_cert_path(root=None):
    """The SDK root CA is not in any Windows store, so a readable copy is required.

    The installer can harden C:\\ProgramData\\CZUR\\sdk-open\\tls so that only its own
    account reads it. Prefer a copy placed in the collector data directory, then fall
    back to the SDK file, and report a readable reason instead of a bare PermissionError.
    """
    candidates = []
    if root is not None:
        for name in ('czur-root-ca.crt', 'local-runtime-root-ca.crt'):
            candidates.append(Path(root) / name)
    candidates.append(Path(SDK_CA_FILE))
    for path in candidates:
        try:
            path.read_bytes()
            return str(path)
        except OSError:
            continue
    raise ValueError('无法读取高拍仪SDK根证书（权限不足），请把该证书复制到采集端数据目录（czur-root-ca.crt 或 local-runtime-root-ca.crt），或用安装SDK的Windows账号运行采集端')


class OnlineAuthUnavailable(RuntimeError):
    """The SDK explicitly rejected capture before issuing a task."""


class OriginalTooLarge(ImagePolicyError):
    """Compression failed before any durable original was written."""


class CaptureHeld(Exception):
    """Original is durable; paging or a later hash mismatch needs review, not a retake."""
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class JpegWatch:
    """Return original bytes only after size stays put and the JPEG fully decodes."""
    def __init__(self, path, stable_seconds=.3):
        self.path = Path(path)
        self.stable_seconds = stable_seconds
        self.size = None
        self.since = None

    def poll(self, now):
        if not self.path.is_file():
            self.size = None
            self.since = None
            return None
        size = self.path.stat().st_size
        if size <= 0 or size != self.size:
            self.size = size
            self.since = now
            return None
        if self.since is None or now - self.since < self.stable_seconds:
            return None
        raw = self.path.read_bytes()
        if len(raw) != size:
            self.size = len(raw)
            self.since = now
            return None
        try:
            with Image.open(io.BytesIO(raw)) as image:
                if image.format != 'JPEG':
                    raise ValueError
                image.load()
        except Exception:
            self.since = now
            return None
        return raw


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_bytes(raw, target):
    """Write one already encoded JPEG. Oversized bytes are refused and not stored."""
    from cat_images import require_small
    require_small(raw)
    with Image.open(io.BytesIO(raw)) as image:
        if image.format != 'JPEG':
            raise ValueError
        image.load()
    temporary = target.with_suffix('.partial')
    with temporary.open('xb') as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(target)
    if target.read_bytes() != raw:
        raise ValueError('原图读回校验失败')


def original_frame_replaced(path, frame_digest):
    """True only when the SDK file differs from the raw frame that was encoded.

    A smaller saved JPEG is expected. Compare the SDK file with the raw digest,
    not with the compressed file.
    """
    return Path(path).is_file() and sha256_file(path) != frame_digest


def store_encoded_original(raw, target):
    """Encode the raw frame, then store that JPEG. The raw bytes are not written."""
    from cat_images import encode, provenance
    try:
        stored = encode(raw, force_jpeg=True, progressive_fallback=True)
    except ImagePolicyError as exc:
        raise OriginalTooLarge(str(exc)) from exc
    save_bytes(stored, target)
    return stored, provenance(raw, stored)


def provenance_document(original_relation, pages, sdk_scratch=None):
    """Relate the raw frame digest to the stored original and already-split pages."""
    original = dict(original_relation)
    source = original['source']
    width, height = source['width'], source['height']
    if source['orientation'] in (5, 6, 7, 8):
        width, height = height, width
    original['oriented_width'] = width
    original['oriented_height'] = height
    original['resized'] = (original['stored']['width'], original['stored']['height']) != (width, height)
    document = dict(
        profile=original['profile'],
        frame_sha256=original['source']['sha256'],
        coordinate_space='oriented-full-frame-before-capacity-encode',
        original=original,
        pages=pages,
    )
    if sdk_scratch is not None:
        document['sdk_scratch'] = sdk_scratch
    return document


def split_capture(out, event_id, captured_at, frame_raw, current, original_relation, mode, call, records):
    original = out/'original.jpg'
    runtime = out/'runtime'
    frame_digest = original_relation['source']['sha256']
    from .page_processing import pages_from_frame, UncertainGeometry
    def flatten():
        # The SDK temp is the full frame. The saved original may already be smaller.
        if not current.is_file() or sha256_file(current) != frame_digest:
            raise UncertainGeometry('flatten_source_missing')
        result = call('image.process', dict(input_path=str(current.resolve()),
            output_dir=str((runtime/'flattened').resolve()), page_processing='curved_book',
            color_mode='no_optimize', output_format='jpg',
            curved_book=dict(smart_paging=False, remove_finger=dict(enabled=False),
                             crop_border=dict(enabled=False), auto_complete=False)), records)
        outputs = result.get('outputs') or result.get('assets') or []
        # The installed SDK reports the single processed spread as "page".
        # Keep rejecting multiple outputs; geometry is still checked below.
        finals = [item for item in outputs if item.get('role') in ('final', 'page')]
        if len(finals) != 1:
            raise UncertainGeometry('unexpected_flattened_outputs')
        with Image.open(finals[0]['path']) as im:
            return im.convert('RGB')
    try:
        stored_pages, report = pages_from_frame(frame_raw, mode, flatten)
    except (UncertainGeometry, ImportError) as exc:
        report = dict(getattr(exc, 'report', {}))
        report.update(mode=mode, selected='held', reason=str(exc), frame_sha256=frame_digest)
        (out/'page-processing.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        raise CaptureHeld('paging_failed') from exc
    pages = []
    relations = []
    for kind, blob, info in zip(('final_left', 'final_right'), stored_pages, report['capacity']['pages']):
        target = out/(kind+'.jpg')
        save_bytes(blob, target)
        pages.append(target)
        relations.append(dict(info, role=kind))
    report['frame_sha256'] = frame_digest
    report['split_coordinate_space'] = report['capacity']['coordinate_space']
    (out/'page-processing.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    (out/'image-provenance.json').write_text(json.dumps(
        provenance_document(original_relation, relations),
        ensure_ascii=False, indent=2), encoding='utf-8')
    return CaptureBundle('czur-et28', event_id, captured_at, original, tuple(pages))


def cleanup_capture_scratch(out):
    from .storage import discard_sdk_scratch
    removed = discard_sdk_scratch(out)
    path = out/'image-provenance.json'
    if path.is_file():
        document = json.loads(path.read_text(encoding='utf-8'))
        if removed['files'] or 'sdk_scratch' not in document:
            document['sdk_scratch'] = dict(kept=False, **removed)
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding='utf-8')
            tmp.replace(path)


class CzurSession:
    """One SDK session and device connection, reused by preview and capture."""
    def __init__(self, root):
        self.root = Path(root)
        self.ws = None
        self.video = None
        self.device = None
        self.stream = None
        self.seq = 0
        self.last_emit = 0
        self.metadata = None
        self.video_lock = threading.Lock()
        self.drain_stop = None
        self.drain_thread = None
        self.preview_callback = None

    def options(self):
        return dict(ca_certs=ca_cert_path(self.root),
                    cert_reqs=ssl.CERT_REQUIRED, check_hostname=True, server_hostname='sdk-runtime.localhost')

    def call(self, method, params=None, records=None):
        started = time.monotonic()
        self.seq += 1
        request_id = str(self.seq)
        self.ws.send(json.dumps(dict(request_id=request_id, method=method, params=params or {})))
        while True:
            response = json.loads(self.ws.recv())
            if response.get('request_id', response.get('id')) != request_id:
                continue
            if records is not None and method != 'auth.create_session':
                clean = json.loads(json.dumps(response))
                clean.get('data', {}).pop('session_token', None)
                records.append(dict(method=method, response=clean,
                                    elapsed_ms=round((time.monotonic()-started)*1000, 3)))
            if response.get('code') != 0:
                if (method == 'capture.take' and response.get('code') == 1109
                        and response.get('data') == {}
                        and str(response.get('message')).lower().startswith(
                            'online auth request failed: failed to read connection')):
                    raise OnlineAuthUnavailable('SDK capture.take code=1109')
                raise RuntimeError('SDK ' + method + ' code=' + str(response.get('code')))
            return response.get('data', {})

    def connect_control(self):
        import websocket
        self.ws = websocket.create_connection('wss://127.0.0.1:18090', sslopt=self.options(), timeout=30, suppress_origin=True)
        self.call('auth.create_session', dict(token=(self.root/'czur-api-key.txt').read_text(encoding='utf-8-sig').strip()))

    def connect(self):
        import websocket
        try:
            self.connect_control()
            devices = self.call('device.list')['devices']
            if len(devices) != 1 or devices[0].get('model') != 'ET28 Plus':
                raise ValueError('需要恰好一台ET28 Plus')
            self.device = devices[0]['device_id']
            self.call('device.open', dict(device_id=self.device))
            info = self.call('video.start', dict(device_id=self.device, width=1536, height=1152, fps=30, pixel_format='mjpeg'))
            self.stream = info['stream_id']
            self.video = websocket.create_connection(
                'wss://127.0.0.1:18091?' + urlencode(dict(session_token=info['session_token'], stream_id=self.stream)),
                sslopt=self.options(), timeout=3, suppress_origin=True)
        except Exception:
            self.close()
            raise

    def recv_video(self):
        with self.video_lock:
            return self.video.recv()

    def next_frame(self):
        import websocket
        if self.video is None:
            raise RuntimeError('预览未连接')
        self.video.settimeout(3)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            try:
                value = self.recv_video()
            except websocket.WebSocketTimeoutException:
                return None
            if isinstance(value, str):
                metadata = json.loads(value)
                if metadata.get('event') == 'stream.frame_meta':
                    self.metadata = metadata.get('payload', {})
                continue
            if not isinstance(value, bytes) or not value:
                raise ValueError('预览中断')
            now = time.monotonic()
            if now - self.last_emit < .15:
                continue
            stamp = (self.metadata or {}).get('timestamp_ms')
            if isinstance(stamp, (int, float)) and abs(time.time() * 1000 - stamp) > 1500:
                return None
            with Image.open(io.BytesIO(value)) as image:
                image.draft('RGB', (768, 576))
                image.load()
                frame = image.convert('RGB')
            self.last_emit = now
            return frame, now
        return None

    def start_drain(self):
        self.drain_stop = threading.Event()

        def loop():
            stop = self.drain_stop
            while not stop.is_set():
                try:
                    if self.preview_callback is not None:
                        value = self.next_frame()
                        if value is not None:self.preview_callback(*value)
                    else:
                        self.video.settimeout(.2)
                        self.recv_video()
                except Exception:
                    if stop.is_set():
                        return
                    time.sleep(.05)

        self.drain_thread = threading.Thread(target=loop, daemon=True)
        self.drain_thread.start()

    def stop_drain(self):
        if self.drain_stop is not None:
            self.drain_stop.set()
        if self.drain_thread is not None:
            self.drain_thread.join(timeout=4)
            if self.drain_thread.is_alive():
                raise RuntimeError('Preview reader did not stop; device reconnect required')
        self.drain_thread = None
        self.drain_stop = None

    def capture_for_paging(self, event_id, on_raw, enqueue):
        return self.capture(event_id, on_raw, enqueue)

    def capture(self, event_id, on_raw, enqueue=None):
        self.stop_drain()
        self.start_drain()
        try:
            if enqueue is None:
                return self.take(event_id, on_raw)
            return self.take(event_id, on_raw, enqueue)
        finally:
            self.stop_drain()

    def take(self, event_id, on_raw, enqueue=None):
        from .dependencies import check_capture_dependencies
        check_capture_dependencies()
        out = self.root/'captures'/event_id
        records = []
        snapshot = {}
        original = None
        frame_raw = None
        frame_digest = None
        original_relation = None
        handed_off = False
        try:
            out.mkdir(parents=True, exist_ok=False)
            runtime = out/'runtime'
            from .page_processing import read_mode
            mode = read_mode(self.root)
            profile = dict(profile_version='capture.profile.v1', revision=1,
                capture=dict(page_processing='keep_original', color_mode='no_optimize'),
                output=dict(format='jpg', quality=100, target_size=3800))
            captured_at = datetime.now(timezone.utc).isoformat()
            task = self.call('capture.take', dict(device_id=self.device, profile=profile, output_dir=str(runtime.resolve()), timeout_ms=20000), records)
            watch = JpegWatch(runtime/'original.jpg')
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                snapshot = self.call('capture.get', dict(task_id=task['task_id']), records)
                if frame_raw is None:
                    raw = watch.poll(time.monotonic())
                    if raw is None:
                        asset = next((item for item in snapshot.get('assets', []) if item.get('kind') == 'original' and Path(item.get('path', '')).is_file()), None)
                        if asset:
                            raw = Path(asset['path']).read_bytes()
                            with Image.open(io.BytesIO(raw)) as image:
                                image.load()
                    if raw is not None:
                        frame_raw = raw
                        frame_digest = hashlib.sha256(raw).hexdigest()
                        original = out/'original.jpg'
                        stored, original_relation = store_encoded_original(raw, original)
                        (out/'image-provenance.json').write_text(json.dumps(
                            provenance_document(original_relation, []),
                            ensure_ascii=False, indent=2), encoding='utf-8')
                        on_raw(original, captured_at)
                if snapshot.get('status') in ('succeeded', 'failed'):
                    break
                time.sleep(.15)
            else:
                snapshot = dict(snapshot, status=snapshot.get('status') or 'timeout')
            (out/'result.json').write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding='utf-8')
            if original is None:
                raise ValueError('SDK拍摄失败，未获得可保存原图')
            asset = next((item for item in snapshot.get('assets', []) if item.get('kind') == 'original'), None)
            current = Path(asset['path']) if asset and Path(asset.get('path', '')).is_file() else runtime/'original.jpg'
            if original_frame_replaced(current, frame_digest):
                raise CaptureHeld('original_hash_mismatch')
            if snapshot.get('status') != 'succeeded':
                raise CaptureHeld('paging_failed')
            if enqueue is not None and current.is_file() and current.resolve().is_relative_to(runtime.resolve()):
                enqueue(event_id, dict(source=str(current.resolve().relative_to(out.resolve())),
                    relation=original_relation, mode=mode, captured_at=captured_at))
                handed_off = True
                return None
            return split_capture(out, event_id, captured_at, frame_raw, current, original_relation,
                                 mode, self.call, records)
        finally:
            if out is not None and out.exists():
                try:
                    (out/'sdk-records.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
                except OSError:
                    if not handed_off:
                        raise
                    import logging
                    logging.getLogger(__name__).exception('Could not save SDK diagnostics for %s', event_id)
                finally:
                    if not handed_off:
                        try:
                            cleanup_capture_scratch(out)
                        except (OSError, ValueError):
                            pass

    def close(self):
        self.stop_drain()
        if self.ws and self.stream:
            try:
                self.call('video.stop', dict(device_id=self.device, stream_id=self.stream))
            except Exception:
                pass
        if self.ws and self.device:
            try:
                self.call('device.close', dict(device_id=self.device))
            except Exception:
                pass
        if self.video:
            try:
                self.video.close()
            except Exception:
                pass
        if self.ws:
            try:
                self.ws.close()
            except Exception:
                pass
        self.ws = self.video = self.device = self.stream = None


class CzurCapture:
    """One maintenance shot. Automatic mode keeps a session instead of using this per page."""
    def __init__(self, root):
        self.root = Path(root)

    def capture_for_paging(self, event_id, on_raw, enqueue):
        return self.capture(event_id, on_raw, enqueue)

    def capture(self, event_id, on_raw, enqueue=None):
        session = CzurSession(self.root)
        session.connect()
        try:
            deadline = time.monotonic() + 35
            while time.monotonic() < deadline:
                if session.next_frame():
                    break
            else:
                raise ValueError('未接收到预览帧')
            return session.capture(event_id, on_raw, enqueue)
        finally:
            session.close()
