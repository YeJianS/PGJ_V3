"""Versioned local empty-table baseline; only explicit calibration writes it."""
import base64
import hashlib
import json
import os
import uuid
from PIL import Image


def settings(detector):
    return dict(roi=list(detector.roi), difference=detector.difference,
                empty_fraction=detector.empty_fraction, occupied_fraction=detector.occupied_fraction)


def save(path, detector):
    raw = detector.baseline.convert('RGB').tobytes()
    value = dict(version=1, settings=settings(detector), source_shape=list(detector.source_shape),
                 pixels=base64.b64encode(raw).decode('ascii'), sha256=hashlib.sha256(raw).hexdigest())
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.partial')
    try:
        with temporary.open('x', encoding='utf-8') as stream:
            json.dump(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load(path, detector):
    try:
        if not path.exists():return False, '首次使用，请校准空台'
        if path.stat().st_size > 100_000:raise ValueError()
        value = json.loads(path.read_text(encoding='utf-8'))
        if value['version'] != 1 or value['settings'] != settings(detector):raise ValueError()
        shape = value['source_shape']
        if not isinstance(shape,list) or len(shape)!=2 or any(type(n) is not int or not 1<=n<=20000 for n in shape):raise ValueError()
        raw = base64.b64decode(value['pixels'], validate=True)
        if len(raw) != 160*120*3 or hashlib.sha256(raw).hexdigest() != value['sha256']:raise ValueError()
        detector.baseline = Image.frombytes('RGB', (160,120), raw)
        detector.source_shape = tuple(shape)
        detector.last_seq = detector.last_received = None
        return True, '已加载上次空台校准'
    except (OSError, ValueError, KeyError, TypeError):
        return False, '保存的空台基准不可用，请重新校准'
