"""Remove disposable SDK copies. The SDK may write a full-size temp before encoding."""
import hashlib
import json
from pathlib import Path


def prune_sdk_copies(folder, apply=False, discard_process=False):
    folder = Path(folder).resolve()
    result = json.loads((folder / 'result.json').read_text(encoding='utf-8'))
    if result.get('status') != 'succeeded':
        return {'files': 0, 'bytes': 0}
    keep = [folder / name for name in ('original.jpg', 'final_left.jpg', 'final_right.jpg')]
    if any(not p.is_file() or p.is_symlink() for p in keep):
        return {'files': 0, 'bytes': 0}
    # Read back the independent durable assets. Never link mutable SDK files to them.
    content = [p.read_bytes() for p in keep]
    if discard_process:
        from PIL import Image
        import io
        for raw in content:
            with Image.open(io.BytesIO(raw)) as image:
                image.load()
    hashes = {hashlib.sha256(raw).digest(): raw for raw in content}
    runtime = folder / 'runtime'
    if not runtime.is_dir() or runtime.is_symlink() or not runtime.resolve().is_relative_to(folder):
        return {'files': 0, 'bytes': 0}
    removed = {'files': 0, 'bytes': 0}
    for path in runtime.rglob('*'):
        if path.suffix.lower() not in {'.jpg', '.jpeg', '.png'} or not path.is_file() or path.is_symlink():
            continue
        if not path.resolve().is_relative_to(runtime.resolve()):
            continue
        raw = path.read_bytes()
        if not discard_process and hashes.get(hashlib.sha256(raw).digest()) != raw:
            continue
        if apply:
            # Recheck durable bytes immediately before unlinking a disposable copy.
            if any(p.read_bytes() != expected for p, expected in zip(keep, content)):
                raise ValueError('正式图片变化，停止清理SDK副本')
            if path.read_bytes() != raw:
                continue
            path.unlink()
        removed['files'] += 1
        removed['bytes'] += len(raw)
    return removed


def discard_sdk_scratch(folder):
    """Delete image files the SDK wrote under runtime/.

    Durable original.jpg and page files stay in the capture root. This runs
    after success and after failure so a full-size temp is not a second archive.
    A cleanup error must be handled by the caller; it is not a retake by itself.
    """
    folder = Path(folder).resolve()
    runtime = folder / 'runtime'
    removed = {'files': 0, 'bytes': 0}
    if not runtime.is_dir() or runtime.is_symlink() or not runtime.resolve().is_relative_to(folder):
        return removed
    for path in list(runtime.rglob('*')):
        if path.suffix.lower() not in {'.jpg', '.jpeg', '.png'} or path.is_symlink() or not path.is_file():
            continue
        if not path.resolve().is_relative_to(runtime.resolve()):
            continue
        size = path.stat().st_size
        path.unlink()
        removed['files'] += 1
        removed['bytes'] += size
    return removed
