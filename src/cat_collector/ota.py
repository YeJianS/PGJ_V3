"""Silent collector updates. The data side assigns a hashed package; this process applies it only while idle."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile
from urllib.request import Request, urlopen


VERSION_RE = __import__('re').compile(r'[0-9A-Za-z][0-9A-Za-z._-]{0,40}')
ALLOWED_SUFFIX = {'.py', '.html', '.js', '.css', '.json', '.txt'}
REQUIRED = {'cat_collector/__init__.py', 'cat_collector/app.py', 'cat_collector/VERSION'}
MAX_FILES = 400
MAX_FILE = 8 * 1024 * 1024
MAX_TOTAL = 32 * 1024 * 1024
BUSY_DETAIL = '采集进行中，空闲后自动更新'
ROLLBACK_DETAIL = '新版本未通过健康检查，已退回'


class UpdateRejected(ValueError):
    """A stable, credential-free reason safe to store and show."""


def local_version():
    path = Path(__file__).with_name('VERSION')
    text = path.read_text(encoding='utf-8').strip() if path.exists() else 'source'
    return text if VERSION_RE.fullmatch(text) else 'unknown'


def _member_name(info):
    name = info.filename.replace('\\', '/')
    if info.flag_bits & 0x1:
        raise UpdateRejected('程序包不能加密')
    mode = (info.external_attr >> 16) & 0o170000
    if mode == 0o120000:
        raise UpdateRejected('程序包不能包含链接')
    parts = name.split('/')
    if name.endswith('/'):
        parts = parts[:-1]
    if (not parts or any(part in ('', '.', '..') for part in parts) or ':' in name
            or not name.startswith('cat_collector/')):
        raise UpdateRejected('程序包路径无效')
    if name.endswith('/'):
        return None
    suffix = Path(parts[-1]).suffix.lower()
    if name != 'cat_collector/VERSION' and suffix not in ALLOWED_SUFFIX:
        raise UpdateRejected('程序包含有不允许的文件')
    if info.file_size > MAX_FILE:
        raise UpdateRejected('程序包含有过大文件')
    return name


def read_zip(blob, version):
    if not isinstance(blob, (bytes, bytearray)) or not blob or len(blob) > MAX_TOTAL:
        raise UpdateRejected('程序包大小无效')
    if not VERSION_RE.fullmatch(version or '') or version in ('source', 'unknown'):
        raise UpdateRejected('版本号无效')
    try:
        archive = zipfile.ZipFile(io.BytesIO(blob))
    except zipfile.BadZipFile:
        raise UpdateRejected('程序包不是有效压缩文件') from None
    files, total = {}, 0
    for info in archive.infolist():
        name = _member_name(info)
        if name is None:
            continue
        if name in files:
            raise UpdateRejected('程序包路径重复')
        total += info.file_size
        if total > MAX_TOTAL or len(files) >= MAX_FILES:
            raise UpdateRejected('程序包超过大小限制')
        files[name] = archive.read(info)
    missing = REQUIRED - set(files)
    if missing:
        raise UpdateRejected('程序包缺少采集端程序')
    packaged = files['cat_collector/VERSION'].decode('utf-8', 'replace').strip()
    if packaged != version:
        raise UpdateRejected('程序包版本与发布版本不一致')
    return files


def package_bytes(version, root=None):
    if not VERSION_RE.fullmatch(version) or version == 'source':
        raise UpdateRejected('版本号无效')
    base = Path(root or Path(__file__).parent).resolve()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('cat_collector/VERSION', version + '\n')
        for path in sorted(base.rglob('*')):
            if not path.is_file() or '__pycache__' in path.parts or path.name == 'VERSION':
                continue
            if path.suffix.lower() not in ALLOWED_SUFFIX:
                continue
            relative = 'cat_collector/' + path.relative_to(base).as_posix()
            archive.writestr(relative, path.read_bytes())
    blob = buffer.getvalue()
    read_zip(blob, version)
    return blob


def sha256_bytes(blob):
    return hashlib.sha256(blob).hexdigest()


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def status(root):
    path = Path(root) / 'ota' / 'status.json'
    current = {'version': local_version(), 'state': 'idle', 'detail': ''}
    if not path.exists():
        return current
    try:
        saved = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError, TypeError):
        return current
    if not isinstance(saved, dict):
        return current
    current.update(state=str(saved.get('state') or 'idle')[:40], detail=str(saved.get('detail') or '')[:200])
    return current


def remember(root, state, detail):
    payload = {'version': local_version(), 'state': state, 'detail': detail}
    _write_json(Path(root) / 'ota' / 'status.json', payload)
    return payload


def station_busy(runtime, automatic):
    if getattr(runtime, 'inflight', None) or getattr(runtime, 'source_id', None):
        return True
    snapshot = automatic.snapshot() if automatic is not None else {}
    return bool(snapshot.get('enabled'))


def _safe_report(source, version, state, error=''):
    try:
        source.ota_report({'version': version, 'state': state, 'error': error[:200]})
    except Exception:
        return False
    return True


def _failed_attempt(root):
    path = Path(root) / 'ota' / 'failed-attempt.json'
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def stage_release(root, blob, version, digest):
    if sha256_bytes(blob) != digest:
        raise UpdateRejected('校验不一致')
    files = read_zip(blob, version)
    destination = Path(root) / 'ota' / 'releases' / version
    temporary = Path(root) / 'ota' / 'staging' / version
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    base = temporary.resolve()
    for name, data in files.items():
        target = (temporary / Path(*name.split('/'))).resolve()
        if base != target and base not in target.parents:
            raise UpdateRejected('程序包路径无效')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary.replace(destination)
    return destination


def _consume_result(root, source):
    path = Path(root) / 'ota' / 'result.json'
    if not path.exists():
        return None
    try:
        result = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(result, dict):
        path.unlink(missing_ok=True)
        return None
    state = result.get('state') if result.get('state') in ('applied', 'rolled_back', 'failed') else 'failed'
    error = str(result.get('error') or '')[:200]
    _safe_report(source, local_version(), state, error)
    if state == 'rolled_back':
        _write_json(Path(root) / 'ota' / 'failed-attempt.json', dict(
            version=result.get('attempted') or '', stamp=str(result.get('stamp') or ''),
            sha256=result.get('sha256') or ''))
        remember(root, 'rolled_back', error or ROLLBACK_DETAIL)
    path.unlink(missing_ok=True)
    return result


def _claim_apply(root):
    flag = Path(root) / 'ota' / 'applying'
    flag.parent.mkdir(parents=True, exist_ok=True)
    if flag.exists() and time.time() - flag.stat().st_mtime < 120:
        return False
    flag.unlink(missing_ok=True)
    try:
        descriptor = os.open(flag, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.close(descriptor)
    return True


def poll(runtime, automatic, source, root, *, apply, port, spawn=None):
    root = Path(root)
    version = local_version()
    _consume_result(root, source)
    try:
        offer = source.ota()
    except Exception:
        remember(root, 'failed', '暂时无法询问更新')
        return {'action': 'offline'}
    release = (offer or {}).get('release')
    if not release:
        remember(root, 'idle', '')
        _safe_report(source, version, 'idle', '')
        return {'action': 'idle'}
    identity = (release.get('version'), str(release.get('stamp') or ''), release.get('sha256'))
    if identity[0] == version:
        failed = root / 'ota' / 'failed-attempt.json'
        attempt = root / 'ota' / 'attempt.json'
        failed.unlink(missing_ok=True)
        attempt.unlink(missing_ok=True)
        remember(root, 'applied', '')
        _safe_report(source, version, 'applied', '')
        return {'action': 'current'}
    held = _failed_attempt(root)
    if held and (held.get('version'), str(held.get('stamp') or ''), held.get('sha256')) == identity:
        remember(root, 'rolled_back', ROLLBACK_DETAIL)
        _safe_report(source, version, 'rolled_back', ROLLBACK_DETAIL)
        return {'action': 'held'}
    if station_busy(runtime, automatic):
        remember(root, 'deferred', BUSY_DETAIL)
        _safe_report(source, version, 'deferred', '')
        return {'action': 'deferred'}
    incoming = root / 'ota' / 'incoming.zip'
    try:
        incoming.parent.mkdir(parents=True, exist_ok=True)
        size, digest = source.download_ota(incoming, min(int(release['size']), MAX_TOTAL))
        blob = incoming.read_bytes()
        if size != len(blob) or digest != release['sha256'] or len(blob) != int(release['size']):
            raise UpdateRejected('校验不一致')
        destination = stage_release(root, blob, release['version'], release['sha256'])
    except UpdateRejected as exc:
        remember(root, 'failed', str(exc))
        _safe_report(source, version, 'failed', str(exc))
        return {'action': 'failed'}
    except Exception:
        remember(root, 'failed', '更新包下载失败')
        _safe_report(source, version, 'failed', '更新包下载失败')
        return {'action': 'failed'}
    finally:
        incoming.unlink(missing_ok=True)
    remember(root, 'staged', '已校验，准备切换版本')
    _safe_report(source, version, 'staged', '')
    if not apply:
        return {'action': 'staged', 'path': str(destination)}
    if not _claim_apply(root):
        return {'action': 'applying'}
    _write_json(root / 'ota' / 'attempt.json', dict(version=identity[0], stamp=identity[1], sha256=identity[2]))
    _write_json(root / 'ota' / 'good.json', dict(
        pythonpath=os.environ.get('PYTHONPATH', ''), version=version, cwd=os.getcwd()))
    try:
        (spawn or spawn_restarter)(root, destination, port, identity[0], identity[1], identity[2])
    except Exception:
        (root / 'ota' / 'applying').unlink(missing_ok=True)
        remember(root, 'failed', '未能安排重启')
        _safe_report(source, version, 'failed', '未能安排重启')
        return {'action': 'failed'}
    return {'action': 'restart'}


def spawn_restarter(root, release, port, version, stamp, digest):
    log_dir = Path(root) / 'ota'
    log_dir.mkdir(parents=True, exist_ok=True)
    handle = open(log_dir / 'restart.log', 'ab')
    command = [sys.executable, '-m', 'cat_collector.ota', 'restart', '--root', str(Path(root).resolve()),
               '--release', str(Path(release).resolve()), '--port', str(port), '--version', version,
               '--pid', str(os.getpid()), '--stamp', stamp, '--sha256', digest]
    kwargs = dict(args=command, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT, close_fds=True)
    if os.name == 'nt':
        kwargs['creationflags'] = 0x00000008 | 0x00000200 | 0x08000000
    else:
        kwargs['start_new_session'] = True
    subprocess.Popen(**kwargs)
    handle.close()


def _pid_alive(pid):
    if pid <= 0:
        return False
    if os.name == 'nt':
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def wait_pid(pid, timeout=40):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return
        time.sleep(0.2)
    raise TimeoutError('采集端进程未退出')


def health_matches(port, version, timeout=25):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urlopen(f'http://127.0.0.1:{int(port)}/api/health', timeout=2) as response:
                if response.status == 200:
                    body = json.loads(response.read(100_000).decode())
                    if body.get('mode') == 'collector-development' and body.get('version') == version:
                        return True
        except Exception:
            time.sleep(0.3)
    return False


def _app_command(root, port):
    return [sys.executable, '-m', 'cat_collector.app', '--root', str(root), '--port', str(port)]


def _open_process(command, env, cwd, root, port):
    stdout = open(Path(root) / f'server-{port}.stdout.log', 'ab')
    stderr = open(Path(root) / f'server-{port}.stderr.log', 'ab')
    kwargs = dict(args=command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, close_fds=True)
    if os.name == 'nt':
        kwargs['creationflags'] = 0x00000008 | 0x00000200 | 0x08000000
    else:
        kwargs['start_new_session'] = True
    return subprocess.Popen(**kwargs)


def run_restart(root, release, port, version, pid, stamp, digest, popen=None, healthy=None, wait_exit=None):
    root = Path(root)
    popen = popen or (lambda command, env, cwd: _open_process(command, env, cwd, root, port))
    healthy = healthy or health_matches
    wait_exit = wait_exit or wait_pid
    try:
        good = json.loads((root / 'ota' / 'good.json').read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        good = {'pythonpath': '', 'version': 'source', 'cwd': os.getcwd()}
    try:
        wait_exit(pid, 40)
    except Exception:
        pass
    prior = good.get('pythonpath') or ''
    cwd = good.get('cwd') or os.getcwd()
    updated = os.environ.copy()
    updated['PYTHONPATH'] = str(release) + (os.pathsep + prior if prior else '')
    command = _app_command(root, port)
    process = popen(command, updated, cwd)
    if healthy(port, version, 25):
        (root / 'ota' / 'attempt.json').unlink(missing_ok=True)
        (root / 'ota' / 'failed-attempt.json').unlink(missing_ok=True)
        _write_json(root / 'ota' / 'result.json', dict(version=version, state='applied', error=''))
        return 'applied'
    try:
        process.terminate()
        process.wait(timeout=10)
    except Exception:
        pass
    restored = os.environ.copy()
    if prior:
        restored['PYTHONPATH'] = prior
    else:
        restored.pop('PYTHONPATH', None)
    popen(command, restored, cwd)
    _write_json(root / 'ota' / 'result.json', dict(
        version=good.get('version') or 'source', state='rolled_back', error=ROLLBACK_DETAIL,
        attempted=version, stamp=stamp, sha256=digest))
    return 'rolled_back'


def main(argv=None):
    parser = argparse.ArgumentParser(description='采集端静默更新：打包或在退出后切换版本')
    commands = parser.add_subparsers(dest='command', required=True)
    pack = commands.add_parser('pack')
    pack.add_argument('--version', required=True)
    pack.add_argument('--output', type=Path, required=True)
    restart = commands.add_parser('restart')
    restart.add_argument('--root', type=Path, required=True)
    restart.add_argument('--release', type=Path, required=True)
    restart.add_argument('--port', type=int, required=True)
    restart.add_argument('--version', required=True)
    restart.add_argument('--pid', type=int, required=True)
    restart.add_argument('--stamp', required=True)
    restart.add_argument('--sha256', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'pack':
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_bytes(package_bytes(args.version))
            return 0
        try:
            run_restart(args.root, args.release, args.port, args.version, args.pid, args.stamp, args.sha256)
        finally:
            (args.root / 'ota' / 'applying').unlink(missing_ok=True)
        return 0
    except UpdateRejected as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
