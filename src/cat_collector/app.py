"""Loopback-only collector application. Data-side bridge is explicitly development-only."""
import argparse
import asyncio
from contextlib import asynccontextmanager
import hmac
import json
from pathlib import Path
import secrets
import re
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request as URLRequest
from urllib.parse import urlsplit
from urllib.request import build_opener, ProxyHandler, HTTPRedirectHandler

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .runtime import Collector
from .connection import CaptureSource
from .automatic import AutomaticCapture, FramingPreview

STATIC = Path(__file__).parent/'static'


class PageProcessingMode(BaseModel):
    model_config = ConfigDict(extra='forbid')
    mode: str = Field(pattern=r'^(auto|flat|curved)$')


class SourceStart(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    workbook_id: str = Field(min_length=1)


class RecoverPhoto(BaseModel):
    model_config = ConfigDict(extra='forbid')
    original_sha256: str = Field(pattern=r'^[a-f0-9]{64}$')


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class DevelopmentSource:
    """Only the local existing backend; remote deployment requires real device auth first."""
    def __init__(self, url):
        parsed = urlsplit(url)
        if (parsed.scheme != 'http' or parsed.hostname not in ('127.0.0.1', 'localhost')
                or parsed.username or parsed.password or parsed.path not in ('', '/') or parsed.query or parsed.fragment):
            raise ValueError('当前开发桥接仅支持本机HTTP数据端，远程接入须先实现设备认证')
        self.url = url.rstrip('/')

    def read(self, path):
        opener = build_opener(ProxyHandler({}), NoRedirect())
        with opener.open(self.url+path, timeout=3) as response:
            content = response.read(2_000_001)
        if len(content) > 2_000_000:
            raise ValueError('数据端响应过大')
        return json.loads(content)

    def classes(self):
        rows = self.read('/api/students')
        if not isinstance(rows, list):
            raise ValueError('名单格式无效')
        identifiers = set()
        for classroom in rows:
            if (not isinstance(classroom.get('id'), str) or not classroom['id']
                    or not isinstance(classroom.get('name'), str) or not classroom['name']
                    or not isinstance(classroom.get('students'), list)):
                raise ValueError('班级格式无效')
            if classroom['id'] in identifiers:
                raise ValueError('班级ID重复')
            identifiers.add(classroom['id'])
            students = set()
            for student in classroom['students']:
                if not all(isinstance(student.get(k), str) and student[k] for k in ('id', 'number', 'name')):
                    raise ValueError('学生格式无效')
                if student['id'] in students:
                    raise ValueError('学生ID重复')
                students.add(student['id'])
        return rows


class FeedbackSource(DevelopmentSource):
    """Local read-only scoped credential; remote deployment/HTTPS stays separate."""
    def __init__(self, url, token):
        super().__init__(url)
        if not re.fullmatch(r'[A-Za-z0-9_-]{40,100}', token):
            raise ValueError('只读设备凭证格式无效')
        self.token = token

    def read(self, path):
        if path == '/api/students':
            path = '/api/device/roster'
        if path not in ('/api/device/roster', '/api/device/feedback'):
            raise ValueError('只读反馈连接不允许此操作')
        opener = build_opener(ProxyHandler({}), NoRedirect())
        request = URLRequest(self.url+path, headers={'Authorization': 'Bearer '+self.token})
        with opener.open(request, timeout=5) as response:
            content = response.read(2_000_001)
        if len(content) > 2_000_000:
            raise ValueError('数据端响应过大')
        return json.loads(content)

    def feedback(self):
        return self.read('/api/device/feedback')


class FeedbackConnection(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    url: str = Field(min_length=1, max_length=200)
    token: str = Field(min_length=40, max_length=100)


class CaptureConnection(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    url: str = Field(min_length=1, max_length=200)
    token: str = Field(min_length=40, max_length=100)


class Selection(BaseModel):
    model_config = ConfigDict(extra='forbid')
    student_id: str = Field(min_length=1, max_length=100)


class Binding(BaseModel):
    model_config = ConfigDict(extra='forbid')
    class_id: str = Field(min_length=1, max_length=100)


class CaptureClass(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    manual_class_id: str | None = Field(min_length=1, max_length=100)


class CapturePages(BaseModel):
    model_config = ConfigDict(extra='forbid')
    manual_pages: list[int] | None = None


class TeacherLogin(BaseModel):
    password: str = Field(max_length=100)


def create_app(root='data/collector', source=None, background_sync=True, capture_factory=None, preview_factory=None,
               ota_apply=False, listen_port=8768, maintenance_password=None):
    import os
    revision = os.environ.get("PGJ_COLLECTOR_REVISION")
    runtime = Collector(root)
    maintenance_password = maintenance_password or runtime.maintenance_key
    teacher_sessions = {}
    login_attempts = []

    def teacher_authenticated(request):
        return teacher_sessions.get(request.cookies.get('cat_teacher', ''), 0) > time.monotonic()
    automatic = AutomaticCapture(runtime,capture_factory,preview_factory)
    framing = FramingPreview(automatic)
    from .source_entry import SourceEntry, SOURCE_PATHS
    source_entry = SourceEntry(automatic, framing)
    connection_file = runtime.root/'feedback-connection.json'
    if source is None and connection_file.exists():
        try:
            connection = json.loads(connection_file.read_text(encoding='utf-8'))
            source = FeedbackSource(connection['url'], connection['token'])
        except (ValueError, KeyError, OSError):
            pass
    source = source or DevelopmentSource('http://127.0.0.1:8766')
    source_lock = threading.RLock()
    csrf = secrets.token_urlsafe(32)
    capture_connection_file=runtime.root/'capture-connection.json'
    capture_connection_stamp=None

    def reload_capture_connection():
        nonlocal source,capture_connection_stamp
        if not capture_connection_file.exists():return
        stamp=capture_connection_file.stat().st_mtime_ns
        if stamp==capture_connection_stamp:return
        document=json.loads(capture_connection_file.read_text(encoding='utf-8'))
        candidate=CaptureSource(document['url'], document.get('token') or None)
        try:
            classrooms=candidate.classes()
        except HTTPError as exc:
            if exc.code in (401, 403):
                runtime.revoke_rosters()
            raise
        if len(classrooms)!=1 or classrooms[0]['id']!=document['class_id']:
            raise ValueError('采集连接班级不一致')
        runtime.bind(classrooms[0]);source=candidate;capture_connection_stamp=stamp

    def sync():
        with source_lock:
            try:reload_capture_connection()
            except Exception:
                runtime.data_connected=False
                return
            cfg = runtime.config()
            if not cfg:
                return
            try:
                classroom = next(c for c in source.classes() if c['id'] == cfg['class_id'])
                runtime.cache(classroom)
                if hasattr(source, 'feedback'):
                    from .erasure import replay
                    if runtime.erasure_pending:
                        replay(runtime);runtime.erasure_pending=False
                    if isinstance(source,CaptureSource):
                        from .erasure import apply
                        for command in source.cleanup():
                            apply(runtime,command);source.acknowledge_cleanup(command['id'])
                    feedback = source.feedback()
                    runtime.cache_results(feedback['class_id'], feedback['assignments'])
                    existing_boards = {b['class_id']: b.get('assignments', []) for b in runtime.cached_boards()}
                    # Failed multi-class refreshes must preserve the last authorized
                    # cache. Only a successful refresh can remove a class.
                    all_rosters = [classroom] if isinstance(source, FeedbackSource) else source.classes(all_classes=True)
                    if not isinstance(all_rosters, list) or not all_rosters:
                        raise ValueError('班级列表无效')
                    ordered = [c for c in all_rosters if c.get('id') == cfg['class_id']]
                    if not ordered:
                        ordered = [classroom]
                    ordered += [c for c in all_rosters if c.get('id') != cfg['class_id']]
                    boards = []
                    for c in ordered:
                        cid = c['id']
                        if cid == cfg['class_id']:
                            assignments = feedback.get('assignments', [])
                        else:
                            try:
                                other_fb = source.feedback(class_id=cid)
                                assignments = other_fb.get('assignments', [])
                            except HTTPError as exc:
                                if exc.code == 401:
                                    raise
                                if exc.code == 403:
                                    continue
                                assignments = existing_boards.get(cid, [])
                            except Exception:
                                assignments = existing_boards.get(cid, [])
                        boards.append(dict(
                            class_id=cid,
                            name=c.get('name') or cid,
                            students=c.get('students') or [],
                            assignments=assignments,
                        ))
                    runtime.cache_boards(boards)
            except HTTPError as exc:
                runtime.data_connected = False
                if exc.code in (401, 403):
                    # Explicit revocation differs from a transient network outage.
                    runtime.revoke_rosters()
            except Exception:
                # Keep last successful cache; do not expose response bodies or credentials.
                runtime.data_connected = False

    @asynccontextmanager
    async def lifespan(app):
        preview_start_attempted = False

        def start_preview_once():
            nonlocal preview_start_attempted
            if preview_start_attempted:
                return
            with framing.lock, automatic.lock:
                if automatic.thread and automatic.thread.is_alive():
                    preview_start_attempted = True
                    return
                if framing.held or (framing.thread and framing.thread.is_alive()):
                    return
                roster, _ = runtime.cached_roster()
                if not runtime.config() or not (roster or {}).get('students') or runtime.source_id:
                    return
                preview_start_attempted = True
                try:
                    automatic.start()
                except Exception:
                    automatic.update('error', '启动预览未成功，请教师检查设备后重新连接', enabled=False)

        async def refresh():
            while True:
                await asyncio.to_thread(start_preview_once)
                await asyncio.to_thread(sync)
                await asyncio.to_thread(start_preview_once)
                with source_lock:current=source
                if isinstance(current,CaptureSource):
                    try:
                        response=await asyncio.to_thread(current.updates,app.state.capture_revision)
                        app.state.capture_revision=response['revision']
                        source_entry.receive(current, response.get('source_entry'))
                        if response.get('source_entry'):
                            await asyncio.sleep(.5)
                    except Exception:
                        await asyncio.sleep(2)
                else:await asyncio.sleep(1 if not runtime.config() or capture_connection_file.exists() else 30)
        async def upload():
            last_retention = 0
            while True:
                def tick_upload():
                    nonlocal last_retention
                    with source_lock:
                        reload_capture_connection();current=source
                    if isinstance(current,CaptureSource):
                        runtime.upload_one(current)
                        runtime.upload_source(current)
                        runtime.refresh_remote_captures(current)
                        import time
                        if time.monotonic()-last_retention>=60:
                            from .retention import maintain
                            try:
                                freed=maintain(runtime,current)
                                runtime.storage_status['freed_bytes']+=freed
                                runtime.storage_status['message']='上传确认后保留24小时；到期自动清理'
                            except Exception:
                                runtime.storage_status['message']='图片核验或清理未完成，已保留本地图片'
                            last_retention=time.monotonic()
                try:await asyncio.to_thread(tick_upload)
                except Exception:runtime.data_connected=False
                await asyncio.sleep(.5)
        async def ota():
            from .ota import poll
            await asyncio.sleep(3)
            while True:
                def once():
                    with source_lock:
                        try:
                            reload_capture_connection()
                        except Exception:
                            pass
                        current = source
                    if not isinstance(current, CaptureSource):
                        return None
                    action = poll(runtime, automatic, current, runtime.root, apply=ota_apply, port=listen_port)
                    if action and action.get('action') == 'restart':
                        import os
                        os._exit(0)
                try:
                    await asyncio.to_thread(once)
                except Exception:
                    pass
                await asyncio.sleep(20)
        from . import paging
        paging_stop = threading.Event()
        pager = threading.Thread(target=paging.run, args=(runtime, paging_stop), name='student-paging', daemon=True)
        pager.start()
        task = asyncio.create_task(refresh()) if background_sync else None
        upload_task=asyncio.create_task(upload()) if background_sync else None
        ota_task=asyncio.create_task(ota()) if background_sync and ota_apply else None
        try:
            yield
        finally:
            if automatic.thread and automatic.thread.is_alive():
                automatic.stop()
                await asyncio.to_thread(automatic.thread.join,130)
            paging_stop.set()
            await asyncio.to_thread(pager.join)
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            if upload_task:
                upload_task.cancel()
                try:await upload_task
                except asyncio.CancelledError:pass
            if ota_task:
                ota_task.cancel()
                try:await ota_task
                except asyncio.CancelledError:pass

    app = FastAPI(title='CAT 采集端', lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.collector = runtime
    app.state.automatic = automatic
    app.state.framing = framing
    app.state.source_entry = source_entry
    app.state.capture_revision=0
    app.state.sync_feedback = sync
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=['127.0.0.1', 'localhost', 'testserver'])

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        return JSONResponse({'detail': [{k: e[k] for k in ('loc', 'msg', 'type')}
                                        for e in exc.errors()]}, status_code=422)

    @app.middleware('http')
    async def guard(request: Request, call_next):
        expected_origin = f'{request.url.scheme}://{request.headers.get("host", "")}'
        origin = request.headers.get('origin')
        if request.method not in ('GET', 'HEAD', 'OPTIONS'):
            if request.headers.get('x-cat-csrf') != csrf or (origin and origin != expected_origin):
                return JSONResponse({'detail': '本地会话或来源校验失败'}, status_code=403)
        if request.url.path.startswith('/api/maintenance/'):
            source_allowed = request.url.path in SOURCE_PATHS and source_entry.authenticated(request)
            if not source_allowed and not teacher_authenticated(request) and not hmac.compare_digest(request.headers.get('x-cat-maintenance', '').encode(), maintenance_password.encode()):
                return JSONResponse({'detail': '需要教师维护码'}, status_code=403)
        response = await call_next(request)
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['Content-Security-Policy'] = (
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' blob:; media-src 'self'; connect-src 'self'; frame-ancestors 'none'")
        return response

    @app.get('/', response_class=HTMLResponse)
    def index():
        return (STATIC/'index.html').read_text(encoding='utf-8')

    @app.get('/maintenance', response_class=HTMLResponse)
    def maintenance(request: Request):
        full_access = teacher_authenticated(request)
        if not full_access and not source_entry.authenticated(request):
            return RedirectResponse('/?teacher=1', status_code=303)
        with automatic.lock:automatic.teacher_mode=True
        source_entry.opened(request)
        html = (STATIC/'maintenance.html').read_text(encoding='utf-8')
        return html.replace('<main>', '<main data-source-only="true">', 1) if not full_access else html

    @app.post('/api/teacher/source-entry')
    def enter_source():
        with source_lock: current = source
        return source_entry.enter(current)

    @app.post('/api/teacher/login')
    def teacher_login(body: TeacherLogin):
        now = time.monotonic()
        login_attempts[:] = [at for at in login_attempts if now-at < 60]
        if len(login_attempts) >= 10:
            raise HTTPException(429, '尝试过于频繁，请一分钟后重试')
        if not hmac.compare_digest(body.password.encode(), maintenance_password.encode()):
            login_attempts.append(now)
            raise HTTPException(403, '密码不正确')
        for token, expiry in list(teacher_sessions.items()):
            if expiry <= now:
                teacher_sessions.pop(token, None)
        token = secrets.token_urlsafe(32)
        with automatic.lock:automatic.teacher_mode=True
        teacher_sessions[token] = now + 3600
        response = JSONResponse({'ok': True})
        response.set_cookie('cat_teacher', token, httponly=True, samesite='strict', max_age=3600)
        return response

    @app.post('/api/teacher/logout')
    def teacher_logout(request: Request):
        teacher_sessions.pop(request.cookies.get('cat_teacher', ''), None)
        response = JSONResponse({'ok': True})
        response.delete_cookie('cat_teacher')
        source_entry.logout(request, response)
        return response

    @app.get('/assets/results-grid.{kind}')
    def result_grid_asset(kind: str):
        if kind not in ('js','css'):raise HTTPException(404,'资源不存在')
        return FileResponse(STATIC/('results-grid.'+kind),media_type='text/javascript' if kind=='js' else 'text/css')

    @app.get('/api/health')
    def health():
        from .ota import local_version, status as ota_status
        return dict(status='ok', mode='collector-development', device_adapter='connected' if runtime.connected else 'not-connected',
                    version=revision or local_version(), ota=ota_status(runtime.root))

    @app.get('/api/session')
    def session():
        return dict(csrf=csrf)

    @app.get('/api/state')
    def state():
        from .ota import status as ota_status
        return {**runtime.snapshot(),'automatic':automatic.snapshot(),'source_operation':automatic.source_control_snapshot(),'ota':ota_status(runtime.root),
                'source_entry_available':source_entry.available()}

    @app.get('/assets/scans.js')
    def scan_script():
        return FileResponse(STATIC/'scans.js',media_type='text/javascript')

    @app.get('/api/scans/{identifier}')
    def scan(identifier:str):
        if not re.fullmatch('[A-Za-z0-9_-]{1,80}',identifier):raise HTTPException(404,'扫描记录不存在')
        with source_lock:current=source
        if not isinstance(current,CaptureSource):raise HTTPException(503,'请连接数据端后查看扫描图')
        try:return JSONResponse(current.scan(identifier),headers={'Cache-Control':'no-store'})
        except HTTPError as exc:raise HTTPException(404 if exc.code==404 else 503,'扫描图不可用，请检查连接或联系教师') from None
        except Exception:raise HTTPException(503,'扫描图暂时无法读取，请检查数据端连接') from None

    @app.get('/api/scans/{identifier}/photo')
    def scan_photo(identifier:str):
        if not re.fullmatch('[A-Za-z0-9_-]{1,80}',identifier):raise HTTPException(404,'扫描记录不存在')
        with source_lock:current=source
        if not isinstance(current,CaptureSource):raise HTTPException(503,'请连接数据端后查看扫描图')
        try:
            data,media=current.scan_photo(identifier)
            return Response(data,media_type=media,headers={'Cache-Control':'no-store','X-Content-Type-Options':'nosniff'})
        except Exception:raise HTTPException(503,'扫描图暂时无法读取，请检查数据端连接') from None

    @app.get('/api/maintenance/page-processing')
    def page_processing_mode():
        from .page_processing import read_mode
        return dict(mode=read_mode(runtime.root))

    @app.post('/api/maintenance/page-processing')
    def set_page_processing_mode(body: PageProcessingMode):
        with automatic.lock, runtime.lock:
            if runtime.inflight or runtime.source_id or automatic.snapshot().get('enabled'):
                raise HTTPException(409, '请先停止自动采集并完成原稿采集，再切换处理模式')
            path = runtime.root/'page-processing.json'
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(dict(mode=body.mode)), encoding='utf-8')
            temporary.replace(path)
        return dict(mode=body.mode)

    @app.post('/api/maintenance/automatic/start')
    def start_automatic():
        if automatic.source_control_snapshot()['state']=='pending':
            raise HTTPException(409, '正在切换原稿采集，请稍候')
        try:automatic.start()
        except ValueError as exc:raise HTTPException(409,str(exc))
        return automatic.snapshot()

    @app.post('/api/maintenance/automatic/calibrate')
    def calibrate_automatic():
        try:automatic.calibrate()
        except ValueError as exc:raise HTTPException(409,str(exc))
        return automatic.snapshot()

    @app.post('/api/maintenance/automatic/stop')
    def stop_automatic():
        automatic.stop()
        return automatic.snapshot()

    @app.get('/api/maintenance/source/workbooks')
    def source_workbooks():
        # Roster sync holds source_lock across multiple network calls. Snapshot the
        # client and reject a connection switch instead of queuing a late start.
        current = source
        if not isinstance(current, CaptureSource):
            raise HTTPException(503, '请先连接采集设备与数据端')
        try:
            books = current.source_workbooks()
            options = [{'id': b['id'], 'name': b['name']} for b in books if b['id'] and b['name']]
        except Exception:
            raise HTTPException(503, '无法获取作业本，请检查数据端连接后刷新列表') from None
        if current is not source:
            raise HTTPException(409, '数据端连接已切换，请刷新列表后重新选择')
        return {'workbooks': options}

    @app.post('/api/maintenance/source/start', status_code=202)
    def start_source(body: SourceStart):
        started = time.monotonic()
        books = source_workbooks()['workbooks']
        if time.monotonic() - started > 8:
            raise HTTPException(503, '获取作业本超时，未开始录页，请重试')
        selected = next((book for book in books if book['id'] == body.workbook_id), None)
        if not selected:
            raise HTTPException(409, '所选作业本未授权，请刷新列表后重新选择')
        try:
            op = automatic.request_source('start', workbook_id=selected['id'], workbook_name=selected['name'])
            return {'source_operation': op}
        except ValueError as exc:raise HTTPException(409, str(exc))

    @app.post('/api/maintenance/source/finish', status_code=202)
    def finish_source():
        try:return {'source_operation': automatic.request_source('finish')}
        except ValueError as exc:raise HTTPException(409, str(exc))

    @app.post('/api/maintenance/preview/reconnect',status_code=202)
    def reconnect_preview():
        try:return {'source_operation':automatic.request_source('preview')}
        except ValueError as exc:raise HTTPException(409,str(exc))

    @app.post('/api/maintenance/source/retry')
    def retry_source():
        try:return automatic.retry_source()
        except ValueError as exc:raise HTTPException(409,str(exc))

    @app.post('/api/maintenance/student-mode', status_code=202)
    def student_mode():
        try:return {'source_operation':automatic.request_source('student')}
        except ValueError as exc:raise HTTPException(409,str(exc))

    @app.get('/api/maintenance/source/preview')
    def source_preview():
        try:
            return Response(framing.jpeg(), media_type='image/jpeg')
        except ValueError as exc:
            raise HTTPException(409, str(exc))

    @app.post('/api/maintenance/source/preview/stop')
    def stop_source_preview():
        framing.stop(hold=False)
        return dict(stopped=True)

    @app.post('/api/maintenance/source/shot')
    def source_shot():
        framing.stop(hold=True)
        try:
            return _source_shot_body()
        finally:
            framing.release()

    def _source_shot_body():
        import base64
        import uuid
        from .czur import CaptureHeld, CzurCapture
        with automatic.lock:
            if automatic.thread and automatic.thread.is_alive():
                raise HTTPException(409, '自动采集正在运行，请先停止后再拍摄这一开')
        with runtime.lock:
            if runtime.inflight or runtime.source_id:
                raise HTTPException(409, '采集端正在拍摄，请稍后再试')
        try:
            bundle = (capture_factory or CzurCapture)(runtime.root).capture(uuid.uuid4().hex, lambda path, at: None)
        except CaptureHeld:
            raise HTTPException(409, '这一开没有分成左右两页，请摊平后重拍')
        except Exception:
            raise HTTPException(503, '高拍仪拍摄失败')
        if len(bundle.pages) != 2:
            raise HTTPException(409, '这一开没有分成左右两页，请摊平后重拍')
        return dict(left=base64.b64encode(Path(bundle.pages[0]).read_bytes()).decode(),
                    right=base64.b64encode(Path(bundle.pages[1]).read_bytes()).decode())

    @app.get('/api/maintenance/automatic/preview')
    def automatic_preview():
        try:return Response(automatic.preview_jpeg(),media_type='image/jpeg')
        except ValueError as exc:raise HTTPException(409,str(exc))

    @app.get('/api/preview')
    def student_preview(request: Request):
        if not hmac.compare_digest(request.headers.get('x-cat-csrf', ''), csrf):
            raise HTTPException(403, '需要本地页面会话')
        with automatic.lock:
            if not runtime.config() or runtime.source_id or not automatic.status['enabled']:
                raise HTTPException(409, '当前没有学生采集预览')
            try:return Response(automatic.preview_jpeg(),media_type='image/jpeg')
            except ValueError:raise HTTPException(409, '预览暂未更新') from None

    @app.post('/api/capture-class')
    def capture_class(body: CaptureClass):
        try:
            runtime.set_capture_class(body.manual_class_id)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {'manual_class_id': body.manual_class_id}

    @app.post('/api/capture-pages-scope')
    def capture_pages_scope(body: CapturePages):
        try:
            saved = runtime.set_capture_pages(body.manual_pages)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {'manual_pages': saved}

    @app.post('/api/choose')
    def choose():
        try:
            runtime.choose()
            return runtime.snapshot()
        except ValueError as exc:
            raise HTTPException(409, str(exc))

    @app.post('/api/confirm')
    def confirm(body: Selection):
        raise HTTPException(409, '已改为识别开页上方蓝色两位数学号章，无需选择姓名')

    @app.post('/api/back')
    def back():
        with runtime.lock:
            if runtime.source_id:
                raise HTTPException(409, '请先在教师维护页完成原稿采集，再返回学生查询')
            if runtime.session:
                raise HTTPException(409, '当前身份正在使用；取走作业本后自动结束，异常请联系教师')
            runtime.view = 'results'
        return runtime.snapshot()

    @app.get('/api/maintenance/classes')
    def classes():
        try:
            return source.classes()
        except Exception:
            raise HTTPException(503, '数据端未连接，请先启动本机开发后台')

    @app.post('/api/maintenance/bind')
    def bind(body: Binding):
        try:
            classroom = next(c for c in source.classes() if c['id'] == body.class_id)
        except Exception:
            raise HTTPException(503, '无法取得所选班级，请检查数据端连接')
        try:
            runtime.bind(classroom)
        except ValueError as exc:
            raise HTTPException(409, str(exc))
        return runtime.snapshot()

    @app.post('/api/maintenance/sync')
    def synchronize():
        sync()
        if not runtime.data_connected:
            raise HTTPException(503, '同步失败，保留最近一次名单')
        return runtime.snapshot()

    @app.post('/api/maintenance/capture-connection')
    def connect_capture(body: CaptureConnection):
        nonlocal source, capture_connection_stamp
        with source_lock:
            try:
                candidate = CaptureSource(body.url, body.token)
                classrooms = candidate.classes()
                if len(classrooms) != 1:
                    raise ValueError('凭证须固定到一个班级')
            except Exception:
                raise HTTPException(422, '连接失败，请核对数据端地址和采集凭证') from None
            try:
                runtime.bind(classrooms[0])
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from None
            temporary = capture_connection_file.with_suffix('.tmp')
            temporary.write_text(json.dumps(dict(
                url=candidate.url, token=candidate.token, class_id=classrooms[0]['id']), ensure_ascii=False), encoding='utf-8')
            temporary.replace(capture_connection_file)
            source = candidate
            capture_connection_stamp = capture_connection_file.stat().st_mtime_ns
        return {**runtime.snapshot(), 'automatic': automatic.snapshot()}

    @app.post('/api/maintenance/feedback-connection')
    def connect_feedback(body: FeedbackConnection):
        nonlocal source
        with source_lock:
            try:
                candidate = FeedbackSource(body.url, body.token)
                classrooms = candidate.classes()
                if len(classrooms) != 1:
                    raise ValueError('凭证须固定到一个班级')
                feedback = candidate.feedback()
                if feedback['class_id'] != classrooms[0]['id']:
                    raise ValueError('反馈班级与名单不一致')
            except Exception:
                raise HTTPException(422, '连接失败，请核对本机数据端地址和只读凭证') from None
            try:
                runtime.bind(classrooms[0])
                runtime.cache_results(feedback['class_id'], feedback['assignments'])
            except ValueError as exc:
                raise HTTPException(409, str(exc))
            # Credential lives only in the collector service's private data directory.
            temporary = connection_file.with_suffix('.tmp')
            temporary.write_text(json.dumps(dict(url=candidate.url, token=candidate.token)), encoding='utf-8')
            temporary.replace(connection_file)
            source = candidate
        return runtime.snapshot()

    @app.post('/api/maintenance/reset')
    def reset():
        with runtime.lock:
            if runtime.inflight:
                raise HTTPException(409, '正在取像，不能重置身份')
            runtime.reset_identity('results')
        return runtime.snapshot()

    @app.post('/api/maintenance/capture',status_code=202)
    def capture():
        with automatic.lock:
            if automatic.thread and automatic.thread.is_alive():raise HTTPException(409,'请先停止自动采集，再手动拍摄')
            try:identifier=runtime.begin_maintenance_capture()
            except ValueError as exc:raise HTTPException(409,str(exc))
        def take():
            try:
                from .czur import CaptureHeld, CzurCapture
                adapter=(capture_factory or CzurCapture)(runtime.root)
                if hasattr(adapter, 'capture_for_paging'):
                    bundle=adapter.capture_for_paging(identifier,
                        lambda path,at:runtime.save_raw_photo(identifier,path,at,notify=False),
                        runtime.enqueue_paging)
                else:
                    bundle=adapter.capture(identifier,lambda path,at:runtime.save_raw_photo(identifier,path,at))
                runtime.connected=True
                if bundle is not None:
                    runtime.stage_paper_capture(bundle)
            except CaptureHeld as held:
                runtime.hold_capture(identifier, held.reason)
            except Exception:
                runtime.fail_capture(identifier)
        threading.Thread(target=take,daemon=True).start()
        return dict(capture_id=identifier,state='capturing')

    @app.get('/api/maintenance/pending-photos')
    def pending_photos():
        from .recovery import pending
        return dict(items=pending(runtime))

    @app.get('/api/maintenance/pending-photos/{identifier}/photo')
    def pending_photo(identifier: str):
        from .recovery import original
        try:
            _,raw,_=original(runtime,identifier)
            return Response(raw,media_type='image/png' if raw.startswith(b'\x89PNG') else 'image/jpeg',headers={'Cache-Control':'no-store'})
        except (ValueError,OSError):raise HTTPException(404,'原图不存在或校验失败') from None

    @app.post('/api/maintenance/pending-photos/{identifier}/recover')
    def recover_photo(identifier: str,body: RecoverPhoto):
        from .recovery import recover
        try:return recover(runtime,identifier,body.original_sha256)
        except (ValueError,OSError):
            raise HTTPException(409,'未能可靠恢复分页，原图仍保留；请检查页面或采集记录') from None

    @app.get('/api/voice/{event_id}')
    def voice(event_id: int):
        event = next((e for e in runtime.events if e['id'] == event_id), None)
        if not event:
            raise HTTPException(404, '提示已过期')
        import hashlib
        path = runtime.root/'voice'/(hashlib.sha256(event['text'].encode()).hexdigest()+'.wav')
        if not path.exists():
            raise HTTPException(404, '本地语音尚未准备')
        return FileResponse(path, media_type='audio/wav')

    return app


def main():
    parser = argparse.ArgumentParser(description='PGJ V3 采集端，本机监听')
    parser.add_argument('--root', default='data/collector')
    parser.add_argument('--port', type=int, default=8768)
    parser.add_argument('--development-data-url', default='http://127.0.0.1:8766')
    args = parser.parse_args()
    import uvicorn
    from .deployment import install_connection, load_classroom
    install_connection(Path(args.root))
    classroom = load_classroom(args.root)
    configured = (Path(args.root)/'feedback-connection.json').exists()
    uvicorn.run(create_app(args.root, None if configured else DevelopmentSource(args.development_data_url),
                           ota_apply=False, listen_port=args.port,
                           maintenance_password=classroom['token'] if classroom else None), host='127.0.0.1', port=args.port, access_log=False)


if __name__ == '__main__':
    main()
