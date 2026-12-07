"""Remote entry grants only the local source-capture screen, never general maintenance."""
import re
import secrets
import threading
import time

from fastapi import HTTPException
from fastapi.responses import JSONResponse


COOKIE = 'cat_source_teacher'
SOURCE_PATHS = frozenset((
    '/api/maintenance/source/start', '/api/maintenance/source/finish', '/api/maintenance/source/retry',
    '/api/maintenance/student-mode', '/api/maintenance/preview/reconnect',
    '/api/maintenance/automatic/start', '/api/maintenance/automatic/stop',
    '/api/maintenance/automatic/calibrate', '/api/maintenance/automatic/preview',
))


class SourceEntry:
    def __init__(self, automatic, framing):
        self.automatic, self.framing = automatic, framing
        self.lock = threading.RLock()
        self.pending = None
        self.sessions = {}
        self.consumed = set()

    def receive(self, source, entry):
        with self.lock:
            if not entry:
                self.pending = None
                return
            if (not isinstance(entry, dict) or not re.fullmatch('[a-f0-9]{32}', str(entry.get('id', '')))
                    or not isinstance(entry.get('expires'), (int, float))):
                return
            if entry['id'] in self.consumed:
                return
            config = self.automatic.runtime.config()
            if not config or entry.get('class_id') != config['class_id']:
                return
            self.pending = (source, dict(entry))

    def available(self):
        with self.lock:
            return bool(self.pending and self.pending[1]['expires'] > time.time())

    def authenticated(self, request):
        with self.lock:
            session = self.sessions.get(request.cookies.get(COOKIE, ''))
            return bool(session and session['expires'] > time.monotonic())

    def enter(self, current):
        with self.lock:
            if not self.available() or self.pending[0] is not current:
                raise HTTPException(409, '录页请求已失效，请在数据端重新点击')
            source, entry = self.pending
            identifier = entry['id']
            self.pending = None
            self.consumed.add(identifier)
        automatic = self.automatic
        op = automatic.source_control_snapshot()
        with self.framing.lock, automatic.lock, automatic.runtime.lock:
            busy = ((self.framing.thread and self.framing.thread.is_alive()) or self.framing.held or automatic.runtime.inflight
                    or automatic.teacher_mode or automatic.runtime.source_id or op['state'] == 'pending'
                    or automatic.status['phase'] in ('capturing', 'processing', 'stopping'))
            if not busy:
                automatic.teacher_mode = True
        try:
            source.source_entry_receipt(identifier, 'busy' if busy else 'claimed')
        except Exception:
            if not busy:
                with automatic.lock: automatic.teacher_mode = False
            raise HTTPException(409, '无法确认远程录页请求，未开始录页；请检查数据端连接') from None
        if busy:
            raise HTTPException(409, '正在拍摄或已在教师模式，请稍后重试或在触屏上继续')
        try:
            automatic.request_source('start')
        except Exception:
            with automatic.lock: automatic.teacher_mode = False
            try: source.source_entry_receipt(identifier, 'failed')
            except Exception: pass
            raise HTTPException(409, '切换录页失败，请在数据端重试') from None
        now = time.monotonic()
        token = secrets.token_urlsafe(32)
        with self.lock:
            self.sessions = {k: v for k, v in self.sessions.items() if v['expires'] > now}
            self.sessions[token] = dict(expires=now+3600, source=source, identifier=identifier, reported=False)
        response = JSONResponse(dict(url='/maintenance'))
        response.set_cookie(COOKIE, token, httponly=True, samesite='strict', max_age=3600)
        return response

    def opened(self, request):
        with self.lock:
            session = self.sessions.get(request.cookies.get(COOKIE, ''))
        if session and not session['reported']:
            try:
                session['source'].source_entry_receipt(session['identifier'], 'opened')
                with self.lock: session['reported'] = True
            except Exception:
                pass  # Receipt failure never restarts capture or prevents local completion.

    def logout(self, request, response):
        with self.lock:
            self.sessions.pop(request.cookies.get(COOKIE, ''), None)
        response.delete_cookie(COOKIE)
