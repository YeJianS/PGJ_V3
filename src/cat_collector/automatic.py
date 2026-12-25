"""Trusted preview-driven capture cadence; never accepts student hardware events."""
import hashlib
import io
import json
import random
from pathlib import Path
import threading
import time
import uuid

from PIL import ImageChops, ImageFilter

from cat_images import for_display
from .presence import PresenceDetector
from . import calibration
from .preview import CzurPreview
from .czur import CzurCapture, CzurSession, CaptureHeld, OnlineAuthUnavailable, OriginalTooLarge
from .runtime import PAPER_QUEUED as DONE, PAPER_HELD as HELD, PAPER_FAILED as FAILED_AFTER_RAW
from .runtime import CLASS_UNAVAILABLE, CaptureClassUnavailable, PAPER_CAPTURING, PAPER_PROCESSING, PAPER_SAVED

# ET28 约一小时无拍摄会休眠关灯。已验证的唤醒是重新打开设备并启动预览，提前于休眠做一次。
DEVICE_WAKE_SECONDS = 45 * 60
WAKE_ATTEMPTS = 3
AUTH_RETRY_DELAYS = (5, 15, 30)
RETAKE_AFTER_CLEAR = '图片过大，本页未保存。请取走作业本，等提示后放回同一页重拍。'


class CadenceGate:
    """Require a stable new scene; motion returning to the same spread is ignored."""
    def __init__(self, stable_seconds=1.5, empty_seconds=.8):
        self.stable_seconds=stable_seconds;self.empty_seconds=empty_seconds
        self.last=None;self.candidate=None;self.since=None;self.empty_since=None
        self.allow_same=True;self.reserved=None
        self.waiting_clear=False

    @staticmethod
    def signature(image):
        return image.convert('L').resize((240,180)).filter(ImageFilter.GaussianBlur(.5))

    @staticmethod
    def difference(a,b):
        histogram=ImageChops.difference(a,b).histogram()
        return sum(histogram[19:])/(240*180)

    def interrupt(self):
        self.candidate=None;self.since=None;self.empty_since=None

    def require_clear(self):
        self.reserved=None
        self.waiting_clear=True
        self.interrupt()

    def observe(self,image,presence,now):
        if presence=='empty':
            self.candidate=None;self.since=None
            if self.empty_since is None:self.empty_since=now
            if now-self.empty_since>=self.empty_seconds:
                self.allow_same=True
                self.waiting_clear=False
            return False
        self.empty_since=None
        if self.waiting_clear or presence!='occupied':self.interrupt();return False
        current=self.signature(image)
        # A bare arm/object can occupy the table too. Require a substantial light
        # page surface; dark covers are intentionally not auto-trigger candidates.
        if sum(current.histogram()[181:])/(240*180)<.18:
            self.interrupt();return False
        if not self.allow_same and self.last is not None and self.difference(self.last,current)<.025:
            self.candidate=None;self.since=None;return False
        if self.candidate is None or self.difference(self.candidate,current)>.012:
            self.candidate=current;self.since=now;return False
        if now-self.since<self.stable_seconds:return False
        self.reserved=current;self.interrupt();return True

    def complete(self):
        self.last=self.reserved;self.reserved=None;self.allow_same=False;self.interrupt()


class AutomaticCapture:
    def __init__(self,runtime,capture_factory=None,preview_factory=None,device_factory=None):
        self.runtime=runtime;self.capture_factory=capture_factory or CzurCapture
        self.preview_factory=preview_factory or CzurPreview
        self.device_factory=device_factory or CzurSession
        self.shared=device_factory is not None or (capture_factory is None and preview_factory is None)
        self.lock=threading.RLock();self.stop_event=threading.Event();self.thread=None
        self.frame=None;self.frame_at=0;self.detector=PresenceDetector();self.gate=CadenceGate()
        self.calibration_path=self.runtime.root/'empty-table-calibration.json'
        self.calibration_message='首次使用，请校准空台'
        self.source=False
        self.teacher_mode=False
        self.source_control_lock=threading.Lock()
        self.source_operation=dict(state='idle',message='')
        self.source_wait_seconds=130
        self.wait_phrases=json.loads((Path(__file__).parent/'static/wait-prompts.json').read_text(encoding='utf-8'))
        self.wait_at=0;self.wait_spoken=-1000;self.wait_text=None
        self.display_scene=None
        self.wake_idle_seconds=DEVICE_WAKE_SECONDS
        self.wake_retry_seconds=2
        self.last_device_activity=0
        self.wake_failures=0
        self.status=dict(enabled=False,phase='disabled',message='自动采集未开启',count=0,voice_mode='local_service')

    def update(self,phase,message,**fields):
        with self.lock:self.status={**self.status,**fields,'phase':phase,'message':message}

    def snapshot(self):
        with self.lock:return dict(self.status,teacher_mode=self.teacher_mode)

    def source_control_snapshot(self):
        with self.source_control_lock:return dict(self.source_operation)

    def retry_source(self):
        with self.lock:
            if not self.source or not self.runtime.source_id or not self.status['enabled']:
                raise ValueError('请先开始录作业页')
            if self.status['phase'] in ('capturing','processing','stopping','connecting'):
                raise ValueError('正在拍摄或处理，请等待结束')
            self.gate=CadenceGate()
            self.update('waiting_stability','已允许重试当前页，请放稳等待自动拍摄',source_result='等待重试当前页')
        return self.snapshot()

    def request_source(self, action, *, workbook_id=None, workbook_name=None):
        """Wait for device shutdown off the HTTP thread; never close a live batch."""
        with self.source_control_lock:
            if action == 'start':
                if not workbook_id or not workbook_name:
                    raise ValueError('请先选择作业本')
                if self.runtime.source_id and self.runtime.source_workbook_id != workbook_id:
                    raise ValueError('更换作业本前请先完成本次录页')
            if action=='preview' and self.runtime.source_id:
                raise ValueError('正在录作业页，请先完成本次录页再重新连接预览')
            if self.source_operation['state']=='pending':
                if self.source_operation['action']!=action or self.source_operation.get('workbook_id') != workbook_id:
                    raise ValueError('正在切换原稿采集，请等待当前操作结束')
                return dict(self.source_operation)
            self.source_operation=dict(state='pending',action=action,workbook_id=workbook_id,
                message='正在结束当前拍摄并切换到原稿采集…' if action=='start' else '正在保存当前原稿，保存结束后完成采集…')
            response=dict(self.source_operation)
            threading.Thread(target=self._source_transition,args=(action,workbook_id,workbook_name),daemon=True,name='source-transition').start()
            return response

    def _source_transition(self, action, workbook_id, workbook_name):
        try:
            if action=='finish' and not self.runtime.source_id:raise ValueError('当前没有原稿采集')
            running=self.thread
            if running and running.is_alive():
                if action=='start' and self.source and self.runtime.source_id:
                    raise ValueError('原稿采集已在运行')
                self.stop()
                running.join(self.source_wait_seconds)
                if running.is_alive():
                    raise ValueError('设备处理尚未结束，原稿批次已保留；请等待处理结束后重试，不会提前关闭或丢弃图片')
            if action=='start':self.start(source=True, workbook_id=workbook_id, workbook_name=workbook_name)
            elif action=='preview':
                self.teacher_mode=True
                self.start()
            elif action=='student':
                if self.runtime.source_id:self.runtime.finish_source()
                self.teacher_mode=False
                try:self.start()
                except Exception:
                    self.teacher_mode=True
                    raise
            else:
                self.runtime.finish_source()
            result=dict(state='done',action=action,message={'start':'录作业页已开始，放稳后自动拍摄',
                'finish':'本次录页已完成，仍在教师模式；已保存内容将继续上传',
                'preview':'预览正在重新连接，请等待画面',
                'student':'已切换学生查询与自动采集'}[action])
        except ValueError as exc:
            result=dict(state='error',action=action,message=str(exc))
        except Exception:
            self.log_exception('source transition')
            result=dict(state='error',action=action,message='原稿切换失败，已有图片保留，请重试')
        with self.source_control_lock:self.source_operation=result

    def start(self, source=False, *, workbook_id=None, workbook_name=None):
        if self.device_factory is CzurSession and self.shared:
            from .dependencies import check_capture_dependencies
            check_capture_dependencies()
        with self.lock:
            if self.thread and self.thread.is_alive():raise ValueError('自动采集已在运行或正在停止')
            with self.runtime.lock:
                if self.runtime.inflight:raise ValueError('请等待当前拍摄结束')
                if source:
                    self.runtime.begin_source(workbook_id, workbook_name)
                else:
                    if self.runtime.source_id:raise ValueError('请先完成原稿采集')
                    roster,_=self.runtime.cached_roster()
                    if not self.runtime.config() or not (roster or {}).get('students'):raise ValueError('请先连接本班名单')
            self.source=source
            self.detector=PresenceDetector();self.gate=CadenceGate();self.frame=None
            loaded,self.calibration_message=calibration.load(self.calibration_path,self.detector)
            self.runtime.calibrated=False
            self.display_scene=None
            if not source:
                self.runtime.view='results';self.runtime.prompt='请放书。'
                self.runtime.automatic_empty_since=None
                self.runtime.automatic_presence='unknown'
            self.stop_event.clear();self.update('connecting','正在连接高拍仪预览，请等待台面画面出现；暂不能校准',enabled=True,count=0,calibration_reused=loaded,
                source_attempts=0,source_originals=0,source_result='尚未触发拍摄' if source else '')
            self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()

    def calibrate(self):
        with self.lock:
            if not self.status['enabled'] or self.status['phase'] in ('connecting','capturing','processing','stopping','error'):raise ValueError('请先开启预览，并等待当前拍摄结束')
            if self.runtime.inflight:raise ValueError('请等待当前拍摄保存完成后再校准')
            if self.frame is None or time.monotonic()-self.frame_at>.5:raise ValueError('预览不新鲜，暂不能校准')
            detector=PresenceDetector()
            detector.calibrate(self.frame)
            try:calibration.save(self.calibration_path,detector)
            except OSError:raise ValueError('空台基准保存失败，原基准保留，请检查磁盘') from None
            self.detector=detector;self.gate=CadenceGate()
            self.display_scene=None
            self.calibration_message='空台基准已保存'
            self.status['calibration_reused']=False
            self.update('empty','空台已校准，请放入作业本')
            self.runtime.calibrated=True

    def idle_prompt(self):
        now=time.monotonic()
        entering=self.status['phase']!='empty'
        if entering or not self.wait_text or now-self.wait_at>=25:
            choices=[p for p in self.wait_phrases if p!=self.wait_text]
            self.wait_text=random.choice(choices);self.wait_at=now
            self.update('empty',self.wait_text,wait_prompt=self.wait_text)
            if (entering or self.wait_spoken<0) and now-self.wait_spoken>=30:
                self.speak(self.wait_text);self.wait_spoken=now

    def stop(self):
        self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.update('stopping','正在停止；已开始的拍摄会先保存完毕')
        else:self.update('disabled','自动采集已停止',enabled=False)

    def preview_jpeg(self):
        with self.lock:
            if self.frame is None or time.monotonic()-self.frame_at>.5:raise ValueError('暂无新鲜预览')
            output=io.BytesIO();self.frame.save(output,format='JPEG')
            body, _media = for_display(output.getvalue(), 'image/jpeg')
            return body

    def capture_preview(self, frame, received):
        # Display only. A frame arriving while processing must not trigger a shot,
        # advance presence state, or replace the scene reserved by the cadence gate.
        with self.lock:
            self.frame=frame;self.frame_at=received
            self.runtime.last_frame=received

    @staticmethod
    def log_exception(where):
        """Sub-teachers see a fixed Chinese message; operators need the cause on stderr."""
        import sys, traceback
        print('[cat-collector] '+where+' failed:', file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)

    def speak(self,text):
        path=self.runtime.root/'voice'/(hashlib.sha256(text.encode()).hexdigest()+'.wav')
        try:
            import winsound
            winsound.PlaySound(str(path),winsound.SND_FILENAME|winsound.SND_ASYNC|winsound.SND_NODEFAULT)
        except (ImportError,RuntimeError):pass

    def reopen(self,session):
        try:
            session.close();session.connect()
        except Exception:
            return False
        self.last_device_activity=time.monotonic();self.wake_failures=0
        return True

    def note_wake_failure(self):
        self.wake_failures+=1
        if self.wake_failures>=WAKE_ATTEMPTS:
            self.update('error','拍摄暂停，请联系教师。')
            return False
        self.update('waiting_preview','高拍仪预览中断，正在重新打开')
        return True

    def recover_auth(self, session, attempts):
        """Spend one shared budget on reconnects and rejected captures."""
        with self.lock:
            self.gate.interrupt()
        while attempts < len(AUTH_RETRY_DELAYS):
            delay = AUTH_RETRY_DELAYS[attempts]
            attempts += 1
            self.update('connecting', f'高拍仪认证连接中断，本次未拍到。请勿翻页，{delay} 秒后重连（{attempts}/{len(AUTH_RETRY_DELAYS)}）')
            if self.stop_event.wait(delay):
                return None
            if self.reopen(session):
                self.update('waiting_stability', '预览已重连，请保持作业本平稳，等待拍摄成功。')
                return attempts
        self.update('error', '高拍仪在线认证仍未恢复，本次未拍到。请教师检查网络后重新开启采集。')
        self.speak('拍摄暂停，请联系教师。')
        return None

    def run(self):
        preview=None;session=None;sequence=0;misses=0
        auth_attempts=0
        try:
            while not self.stop_event.is_set():
                frame_error=False
                if self.shared:
                    if session is None:
                        session=self.device_factory(self.runtime.root);session.connect()
                        if isinstance(session,CzurSession):session.preview_callback=self.capture_preview
                        self.last_device_activity=time.monotonic();self.wake_failures=0
                    elif time.monotonic()-self.last_device_activity>=self.wake_idle_seconds:
                        self.update('connecting','闲置较久，正在重新打开预览，避免高拍仪休眠')
                        if not self.reopen(session):
                            if not self.note_wake_failure():return
                            if self.stop_event.wait(self.wake_retry_seconds):break
                            continue
                        with self.lock:self.gate.interrupt()
                        continue
                    try:value=session.next_frame()
                    except Exception:
                        frame_error=True;value=None
                else:
                    if preview is None:
                        preview=self.preview_factory(self.runtime.root).open()
                    try:value=preview.next_frame()
                    except Exception:
                        frame_error=True;value=None
                if self.stop_event.is_set():break
                if value is None:
                    misses+=1
                    with self.lock:self.gate.interrupt()
                    self.update('waiting_preview','预览未更新，请暂勿翻页或取书')
                    self.runtime.automatic_observation('unknown',time.monotonic())
                    if self.shared and (frame_error or misses>=8):
                        misses=0
                        if session is not None and self.reopen(session):continue
                        if not self.note_wake_failure():return
                        if self.stop_event.wait(self.wake_retry_seconds):break
                    elif frame_error:
                        self.update('error','自动采集已暂停，请教师检查设备、连接和维护页')
                        return
                    continue
                misses=0
                self.wake_failures=0
                frame,received=value;sequence+=1
                with self.lock:
                    self.frame=frame;self.frame_at=received
                    self.runtime.connected=True;self.runtime.last_frame=received
                    if self.detector.baseline is not None and frame.size!=self.detector.source_shape:
                        self.detector=PresenceDetector();self.gate=CadenceGate()
                        self.calibration_message='预览规格变化，请确认空台后重新校准'
                        self.status['calibration_reused']=False
                    if self.detector.baseline is None:
                        self.runtime.calibrated=False;self.runtime.presence='unknown'
                        self.runtime.automatic_observation('unknown',received)
                        self.update('needs_empty',self.calibration_message);continue
                    self.runtime.calibrated=True
                    if self.teacher_mode and not self.source:
                        self.gate.interrupt()
                        self.update('teacher_preview','教师模式：预览中，点击“开始录作业页”后才会自动拍摄')
                        continue
                    if not self.source and self.runtime.manual_class_unavailable:
                        self.gate.interrupt()
                        self.update('waiting_class',CLASS_UNAVAILABLE)
                        continue
                    observation=self.detector.observe(frame,sequence,received,time.monotonic())
                    presence=observation.state
                    self.runtime.connected=True;self.runtime.presence=presence
                    self.runtime.last_frame=received
                    scene=self.gate.signature(frame)
                    changed=self.display_scene is None or self.gate.difference(self.display_scene,scene)>.012
                    if changed:self.display_scene=scene
                    self.runtime.automatic_observation(presence,received,changed=changed)
                    clearing=self.gate.waiting_clear
                    trigger=self.gate.observe(frame,presence,received)
                    if clearing:
                        if self.gate.waiting_clear:
                            self.update('waiting_clear',RETAKE_AFTER_CLEAR)
                        else:
                            self.wait_text='请放回刚才未保存的同一页，摊平后重拍。'
                            self.wait_at=time.monotonic()
                            self.update('empty',self.wait_text,wait_prompt=self.wait_text)
                        continue
                    if not trigger:
                        same_spread = (not self.gate.allow_same and self.gate.last is not None
                                       and self.gate.difference(self.gate.last, scene) < .025)
                        if self.status['phase']=='saved' and presence!='empty' and same_spread:continue
                        if presence=='empty':
                            if self.source:self.update('empty',self.runtime.source_line())
                            else:self.idle_prompt()
                        elif presence=='unknown':self.update('waiting_stability','请放稳，等待完整画面')
                        elif self.gate.candidate is not None:self.update('waiting_stability','请保持平稳，即将自动拍摄')
                        elif same_spread:self.update('waiting_change','此开页已拍摄，请翻页或取走作业本')
                        else:self.update('waiting_stability','请摊开作业本，放稳后自动拍摄')
                        continue
                if not self.shared:
                    preview.close();preview=None
                if self.stop_event.is_set():break
                if self.teacher_mode and not self.source:continue
                source_mode=self.source
                try:
                    identifier=uuid.uuid4().hex if source_mode else self.runtime.begin_maintenance_capture()
                except CaptureClassUnavailable:
                    # Authorization may have changed between preview and shutter.
                    continue
                if source_mode:
                    self.update('capturing','正在拍摄作业页，请保持平稳',capture_id=identifier,
                        source_attempts=self.status.get('source_attempts',0)+1,source_result='正在拍摄')
                else:
                    self.update('capturing',PAPER_CAPTURING,capture_id=identifier)
                    self.speak(PAPER_CAPTURING)
                saved={'ok':False,'raw_received':False}
                deferred=False
                def on_raw(path,at,identifier=identifier):
                    saved['raw_received']=True
                    if source_mode:
                        saved['ok']=True
                        self.update('processing','原图已保存，正在检查分页，请等待后再放下一张。',capture_id=identifier,
                            source_originals=self.status.get('source_originals',0)+1,source_result='原图已保存，正在检查分页')
                        return
                    if deferred:
                        self.runtime.save_raw_photo(identifier,path,at,notify=False)
                        saved['ok']=True
                        return
                    self.runtime.save_raw_photo(identifier,path,at)
                    saved['ok']=True
                    self.update('processing',PAPER_PROCESSING,capture_id=identifier)
                    self.speak(PAPER_PROCESSING)
                held_source=False
                held_student=False
                try:
                    if self.shared:
                        self.last_device_activity=time.monotonic()
                    adapter=session if self.shared else self.capture_factory(self.runtime.root)
                    deferred=not source_mode and hasattr(adapter,'capture_for_paging')
                    if deferred:
                        bundle=adapter.capture_for_paging(identifier,on_raw,self.runtime.enqueue_paging)
                        deferred=bundle is None
                    else:
                        bundle=adapter.capture(identifier,on_raw)
                    if source_mode:
                        self.runtime.save_source_spread(bundle)
                        self.speak('本开页已录好，可以翻页；完成后请点击完成本次录页。')
                    elif deferred:
                        self.speak('可以取书或翻页。')
                    else:
                        self.runtime.stage_paper_capture(bundle)
                        self.speak(DONE)
                except CaptureHeld as held:
                    if source_mode:
                        held_source=True
                        reason=str(held.__cause__ or held.reason)
                        descriptions={'paper_boundary_uncertain':'纸张边界不清晰', 'multiple_papers':'检测到多张纸',
                            'paper_touches_frame':'纸张贴近或超出画面边缘','paper_shape_uncertain':'无法确认纸张形状',
                            'spread_layout_uncertain':'无法确认左右双页版式','gutter_uncertain':'找不到可靠的左右分隔空白带',
                            'two_pages_not_confirmed':'未确认两侧都有页面内容','paging_failed':'设备分页未完成'}
                        detail=descriptions.get(reason,'页面处理未完成，请检查采集端处理记录')
                        self.update('saved','原图已保存，录入未完成：'+detail,source_result='原图已保存，录入未完成：'+detail+'。调整后可点“重试当前页”。')
                    else:
                        held_student=True
                        self.runtime.hold_capture(identifier,held.reason)
                        self.speak(HELD)
                except Exception as exc:
                    self.log_exception('source capture' if source_mode else 'student capture')
                    if source_mode:
                        self.update('saved' if saved['ok'] else 'error','本次录入失败',
                            source_result=('原图已保存，但后续处理或保存失败' if saved['ok'] else '拍摄失败，未保存原图')+'；请检查采集端日志，调整后重试。')
                    if not source_mode:
                        self.runtime.fail_capture(identifier)
                        if not saved['ok']:
                            if not saved['raw_received'] and isinstance(exc, OriginalTooLarge):
                                # The shutter fired, but no original was written. Require a
                                # deliberate removal instead of looping on the same image.
                                with self.lock:
                                    self.gate.require_clear()
                                    self.update('waiting_clear',RETAKE_AFTER_CLEAR)
                                self.speak('刚才未拍好，请重新放好作业本。')
                                continue
                            if (self.shared and session is not None and not saved['raw_received']
                                    and isinstance(exc, OnlineAuthUnavailable)):
                                self.speak('本次未拍到，请勿翻页，正在重连。')
                                auth_attempts = self.recover_auth(session, auth_attempts)
                                if auth_attempts is None:return
                                continue
                            detail = ('原图已回传，本地保存登记失败' if saved['raw_received']
                                      else '原图保存未确认')
                            self.update('error', f'{detail}，拍摄已暂停，请教师查看采集端日志（{type(exc).__name__}）。')
                            self.speak('拍摄暂停，请联系教师。')
                            return
                    if saved['ok']:
                        auth_attempts=0
                        with self.lock:self.gate.complete()
                        message=self.status['source_result'] if source_mode else FAILED_AFTER_RAW
                        self.update('saved',message)
                        if not source_mode:
                            self.speak(message)
                        if self.shared and self.reopen(session):continue
                    elif self.shared and session is not None and self.reopen(session):
                        self.update('saved' if source_mode else 'waiting_stability',self.runtime.source_line() if source_mode else '原图保存未确认，高拍仪已重连，放稳后重试一次。');continue
                    self.update('error','拍摄暂停，请联系教师。')
                    if not saved['ok'] and not source_mode:self.speak('刚才未拍好，请重新放好作业本。')
                    return
                auth_attempts=0
                with self.lock:self.gate.complete()
                if source_mode:
                    if held_source:
                        self.update('saved',self.status['source_result'],count=self.runtime.source_count())
                    else:
                        self.update('saved',self.runtime.source_line(),count=self.runtime.source_count(),source_result='本开页已成功录入，可以翻页')
                else:
                    self.update('saved',HELD if held_student else (PAPER_SAVED if deferred else DONE),
                        count=self.status['count']+(0 if held_student else 1))
        except Exception:
            self.update('error','自动采集已暂停，请教师检查设备、连接和维护页')
            self.log_exception('automatic')
        finally:
            if preview is not None:preview.close()
            if session is not None:session.close()
            with self.lock:
                self.frame=None
                if self.status['phase']!='error':
                    self.update('disabled','自动采集已停止',enabled=False)
                    self.runtime.view='results'
                else:self.status={**self.status,'enabled':False}
            self.runtime.presence='unknown'
            self.runtime.connected=False;self.runtime.calibrated=False


class FramingPreview:
    """Live view for a teacher page capture. It never triggers a shot."""

    def __init__(self, automatic):
        self.automatic = automatic
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread = None
        self.frame = None
        self.frame_at = 0
        self.wanted_until = 0
        self.held = False
        self.last_error = None

    def touch(self):
        with self.lock:
            self.wanted_until = time.monotonic() + 2.5
            if self.held: return
            running = self.automatic.thread
            if running and running.is_alive(): return
            if self.thread and self.thread.is_alive(): return
            self.stop_event.clear()
            self.thread = threading.Thread(target=self.run, daemon=True, name='framing-preview')
            self.thread.start()

    def jpeg(self):
        self.touch()
        running = self.automatic.thread
        if running and running.is_alive():
            return self.automatic.preview_jpeg()
        with self.lock:
            if self.frame is None or time.monotonic() - self.frame_at > 1.5:
                reason = self.last_error
                raise ValueError('预览暂未更新' if not reason else '预览暂未更新：' + reason)
            return self.frame

    def stop(self, hold=False):
        with self.lock:
            self.held = hold
            self.wanted_until = 0
            self.stop_event.set()
            thread = self.thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(25)

    def release(self):
        with self.lock:
            self.held = False

    def run(self):
        preview = None
        try:
            if self.stop_event.is_set(): return
            preview = self.automatic.preview_factory(self.automatic.runtime.root).open()
            with self.lock: self.last_error = None
            while not self.stop_event.is_set():
                if time.monotonic() > self.wanted_until: break
                value = preview.next_frame()
                if self.stop_event.is_set(): break
                if value is None: continue
                image, received = value
                output = io.BytesIO()
                image.save(output, format='JPEG', quality=75)
                shown, _media = for_display(output.getvalue(), 'image/jpeg')
                with self.lock:
                    self.frame = shown
                    self.frame_at = received
                    self.last_error = None
        except Exception as exc:
            with self.lock: self.last_error = f'{type(exc).__name__}: {exc}'
            self.automatic.log_exception('framing')
        finally:
            if preview is not None:
                preview.close()
            with self.lock:
                self.frame = None
                if self.thread is threading.current_thread():
                    self.thread = None
