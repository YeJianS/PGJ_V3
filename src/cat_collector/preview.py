"""Trusted ET28 preview reader; no capture trigger or image-processing changes."""
import io
import json
from pathlib import Path
import ssl
import time
from urllib.parse import urlencode

from PIL import Image


class CzurPreview:
    def __init__(self,root):
        self.root=Path(root);self.ws=None;self.video=None;self.device=None;self.stream=None;self.seq=0
        self.last_emit=0;self.metadata=None

    def call(self,method,params=None):
        self.seq+=1;request_id=str(self.seq)
        self.ws.send(json.dumps(dict(request_id=request_id,method=method,params=params or {})))
        while True:
            value=json.loads(self.ws.recv())
            if value.get('request_id',value.get('id'))==request_id:
                if value.get('code')!=0:raise RuntimeError('SDK preview '+method+' code='+str(value.get('code')))
                return value.get('data',{})

    def open(self):
        import websocket
        from .czur import ca_cert_path
        opts=dict(ca_certs=ca_cert_path(self.root),
                  cert_reqs=ssl.CERT_REQUIRED,check_hostname=True,server_hostname='sdk-runtime.localhost')
        try:
            self.ws=websocket.create_connection('wss://127.0.0.1:18090',sslopt=opts,timeout=20,suppress_origin=True)
            self.call('auth.create_session',dict(token=(self.root/'czur-api-key.txt').read_text(encoding='utf-8-sig').strip()))
            devices=self.call('device.list')['devices']
            if len(devices)!=1 or devices[0].get('model')!='ET28 Plus':raise ValueError('需要恰好一台ET28 Plus')
            self.device=devices[0]['device_id'];self.call('device.open',dict(device_id=self.device))
            stream=self.call('video.start',dict(device_id=self.device,width=1536,height=1152,fps=30,pixel_format='mjpeg'))
            self.stream=stream['stream_id']
            self.video=websocket.create_connection('wss://127.0.0.1:18091?'+urlencode(dict(session_token=stream['session_token'],stream_id=self.stream)),
                sslopt=opts,timeout=3,suppress_origin=True)
            return self
        except Exception:
            self.close();raise

    def next_frame(self):
        import websocket
        deadline=time.monotonic()+3
        while time.monotonic()<deadline:
            try:value=self.video.recv()
            except websocket.WebSocketTimeoutException:return None
            if isinstance(value,str):
                metadata=json.loads(value)
                if metadata.get('event')=='stream.frame_meta':self.metadata=metadata.get('payload',{})
                continue
            if not isinstance(value,bytes) or not value:raise ValueError('预览中断')
            now=time.monotonic()
            if now-self.last_emit<.15:continue
            stamp=(self.metadata or {}).get('timestamp_ms')
            if isinstance(stamp,(int,float)) and abs(time.time()*1000-stamp)>1500:
                return None
            with Image.open(io.BytesIO(value)) as im:
                im.draft('RGB',(768,576));im.load();image=im.convert('RGB')
            self.last_emit=now
            return image,now
        return None

    def close(self):
        if self.ws and self.stream:
            try:self.call('video.stop',dict(device_id=self.device,stream_id=self.stream))
            except Exception:pass
        if self.ws and self.device:
            try:self.call('device.close',dict(device_id=self.device))
            except Exception:pass
        if self.video:
            try:self.video.close()
            except Exception:pass
        if self.ws:
            try:self.ws.close()
            except Exception:pass
        self.ws=self.video=self.device=self.stream=None
