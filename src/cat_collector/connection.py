"""Paired collector connection. The credential stays in the collector service."""
import base64
import hashlib
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def paired_base_url(url):
    parsed=urlsplit((url or '').strip())
    host=parsed.hostname
    if (parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in ('','/')
            or not host or any(char in url for char in ' \t\r\n')):
        raise ValueError('采集地址不能包含账号、路径或参数')
    loopback=host in ('127.0.0.1','localhost')
    if parsed.scheme=='http' and loopback:
        return url.strip().rstrip('/')
    if parsed.scheme=='https' and not loopback:
        return url.strip().rstrip('/')
    raise ValueError('采集连接只允许本机HTTP，或带证书校验的远程HTTPS数据端')


class CaptureSource:
    def __init__(self, url, token=None):
        if token:
            from .deployment import classroom_token
            token = classroom_token(token)
        self.url, self.token = paired_base_url(url), token or ''

    def headers(self, extra=None):
        headers = dict(extra or {})
        if self.token:
            headers['Authorization'] = 'Bearer ' + self.token
        return headers

    def request(self,path,body=None,timeout=25):
        if not path.startswith('/api/capture-device/'):
            raise ValueError('设备连接不能访问教师接口')
        headers=self.headers()
        data=None
        if body is not None:
            data=json.dumps(body).encode();headers['Content-Type']='application/json'
        req=Request(self.url+path,data=data,headers=headers)
        with build_opener(ProxyHandler({}),NoRedirect()).open(req,timeout=timeout) as response:
            content=response.read(2_000_001)
        if len(content)>2_000_000:
            raise ValueError('数据端响应过大')
        return json.loads(content)

    def classes(self, all_classes=False):
        path = '/api/capture-device/roster?all_classes=true' if all_classes else '/api/capture-device/roster'
        return self.request(path)

    def feedback(self, class_id=None):
        path = '/api/capture-device/feedback'
        if class_id:
            from urllib.parse import quote
            path += '?class_id=' + quote(str(class_id), safe='')
        return self.request(path)

    def source_workbooks(self):
        return self.request('/api/capture-device/source-workbooks', timeout=6)['workbooks']

    def open_source_batch(self, batch_id, workbook_id):
        body = dict(batch_id=batch_id)
        if workbook_id:
            body['workbook_id'] = workbook_id
        receipt = self.request('/api/capture-device/source-batches', body)
        if workbook_id and receipt.get('workbook_id') != workbook_id:
            raise ValueError('数据端未确认所选作业本，底页已保留在本机')
        return receipt

    def upload_source_spread(self, batch_id, position, captured_at, assets):
        return self.request('/api/capture-device/source-batches/'+batch_id+'/spreads', dict(
            position=position, captured_at=captured_at,
            original=base64.b64encode(assets[0]).decode(),
            pages=[base64.b64encode(item).decode() for item in assets[1:]]))

    def finish_source_batch(self, batch_id):
        return self.request('/api/capture-device/source-batches/'+batch_id+'/finish', {})

    def upload(self,event,assets):
        path = '/api/capture-device/events'
        body = dict(event_id=event['id'], captured_at=event['captured_at'],
                    roster_sha256=event['roster_sha256'],
                    original=base64.b64encode(assets[0]).decode(),
                    pages=[base64.b64encode(b).decode() for b in assets[1:]])
        if event.get('manual_class_id'):
            # Older servers ignore extra JSON fields on /events. Never let them
            # silently accept a manually assigned spread in automatic mode.
            path += '/manual'
            body['manual_class_id'] = event['manual_class_id']
        if event.get('manual_pages'):
            body['manual_pages'] = event['manual_pages']
        return self.request(path, body)

    def status(self,identifier):
        return self.request('/api/capture-device/events/'+identifier)

    def scan(self,identifier):
        return self.request('/api/capture-device/scans/'+identifier)

    def scan_photo(self,identifier):
        req=Request(self.url+'/api/capture-device/scans/'+identifier+'/photo',headers=self.headers())
        from cat_images import MAX_BYTES
        with build_opener(ProxyHandler({}),NoRedirect()).open(req,timeout=25) as response:
            data=response.read(MAX_BYTES);media=response.headers.get_content_type()
        if len(data)>=MAX_BYTES or media not in ('image/jpeg','image/png'):
            raise ValueError('扫描图片格式或大小异常')
        return data,media

    def updates(self,after):
        return self.request('/api/capture-device/updates?source_entry=true&after='+str(after),timeout=22)

    def source_entry_receipt(self, identifier, state):
        import re
        if not re.fullmatch('[a-f0-9]{32}', identifier):
            raise ValueError('录页请求无效')
        return self.request('/api/capture-device/source-entry/'+identifier, dict(state=state), timeout=5)

    def cleanup(self):
        return self.request('/api/capture-device/cleanup')

    def acknowledge_cleanup(self, identifier):
        return self.request('/api/capture-device/cleanup/'+identifier+'/ack',{})

    def ota(self):
        return self.request('/api/capture-device/ota')

    def ota_report(self, body):
        return self.request('/api/capture-device/ota/report', body)

    def download_ota(self, dest, limit):
        if not isinstance(limit, int) or limit < 1 or limit > 32_000_000:
            raise ValueError('更新包超过大小限制')
        request=Request(self.url+'/api/capture-device/ota/package', headers=self.headers())
        digest=hashlib.sha256(); size=0
        try:
            with build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=120) as response:
                if getattr(response, 'status', 200) != 200:
                    raise ValueError('更新包下载被拒绝')
                with open(dest, 'wb') as handle:
                    while chunk := response.read(65536):
                        size += len(chunk)
                        if size > limit:
                            raise ValueError('更新包超过大小限制')
                        digest.update(chunk); handle.write(chunk)
        except ValueError:
            Path(dest).unlink(missing_ok=True)
            raise
        except Exception:
            Path(dest).unlink(missing_ok=True)
            raise ValueError('更新包下载失败') from None
        return size, digest.hexdigest()
