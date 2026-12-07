"""One classroom collector. After a pull, edit config/classroom.json on that machine."""
import json
import re
from pathlib import Path

DEVICE_ID = 'pgj-classroom-collector'
TOKEN_PATTERN = re.compile(r'[A-Za-z0-9@._-]{8,100}')


def classroom_token(value):
    token = str(value or '').strip()
    if not TOKEN_PATTERN.fullmatch(token):
        raise ValueError('采集凭证格式无效')
    return token


def classroom_path():
    return Path(__file__).resolve().parents[2] / 'config' / 'classroom.json'


def load_classroom():
    path = classroom_path()
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding='utf-8'))
    url = str(data.get('url') or '').strip()
    class_id = str(data.get('class_id') or '').strip()
    if not url or not class_id:
        raise ValueError('config/classroom.json 需要 url 和 class_id')
    return dict(url=url, class_id=class_id, token=classroom_token(data.get('token')))


def install_connection(root):
    classroom = load_classroom()
    if not classroom:
        return None
    path = Path(root) / 'capture-connection.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(classroom, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)
    return path
