"""Resolve paper identity against a fixed class without guessing handwriting."""
import re
import hashlib
import json


IDENTITY_VERSION = 'blue-stamp-number-v2'


def roster_digest(students):
    values=sorted((dict(id=s['id'],number=s['number']) for s in students),key=lambda s:s['id'])
    return hashlib.sha256(json.dumps(values,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def validate_marks(document, *, require_blue_stamp=False):
    if not isinstance(document, dict) or set(document) != {'marks'} or not isinstance(document['marks'], list):
        raise ValueError('学号识别输出格式无效')
    if len(document['marks']) > 8:
        raise ValueError('学号标记过多')
    marks = []
    for mark in document['marks']:
        if not isinstance(mark, dict):
            raise ValueError('学号标记格式无效')
        marker = 'blue_stamp' if 'blue_stamp' in mark else 'circled'
        if require_blue_stamp and marker != 'blue_stamp':
            raise ValueError('新采集须明确报告蓝色数字印章')
        if (set(mark) != {'corner', 'number', 'clear', marker}
                or mark['corner'] not in ('top_left', 'top_right')
                or type(mark['clear']) is not bool or type(mark[marker]) is not bool
                or not isinstance(mark['number'], str)
                or len(mark['number']) > 12):
            raise ValueError('学号标记格式无效')
        # Do not repair O/0, I/1, 3/8, or extract digits out of free text.
        if mark['clear'] and not re.fullmatch(r'[0-9]{1,12}', mark['number']):
            raise ValueError('清晰学号须为完整数字')
        if marker == 'blue_stamp' and mark['clear'] and (
                not re.fullmatch(r'[0-9]{2}', mark['number']) or mark['number'] == '00'):
            raise ValueError('蓝色学号章须为01–99的完整两位数字')
        marks.append(dict(mark))
    return {'marks': marks}


def number_key(value):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9]{1,12}', value):
        return None
    return value.lstrip('0') or '0'


def resolve_identity(document, students):
    """Model certainty is a gate, not a calibrated probability or proof of accuracy."""
    document = validate_marks(document)
    marks = document['marks']
    if not marks:
        return dict(state='review', reason='missing_mark', student_id=None, number=None)
    # D32: accept either clearly read front-side mark; ignore an unclear
    # opposite-corner show-through. Two clear but different marks still conflict.
    clear = [m for m in marks if m['clear'] and m.get('blue_stamp', m.get('circled', False))]
    if not clear:
        return dict(state='review', reason='unclear_mark', student_id=None, number=None)
    numbers = {number_key(m['number']) for m in clear}
    if len(numbers) != 1:
        return dict(state='review', reason='conflicting_marks', student_id=None, number=None)
    number = next(iter(numbers))
    candidates = [s for s in students if number_key(s.get('number')) == number]
    if len(candidates) != 1:
        return dict(state='review', reason='unknown_number' if not candidates else 'ambiguous_roster',
                    student_id=None, number=number)
    reason = 'blue_stamp_number' if any(m.get('blue_stamp') for m in clear) else 'circled_number'
    return dict(state='resolved', reason=reason, student_id=candidates[0]['id'],
                number=candidates[0]['number'])
