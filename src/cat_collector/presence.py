"""Conservative local empty-table detector. Calibration and real-device QA are required."""
from dataclasses import dataclass
import math

from PIL import Image, ImageChops, ImageStat


@dataclass(frozen=True)
class Observation:
    state: str  # empty / occupied / unknown
    changed_fraction: float = 0
    reason: str = ''


class PresenceDetector:
    def __init__(self, roi=(0, 0, 1, 1), difference=25, empty_fraction=.02, occupied_fraction=.18):
        if len(roi) != 4 or not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1):
            raise ValueError('拍摄区坐标无效')
        self.roi = roi
        self.difference = difference
        self.empty_fraction = empty_fraction
        self.occupied_fraction = occupied_fraction
        self.baseline = None
        self.last_seq = None
        self.last_received = None
        self.source_shape = None

    def thumbnail(self, image):
        w, h = image.size
        x1, y1, x2, y2 = self.roi
        return image.convert('RGB').crop((int(x1*w), int(y1*h), int(x2*w), int(y2*h))).resize((160, 120))

    def calibrate(self, image):
        thumb = self.thumbnail(image)
        # An untextured/black/white frame cannot positively identify the empty surface.
        # Fine fabric texture disappears when reduced to 160x120; validate the
        # source texture, while keeping the reduced baseline for noise tolerance.
        if max(ImageStat.Stat(image.convert('RGB')).stddev) < 8:
            raise ValueError('台面特征不足或画面异常，请确认空台、照明和识别标记')
        self.baseline = thumb
        self.source_shape = image.size
        self.last_seq = self.last_received = None

    def observe(self, image, sequence, received_at, now):
        if not all(math.isfinite(v) for v in (received_at, now)) or now-received_at > .5 or received_at > now:
            return Observation('unknown', reason='预览已过期')
        if self.last_seq is not None and (sequence <= self.last_seq or received_at <= self.last_received):
            return Observation('unknown', reason='预览未更新')
        self.last_seq, self.last_received = sequence, received_at
        if self.baseline is None:
            return Observation('unknown', reason='尚未校准空台')
        if image.size != self.source_shape:
            return Observation('unknown', reason='预览尺寸变化，请重新校准')
        thumb = self.thumbnail(image)
        stat = ImageStat.Stat(thumb)
        if max(stat.mean) < 8 or min(stat.mean) > 248:
            return Observation('unknown', reason='预览过暗或过曝')
        # Compare all channels: the maximum difference catches colored covers, too.
        bands = ImageChops.difference(self.baseline, thumb).split()
        diff = ImageChops.lighter(ImageChops.lighter(bands[0], bands[1]), bands[2])
        histogram = diff.histogram()
        fraction = sum(histogram[self.difference+1:]) / (160*120)
        if fraction <= self.empty_fraction:
            return Observation('empty', fraction, '空台特征匹配')
        if fraction >= self.occupied_fraction:
            return Observation('occupied', fraction, '拍摄区被遮挡')
        return Observation('unknown', fraction, '部分遮挡，暂不切换身份')
