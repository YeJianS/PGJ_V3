"""Shared image capacity policy for collector, backend and V2 infrastructure."""
import hashlib
import io
from PIL import Image, ImageOps


MAX_BYTES = 500_000
PROFILE = 'jpeg-under500-v3'


class ImagePolicyError(ValueError):
    pass


def require_small(raw):
    if not isinstance(raw, bytes) or not 0 < len(raw) < MAX_BYTES:
        raise ImagePolicyError('每张图片必须小于500,000字节，请更新采集端后重新拍摄')
    return raw


def _as_bytes(raw):
    if isinstance(raw, memoryview):
        raw = raw.tobytes()
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        raise ImagePolicyError('image is empty')
    return bytes(raw)


def transmit(raw):
    """Bytes that may leave the process. An already-small PNG or JPEG is unchanged."""
    raw = _as_bytes(raw)
    if len(raw) < MAX_BYTES and (raw.startswith(b'\x89PNG\r\n\x1a\n') or raw.startswith(b'\xff\xd8')):
        return raw, ('image/png' if raw.startswith(b'\x89PNG') else 'image/jpeg')
    stored = encode(raw)
    return stored, ('image/png' if stored.startswith(b'\x89PNG') else 'image/jpeg')


def for_display(raw, media):
    """Keep a small image. An oversized file stays on disk; only this copy is encoded."""
    raw = _as_bytes(raw)
    if len(raw) < MAX_BYTES:
        return raw, media
    return transmit(raw)


def encode_raster(image):
    """Encode a derived raster. Callers must bind coordinates to the returned bytes."""
    buffer = io.BytesIO()
    image.save(buffer, 'PNG')
    return encode(buffer.getvalue())


def encode(raw, *, allow_resize=True, force_jpeg=False, progressive_fallback=False):
    """Keep full framing, normalize orientation, and never emit an oversized image.

    Small normalized PNG/JPEG bytes are stable for event hashing and retry. Try
    original dimensions first; the only fallback sizes are bounded and explicit.
    Consumers binding coordinates must inspect the returned dimensions, not raw.
    """
    with Image.open(io.BytesIO(raw)) as source:
        source.load()
        orientation = source.getexif().get(274, 1)
        if (len(raw) < MAX_BYTES and orientation == 1 and source.format in ('PNG', 'JPEG')
                and (not force_jpeg or source.format == 'JPEG')):
            return raw
        image = ImageOps.exif_transpose(source)
        if 'A' in image.getbands():
            background = Image.new('RGB', image.size, 'white')
            background.paste(image, mask=image.getchannel('A'))
            image = background
        else:
            image = image.convert('RGB')
    sizes = [image.size]
    if allow_resize:
        for edge in (2600, 2400):
            if max(image.size) > edge:
                ratio = edge / max(image.size)
                sizes.append(tuple(max(1, round(n * ratio)) for n in image.size))
    for size in sizes:
        candidate = image if image.size == size else image.resize(size, Image.Resampling.LANCZOS)
        attempts = [(85, False), (80, False), (75, False)]
        if progressive_fallback and size == sizes[-1]:
            # Only after every baseline attempt failed. Change scan order,
            # keeping the final candidate's pixels, quantization and 4:4:4.
            attempts.append((75, True))
        for quality, progressive in attempts:
            output = io.BytesIO()
            candidate.save(output, 'JPEG', quality=quality, optimize=True,
                           subsampling=0, progressive=progressive)
            encoded = output.getvalue()
            if len(encoded) < MAX_BYTES:
                return encoded
    raise ImagePolicyError('图片在清晰度下限内无法压至500KB，未保存或上传，请检查拍摄内容')


def provenance(before, after):
    """Explicit dimensions/hash relation for import and capture manifests."""
    def metadata(raw):
        with Image.open(io.BytesIO(raw)) as image:
            return dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                        width=image.width, height=image.height, orientation=image.getexif().get(274, 1))
    return dict(profile=PROFILE, source=metadata(before), stored=metadata(after),
                transform='exif-normalize-then-uniform-resize', cropped=False)
