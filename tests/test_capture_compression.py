import io
import random
import unittest

from PIL import Image, JpegImagePlugin

from cat_images import MAX_BYTES, ImagePolicyError, encode


def noisy_frame(width, height):
    # A reproducible near-limit frame without using classroom photos.
    pixels = random.Random(123).randbytes(width * height)
    image = Image.frombytes('L', (width, height), pixels).convert('RGB')
    raw = io.BytesIO()
    image.save(raw, 'BMP')
    return image, raw.getvalue()


class CaptureCompressionTests(unittest.TestCase):
    def test_previous_success_is_byte_identical(self):
        _, raw = noisy_frame(800, 800)
        baseline = encode(raw, force_jpeg=True)
        self.assertEqual(encode(raw, force_jpeg=True, progressive_fallback=True), baseline)
        self.assertEqual(encode(baseline, force_jpeg=True, progressive_fallback=True), baseline)

    def test_progressive_rescues_frame_without_changing_decoded_pixels(self):
        image, raw = noisy_frame(2400, 385)
        baseline = io.BytesIO()
        image.save(baseline, 'JPEG', quality=75, optimize=True, subsampling=0)
        self.assertGreaterEqual(len(baseline.getvalue()), MAX_BYTES)
        with self.assertRaises(ImagePolicyError):
            encode(raw, force_jpeg=True)

        rescued = encode(raw, force_jpeg=True, progressive_fallback=True)
        self.assertLess(len(rescued), MAX_BYTES)
        with Image.open(baseline) as original, Image.open(io.BytesIO(rescued)) as stored:
            self.assertTrue(stored.info.get('progressive'))
            self.assertEqual(stored.size, image.size)
            self.assertEqual(JpegImagePlugin.get_sampling(stored), 0)
            self.assertEqual(stored.quantization, original.quantization)
            self.assertEqual(stored.tobytes(), original.tobytes())
        self.assertEqual(encode(rescued, force_jpeg=True, progressive_fallback=True), rescued)

    def test_still_oversized_does_not_lower_quality_or_exceed_cap(self):
        _, raw = noisy_frame(1024, 1024)
        with self.assertRaises(ImagePolicyError):
            encode(raw, force_jpeg=True, progressive_fallback=True)
