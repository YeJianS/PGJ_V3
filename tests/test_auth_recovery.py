import json
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from PIL import Image

from cat_collector.automatic import AutomaticCapture
from cat_collector.czur import CzurSession, OnlineAuthUnavailable, OriginalTooLarge, store_encoded_original
from cat_images import ImagePolicyError


class AuthRecoveryTests(unittest.TestCase):
    def test_rejection_must_be_explicit_and_taskless(self):
        for method, data, message, retry in [
            ('capture.take', {}, 'Failed to read connection', True),
            ('capture.take', {'task_id': 1}, 'Failed to read connection', False),
            ('capture.get', {}, 'Failed to read connection', False),
            ('capture.take', {}, 'Invalid credentials', False),
        ]:
            sdk = CzurSession('.')
            sdk.ws = Mock()
            sdk.ws.recv.return_value = json.dumps(dict(
                id='1', code=1109, data=data, message='online auth request failed: ' + message))
            with self.assertRaises(RuntimeError) as err:
                sdk.call(method)
            self.assertEqual(isinstance(err.exception, OnlineAuthUnavailable), retry)

    def device(self):
        runtime = Mock(root=Path('.'), manual_class_unavailable=False)
        device = Mock(spec=['connect', 'close', 'next_frame', 'capture'])
        auto = AutomaticCapture(runtime, device_factory=lambda root: device)
        auto.log_exception = Mock()
        auto.speak = Mock()
        auto.stop_event.wait = Mock(return_value=False)
        frame = Image.new('RGB', (240, 180), 'white')
        auto.detector = Mock(source_shape=frame.size)
        auto.detector.observe.return_value.state = 'occupied'
        def frames():
            for t in range(20):
                yield frame, t
            auto.stop_event.set()
        device.next_frame.side_effect = frames()
        return auto, device

    def test_unavailable_class_interrupts_automatic_capture(self):
        auto, dev = self.device()
        auto.runtime.manual_class_unavailable = True
        auto.run()
        auto.runtime.begin_maintenance_capture.assert_not_called()
        dev.capture.assert_not_called()

    def test_transient_rejection_rechecks_stability_then_saves_once(self):
        auto, dev = self.device()
        dev.capture.side_effect = [OnlineAuthUnavailable(), object()]
        auto.runtime.stage_paper_capture.side_effect = lambda bundle: auto.stop_event.set()
        auto.run()
        self.assertEqual(dev.capture.call_count, 2)
        self.assertEqual(dev.next_frame.call_count, 6)
        auto.runtime.stage_paper_capture.assert_called_once()
        auto.runtime.fail_capture.assert_called_once()

    def test_retry_budget_includes_failed_reopens(self):
        auto, dev = self.device()
        dev.capture.side_effect = OnlineAuthUnavailable()
        dev.connect.side_effect = [None, OSError(), None, None]
        auto.run()
        self.assertEqual(auto.stop_event.wait.call_args_list, [call(5), call(15), call(30)])
        self.assertEqual(dev.capture.call_count, 3)
        self.assertEqual(auto.snapshot()['phase'], 'error')

    def test_unconfirmed_or_received_capture_never_retried(self):
        def received(identifier, save):
            save('original.jpg', 'time')
        for failure in (TimeoutError(), received):
            auto, dev = self.device()
            auto.runtime.save_raw_photo.side_effect = OnlineAuthUnavailable()
            dev.capture.side_effect = failure
            auto.run()
            dev.capture.assert_called_once()
            auto.stop_event.wait.assert_not_called()
            self.assertEqual(auto.snapshot()['phase'], 'error')

    def test_stop_cancels_reconnect(self):
        auto, dev = self.device()
        auto.stop_event.set()
        auto.stop_event.wait.return_value = True
        self.assertIsNone(auto.recover_auth(dev, 0))
        dev.connect.assert_not_called()

    def test_oversized_original_is_identified_only_before_storage(self):
        with patch('cat_images.encode', side_effect=ImagePolicyError('too large')) as encode, \
                patch('cat_collector.czur.save_bytes') as save:
            with self.assertRaises(OriginalTooLarge):
                store_encoded_original(b'frame', Path('unused'))
            encode.assert_called_once_with(b'frame', force_jpeg=True, progressive_fallback=True)
            save.assert_not_called()
        with patch('cat_images.encode', return_value=b'x'), \
                patch('cat_collector.czur.save_bytes', side_effect=ImagePolicyError('unknown')):
            with self.assertRaises(ImagePolicyError) as exc:
                store_encoded_original(b'frame', Path('unused'))
            self.assertNotIsInstance(exc.exception, OriginalTooLarge)

    def test_oversize_requires_clear_then_stable_replacement(self):
        auto, dev = self.device()
        auto.update('empty', 'ready', enabled=True)
        dev.capture_for_paging = Mock(side_effect=[OriginalTooLarge(), None])
        def frames():
            for t, state in enumerate(['occupied'] * 6 + ['empty', 'unknown', 'empty']
                                      + ['occupied'] * 3 + ['empty'] * 2 + ['occupied'] * 7):
                auto.detector.observe.return_value.state = state
                yield Image.new('RGB', (240, 180), 'white' if t < 3 or t >= 14 else 'silver'), t
                if 2 <= t <= 12:
                    self.assertEqual(auto.snapshot()['phase'], 'waiting_clear')
                    self.assertEqual(auto.snapshot()['count'], 0)
                    self.assertTrue(auto.snapshot()['enabled'])
                if t == 13:
                    self.assertIn('重拍', auto.snapshot()['message'])
                self.assertEqual(dev.capture_for_paging.call_count, int(t >= 2) + int(t >= 16))
            auto.stop_event.set()
        dev.next_frame.side_effect = frames()
        auto.run()
        self.assertTrue(auto.stop_event.is_set())
        auto.runtime.fail_capture.assert_called_once()
        dev.connect.assert_called_once()
        self.assertEqual(auto.snapshot()['count'], 1)
        auto.speak.assert_any_call('刚才未拍好，请重新放好作业本。')

    def test_unknown_policy_error_or_save_failure_still_stops(self):
        def received(identifier, save):
            save('original.jpg', 'time')
        for failure in (ImagePolicyError(), received):
            auto, dev = self.device()
            auto.runtime.save_raw_photo.side_effect = OriginalTooLarge()
            dev.capture.side_effect = failure
            auto.run()
            dev.capture.assert_called_once()
            self.assertEqual(auto.snapshot()['phase'], 'error')
