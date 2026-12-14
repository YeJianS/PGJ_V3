"""Offline checks for the optional DeepSeek grading client."""

import os
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import httpx

from pgj.time_utils import BEIJING_TZ
from pgj.vlm import VLMClient, estimate_cost_cny
from scripts.run_model_benchmark import make_client


class DeepSeekTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("pgj.vlm.load_dotenv"))
        self.enterContext(patch("scripts.run_model_benchmark.load_dotenv"))
        self.enterContext(patch.dict(os.environ, {
            "PGJ_VLM_ENDPOINT": "https://example.invalid/chat/completions",
            "PGJ_VLM_MODEL": "glm-5.3-flash",
            "PGJ_VLM_API_KEY": "default-test-key",
            "PGJ_DEEPSEEK_KEY": "flash-test-key",
        }, clear=True))
        http = self.enterContext(patch("pgj.vlm.httpx.Client"))
        self.post = http.return_value.__enter__.return_value.post

    def test_benchmark_client_is_isolated(self):
        main = VLMClient()
        for client in (VLMClient.for_deepseek_flash(), make_client("deepseek-flash")):
            self.assertEqual(client.endpoint, "https://api.deepseek.com/chat/completions")
            self.assertEqual(client.api_key, "flash-test-key")
            self.assertEqual(client.model, "deepseek-flash")
        for client in (main, VLMClient.for_display_locator(), VLMClient.for_drafter()):
            self.assertEqual(client.model, "glm-5.3-flash")
            self.assertEqual(client.api_key, "default-test-key")

    def test_invalid_config_never_falls_back_to_other_credentials(self):
        os.environ["PGJ_DEEPSEEK_KEY"] = " "
        with self.assertRaisesRegex(ValueError, "PGJ_DEEPSEEK_KEY"):
            make_client("deepseek-flash")
        self.post.assert_not_called()

    @patch("pgj.vlm.beijing_now", return_value=datetime(2026, 12, 13, 10, tzinfo=BEIJING_TZ))
    def test_image_json_and_text_thinking_and_cached_cost(self, _now):
        self.post.return_value.json.return_value = {
            "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1000, "prompt_cache_hit_tokens": 500, "completion_tokens": 100},
        }
        client = VLMClient.for_deepseek_flash()
        result = client.call_json(system_prompt="JSON", user_text="read", image_bytes=b"test")
        payload = self.post.call_args.kwargs["json"]
        self.assertEqual(payload["messages"][1]["content"][0]["type"], "image_url")
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertEqual(payload["thinking"], {"type": "disabled"})
        self.assertEqual(result.usage.prompt_cache_hit_tokens, 500)
        self.assertEqual(result.usage.estimated_cost_cny, 0.00091)
        client.call_json(system_prompt="JSON", user_text="grade", enable_thinking=True)
        self.assertEqual(self.post.call_args.kwargs["json"]["thinking"], {"type": "enabled"})

    def test_beijing_weekday_peak_boundaries_and_other_models(self):
        for hour, multiplier in ((8, 1), (9, 2), (12, 1), (14, 2), (18, 1)):
            utc = datetime(2026, 12, 14, hour - 8, tzinfo=timezone.utc)
            cost = estimate_cost_cny("deepseek-flash", 1000, 100, cached_tokens=500, at=utc)
            self.assertEqual(cost, multiplier * 0.00091)
        self.assertEqual(estimate_cost_cny("glm-5.3-flash", 1000, 100), 0.00011)

    def test_timeout_not_retried(self):
        self.post.side_effect = httpx.ReadTimeout("test")
        with self.assertRaises(httpx.ReadTimeout):
            VLMClient.for_deepseek_flash().call_json(system_prompt="JSON", user_text="grade")
        self.post.assert_called_once()
