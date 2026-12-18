"""Offline verification of credential routing, including the outgoing HTTP headers."""

import os
import unittest
from unittest.mock import patch

from pgj.vlm import GLM_CHAT_ENDPOINT, VLMClient
from scripts.run_model_benchmark import make_client

try:
    from pgj.objective_service import Readers
except ModuleNotFoundError as exc:
    if exc.name not in ("cv2", "numpy"):
        raise
    Readers = None


class GlmKeyTests(unittest.TestCase):
    def setUp(self):
        for module in ("pgj.vlm", "scripts.run_model_benchmark"):
            self.enterContext(patch(module + ".load_dotenv"))
        if Readers:
            self.enterContext(patch("pgj.objective_service.load_dotenv"))
        self.enterContext(patch.dict(os.environ, {
            "PGJ_VLM_ENDPOINT": GLM_CHAT_ENDPOINT,
            "PGJ_VLM_MODEL": "glm-5.3-flash",
            "PGJ_VLM_API_KEY": "default",
            "PGJ_GLM_API_KEY": "legacy",
            "PGJ_GLM_CY_API_KEY": " cy ",
            "PGJ_DEEPSEEK_KEY": "deepseek",
        }, clear=True))
        http = self.enterContext(patch("pgj.vlm.httpx.Client"))
        self.post = http.return_value.__enter__.return_value.post
        self.post.return_value.json.return_value = {
            "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
            "usage": {},
        }

    @unittest.skipUnless(Readers, "requires the optional capture dependencies")
    def test_three_readers_and_benchmark_send_cy_but_ocr_sends_legacy(self):
        readers = Readers.from_env()
        for reader in readers.clients:
            for client in (reader, make_client(reader.model), VLMClient(model=reader.model)):
                client.call_json(system_prompt="json", user_text="test")
                self.assertEqual(self.post.call_args.args[0], GLM_CHAT_ENDPOINT)
                self.assertEqual(self.post.call_args.kwargs["headers"]["Authorization"], "Bearer cy")
        readers.digit_ocr.layout(b"test")
        self.assertEqual(self.post.call_args.kwargs["headers"]["Authorization"], "Bearer legacy")

    def test_glm_roles_and_provider_isolation(self):
        for role in ("LOCATOR", "DRAFTER"):
            os.environ[f"PGJ_{role}_MODEL"] = "glm-4.6v-flashx"
            os.environ[f"PGJ_{role}_ENDPOINT"] = GLM_CHAT_ENDPOINT + "/"
            os.environ[f"PGJ_{role}_API_KEY"] = role
        self.assertEqual(VLMClient.for_display_locator().api_key, "cy")
        self.assertEqual(VLMClient.for_drafter().api_key, "cy")
        os.environ.update(
            PGJ_LOCATOR_MODEL="qwen3-vl-plus", PGJ_LOCATOR_ENDPOINT="https://example.invalid",
            PGJ_DRAFTER_MODEL="MiniMax-M4", PGJ_DRAFTER_ENDPOINT="https://api.minimaxi.com/v1/chat/completions",
        )
        self.assertEqual(VLMClient.for_display_locator().api_key, "LOCATOR")
        self.assertEqual(VLMClient.for_drafter().api_key, "DRAFTER")
        self.assertEqual(make_client("deepseek-flash").api_key, "deepseek")
        self.assertEqual(make_client("glm-ocr").api_key, "legacy")
        self.assertEqual(make_client("glm-4.6v-flash").api_key, "legacy")
        self.assertEqual(make_client("qwen3-vl-plus").api_key, "default")
        self.assertEqual(VLMClient(api_key="explicit").api_key, "explicit")
        for endpoint in ("https://open.bigmodel.cn.example.invalid/api/paas/v4/chat/completions",
                         GLM_CHAT_ENDPOINT.replace("https:", "http:"), GLM_CHAT_ENDPOINT + "?custom"):
            self.assertEqual(VLMClient(endpoint=endpoint).api_key, "default")
            with self.assertRaisesRegex(ValueError, "PGJ_GLM_CY_API_KEY"):
                VLMClient(endpoint=endpoint, key_env="PGJ_GLM_CY_API_KEY")
        for name in ("PGJ_GLM_CY_API_KEY", "pgj_glm_cy_api_key"):
            with self.assertRaisesRegex(ValueError, "PGJ_GLM_CY_API_KEY"):
                VLMClient(model="glm-ocr", key_env=name)

    def test_legacy_installation_and_explicitly_empty_cy(self):
        del os.environ["PGJ_GLM_CY_API_KEY"]
        self.assertEqual(make_client("glm-4.6v").api_key, "legacy")
        if Readers:
            self.assertEqual({r.api_key for r in Readers.from_env().clients}, {"legacy"})
        self.assertEqual(VLMClient().api_key, "default")
        self.assertEqual(VLMClient.for_drafter().api_key, "legacy")
        os.environ["PGJ_GLM_CY_API_KEY"] = " "
        with self.assertRaisesRegex(ValueError, "PGJ_GLM_CY_API_KEY"):
            make_client("glm-4.6v")
        self.post.assert_not_called()

    def test_cy_is_never_borrowed_for_missing_ocr_key(self):
        del os.environ["PGJ_GLM_API_KEY"]
        self.assertEqual(make_client("glm-4.6v").api_key, "cy")
        self.assertEqual(VLMClient.for_drafter().api_key, "cy")
        if Readers:
            with self.assertRaisesRegex(ValueError, "PGJ_GLM_API_KEY"):
                Readers.from_env()
        self.post.assert_not_called()
