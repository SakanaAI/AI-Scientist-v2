import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from ai_scientist.vlm import (
    create_client,
    get_batch_responses_from_vlm,
    get_response_from_vlm,
)


class RecordingClient:
    def __init__(self, contents):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self._contents = contents
        self._model = None

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        self._model = kwargs["model"]
        return SimpleNamespace(
            model=self._model,
            created=1,
            usage=SimpleNamespace(completion_tokens_details=None),
            choices=[
                SimpleNamespace(message=SimpleNamespace(content=content))
                for content in self._contents
            ],
        )


class GeminiVlmTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.image_path = str(Path(cls.temp_dir.name) / "figure.png")
        Image.new("RGB", (8, 8), color="white").save(cls.image_path)

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def test_get_response_from_vlm_routes_gemini_with_images(self):
        client = RecordingClient(["figure review"])

        content, history = get_response_from_vlm(
            "Review this figure",
            self.image_path,
            client,
            "gemini-2.5-flash",
            "You are a careful reviewer.",
        )

        self.assertEqual(content, "figure review")
        self.assertEqual(history[-1], {"role": "assistant", "content": content})
        self.assertEqual(client.calls[0]["model"], "gemini-2.5-flash")
        self.assertNotIn("seed", client.calls[0])
        request_content = client.calls[0]["messages"][1]["content"]
        self.assertEqual(
            request_content[0], {"type": "text", "text": "Review this figure"}
        )
        self.assertEqual(request_content[1]["type"], "image_url")
        self.assertTrue(
            request_content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        )

    def test_get_batch_responses_from_vlm_routes_gemini(self):
        client = RecordingClient(["first review", "second review"])

        contents, histories = get_batch_responses_from_vlm(
            "Review this figure",
            self.image_path,
            client,
            "gemini-2.5-flash",
            "You are a careful reviewer.",
            n_responses=2,
        )

        self.assertEqual(contents, ["first review", "second review"])
        self.assertEqual(len(histories), 2)
        self.assertEqual(client.calls[0]["n"], 2)
        self.assertNotIn("seed", client.calls[0])

    def test_create_client_uses_gemini_openai_compatible_endpoint(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with patch("ai_scientist.vlm.openai.OpenAI") as openai_client:
                client, model = create_client("gemini-2.5-flash")

        self.assertIs(client, openai_client.return_value)
        self.assertEqual(model, "gemini-2.5-flash")
        openai_client.assert_called_once_with(
            api_key="test-key",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )


if __name__ == "__main__":
    unittest.main()
