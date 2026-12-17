import sys
import types
import unittest


def _install_stub_clients():
    for name in ("anthropic", "backoff", "openai", "tiktoken", "PIL", "PIL.Image"):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            if name == "backoff":
                mod.on_exception = lambda *a, **kw: (lambda fn: fn)
                mod.expo = object()
            else:
                mod.RateLimitError = Exception
                mod.APITimeoutError = Exception
                mod.InternalServerError = Exception
            sys.modules[name] = mod


_install_stub_clients()

from ai_scientist.llm import extract_json_between_markers  # noqa: E402
from ai_scientist.vlm import extract_json_between_markers as vlm_extract  # noqa: E402


class ExtractJsonBetweenMarkersV2Test(unittest.TestCase):
    def test_vlm_shares_llm_extractor(self):
        self.assertIs(vlm_extract, extract_json_between_markers)

    def test_extracts_nested_json_without_markdown_fences(self):
        raw = 'Review output:\n{"Summary": "ok", "Scores": {"Soundness": 3, "Clarity": 4}}\nEnd.'
        self.assertEqual(
            extract_json_between_markers(raw),
            {"Summary": "ok", "Scores": {"Soundness": 3, "Clarity": 4}},
        )

    def test_extracts_case_insensitive_fenced_json(self):
        raw = '```JSON\n{"Img_review": {"quality": 5}}\n```'
        self.assertEqual(extract_json_between_markers(raw), {"Img_review": {"quality": 5}})

    def test_handles_none_and_empty(self):
        self.assertIsNone(extract_json_between_markers(None))
        self.assertIsNone(extract_json_between_markers("   "))


if __name__ == "__main__":
    unittest.main()
