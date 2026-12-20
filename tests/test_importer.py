"""Reading an existing pipeline from source code: local checks around the model's conversion."""
import unittest

from rsi.importer import MAX_CHARS, ImportFailed, check_files, import_pipeline

SOURCE = [{"name": "graph.py", "text": "PROMPT = 'Summarize {text}'\ndef node(state): ..."}]
STEPS = [{"id": "summarize", "op": "llm", "sources": ["input"], "arg": "Summarize {text}\nPlaceholders: {text} = input.text"},
         {"id": "clean", "op": "code", "sources": ["summarize"], "arg": "def run(text):\n    return text.strip()\n"}]


class Reader:
    def __init__(self, *replies):
        self.replies, self.payloads = list(replies), []

    async def __call__(self, role, payload):
        assert role == "IMPORT"
        self.payloads.append(payload)
        return self.replies.pop(0)


def reply(steps=STEPS, **extra):
    return {"pipeline": {"steps": steps}, "reason": "Summarizes a text.", "notes": ["kept the prompt verbatim", " "],
            "input_fields": [{"name": "text", "description": "the text to summarize"}, "junk"],
            "unsupported": [{"what": "temperature=0.2", "where": "graph.py", "effect": "not represented"}], **extra}


class ImportTest(unittest.IsolatedAsyncioTestCase):
    async def test_a_valid_conversion_is_returned_with_its_notes(self):
        call = Reader(reply())
        result = await import_pipeline(call, SOURCE)
        self.assertEqual(result["pipeline"], {"steps": STEPS})
        self.assertEqual((result["notes"], result["input_fields"]),
                         (["kept the prompt verbatim"], [{"name": "text", "description": "the text to summarize"}]))
        self.assertEqual(result["unsupported"], [{"what": "temperature=0.2", "where": "graph.py", "effect": "not represented"}])
        payload, = call.payloads
        self.assertEqual(payload["files"], SOURCE)
        self.assertIn("code", payload["allowed_operation_ids"])

    async def test_an_invalid_conversion_goes_back_once_with_the_reason(self):
        unsafe = [STEPS[0], {**STEPS[1], "arg": "import os\ndef run(text):\n    return os.getcwd()"}]
        call = Reader(reply(unsafe), reply())
        result = await import_pipeline(call, SOURCE)
        self.assertEqual(result["pipeline"], {"steps": STEPS})
        self.assertIn("may import only", call.payloads[1]["rejected_proposal"]["reason"])
        self.assertEqual(call.payloads[1]["rejected_proposal"]["pipeline"], {"steps": unsafe})
        with self.assertRaisesRegex(ImportFailed, "형식 검사를 통과하지 못했습니다"):
            await import_pipeline(Reader(reply(unsafe), reply([{"id": "x", "op": "tool", "sources": ["input"], "arg": ""}])), SOURCE)
        failing = [STEPS[0], {**STEPS[1], "tests": [{"args": [" a "], "expected": "b"}]}]
        with self.assertRaisesRegex(ImportFailed, "code tests failed"):
            await import_pipeline(Reader(reply(failing), reply(failing)), SOURCE)

    async def test_no_pipeline_and_malformed_replies(self):
        result = await import_pipeline(Reader({"pipeline": None, "reason": "No model call in these files."}), SOURCE)
        self.assertEqual((result["pipeline"], result["reason"]), (None, "No model call in these files."))
        for bad in ("text", {"pipeline": {"steps": STEPS}}, {"pipeline": None, "reason": " "}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ImportFailed, "형식에 맞게"):
                await import_pipeline(Reader(bad), SOURCE)

    def test_source_files_are_bounded(self):
        self.assertEqual(check_files([{"name": " a.py ", "text": "x"}]), [{"name": "a.py", "text": "x"}])
        for bad in ([], "x", [{"name": "a.py"}], [{"name": "", "text": "x"}], [{"name": "a", "text": " "}],
                    [{"name": str(i), "text": "x"} for i in range(13)], [{"name": "big", "text": "x" * (MAX_CHARS + 1)}]):
            with self.subTest(bad=str(bad)[:40]), self.assertRaises(ImportFailed):
                check_files(bad)


if __name__ == "__main__":
    unittest.main()


class ImportBudgetTest(unittest.IsolatedAsyncioTestCase):
    async def test_a_retried_request_still_leaves_the_corrected_proposal(self):
        import io
        import json
        import os
        from unittest.mock import patch
        from urllib.error import HTTPError
        from rsi.__main__ import import_model

        def answer(content):
            return {"model": "m", "status": "completed", "usage": {"input_tokens": 3, "output_tokens": 2},
                    "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(content)}]}]}

        async def no_sleep(_):
            pass
        replies = [HTTPError("https://x", 503, "busy", {"Retry-After": "0"}, io.BytesIO(b"{}")),
                   answer(reply([{"id": "broken"}])), answer(reply())]
        with patch.dict(os.environ, {"AZURE_OPENAI_ENDPOINT": "https://test.invalid", "AZURE_OPENAI_API_KEY": "k"}), \
                patch("rsi.model._post", side_effect=replies), patch("rsi.model.asyncio.sleep", no_sleep):
            result = await import_pipeline(import_model(None, "m"), SOURCE)
        self.assertEqual(result["pipeline"], {"steps": STEPS})
