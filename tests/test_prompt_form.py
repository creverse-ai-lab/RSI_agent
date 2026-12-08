"""The prompt-form run parameter adds exactly one sentence to the roles that plan and write prompts."""
import asyncio
import json
import os
import unittest
from unittest.mock import patch

from rsi.__main__ import main
from rsi.model import PRESERVE_PROMPT_FORM, PROMPT_FORM_ROLES, ROLES, AzureModel

ENV = {"AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com", "AZURE_OPENAI_API_KEY": "unused"}


class PromptFormTest(unittest.TestCase):
    def test_preserve_adds_the_sentence_only_to_the_repair_roles(self):
        with patch.dict(os.environ, ENV):
            free, kept = AzureModel(max_calls=1), AzureModel(max_calls=1, prompt_form="preserve")
            with self.assertRaises(ValueError):
                AzureModel(max_calls=1, prompt_form="strict")
        self.assertEqual(PROMPT_FORM_ROLES, ("R6", "R7"))
        self.assertEqual((free.prompt_form, kept.prompt_form), ("free", "preserve"))
        for role in ROLES:
            with self.subTest(role=role):
                self.assertNotIn(PRESERVE_PROMPT_FORM, free.prompts[role])
                if role in PROMPT_FORM_ROLES:
                    self.assertEqual(kept.prompts[role], free.prompts[role].rstrip("\n") + "\n\n" + PRESERVE_PROMPT_FORM + "\n")
                else:
                    self.assertEqual(kept.prompts[role], free.prompts[role])
        self.assertEqual(PRESERVE_PROMPT_FORM.count("."), 1)  # a single English sentence
        self.assertTrue(PRESERVE_PROMPT_FORM.isascii())

    def test_the_sentence_reaches_the_request_instructions(self):
        sent = []

        def transport(endpoint, key, request, timeout):
            sent.append(request)
            return {"model": "gpt-6.1-sol", "status": "completed",
                    "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps({"edits": []})}]}],
                    "usage": {"input_tokens": 1, "output_tokens": 1}}

        async def ask(form, role):
            await AzureModel(max_calls=1, prompt_form=form)(role, {"mode": "patch"})

        with patch.dict(os.environ, ENV), patch("rsi.model._post", transport):
            for form, role in (("preserve", "R7"), ("free", "R7"), ("preserve", "R8")):
                asyncio.run(ask(form, role))
        self.assertEqual([request["instructions"].endswith(PRESERVE_PROMPT_FORM + "\n") for request in sent],
                         [True, False, False])

    def test_cli_accepts_only_the_two_forms(self):
        with patch("sys.argv", ["rsi", "run", "missing.json", "--prompt-form", "strict"]), self.assertRaises(SystemExit):
            main()


if __name__ == "__main__":
    unittest.main()
