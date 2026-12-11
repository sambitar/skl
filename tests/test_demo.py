"""Tests for the reference notes demo (no Flask required for the core)."""

import json
import os
import unittest
from unittest.mock import patch

from skl import PracticeProvider, Runtime

from examples.notes_app import app as notes_app
from examples.notes_app.demo import (
    DemoProvider,
    FOLDER,
    ImprovedNote,
    build_runtime,
    improve_note,
)

FLASK_AVAILABLE = notes_app.Flask is not None


class DemoProviderTests(unittest.TestCase):
    def test_structured_reply_is_valid_json(self):
        completion = DemoProvider().complete(
            system="S",
            user="teh cat sat",
            response_format={"type": "json_object"},
        )
        payload = json.loads(completion.text)
        self.assertIn("teh cat sat", payload["text"])
        self.assertTrue(payload["changes"])

    def test_plain_reply_without_json_mode(self):
        completion = DemoProvider().complete(system="S", user="hello")
        self.assertEqual(completion.text, "[demo] hello")

    def test_structured_reply_understands_typed_json_input(self):
        completion = DemoProvider().complete(
            system="S",
            user='{"note": "teh cat sat"}',
            response_format={"type": "json_object"},
        )
        payload = json.loads(completion.text)
        self.assertTrue(payload["text"].startswith("teh cat sat"))
        self.assertNotIn('{"note"', payload["text"])

    def test_build_runtime_falls_back_to_demo_provider_without_key(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}):
            runtime = build_runtime()
        try:
            self.assertIsInstance(runtime.provider, DemoProvider)
        finally:
            runtime.close()

    def test_improve_note_returns_a_validated_dataclass(self):
        runtime = build_runtime(provider=DemoProvider())
        try:
            result = improve_note(runtime, "teh cat sat")
        finally:
            runtime.close()

        self.assertIsInstance(result, ImprovedNote)
        self.assertIn("teh cat sat", result.text)
        self.assertTrue(result.changes)


@unittest.skipUnless(FLASK_AVAILABLE, "Flask is not installed")
class NotesAppTests(unittest.TestCase):
    def test_improve_then_save_flow(self):
        runtime = build_runtime(provider=DemoProvider())
        client = notes_app.create_app(runtime).test_client()
        try:
            self.assertEqual(client.get("/").status_code, 200)

            response = client.post("/improve", data={"note": "teh cat sat"})
            self.assertEqual(response.status_code, 200)
            self.assertIn(b"teh cat sat", response.data)

            response = client.post(
                "/save", data={"text": "The cat sat."}
            )
            self.assertEqual(response.status_code, 302)
            self.assertIn(b"The cat sat.", client.get("/").data)
        finally:
            runtime.close()

    def test_contract_failure_is_shown_to_the_user(self):
        runtime = Runtime(FOLDER, provider=PracticeProvider())
        client = notes_app.create_app(runtime).test_client()
        try:
            response = client.post("/improve", data={"note": "x"})
            self.assertEqual(response.status_code, 400)
            self.assertIn(b"did not match the contract", response.data)
        finally:
            runtime.close()


if __name__ == "__main__":
    unittest.main()
