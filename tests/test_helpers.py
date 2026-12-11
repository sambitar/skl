"""Tests for the one-shot run_skill helper."""

import tempfile
import unittest
from pathlib import Path

from skl import Completion, Runtime, Usage, run_skill


class FakeProvider:
    model = "fake"

    def __init__(self, reply="answer"):
        self.reply = reply
        self.calls = []

    def complete(
        self,
        *,
        system,
        user,
        model=None,
        name=None,
        response_format=None,
        history=None,
    ):
        self.calls.append(user)
        return Completion(
            text=self.reply,
            model="fake",
            usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )


class HelperTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.folder = Path(self._temp.name)
        skills = self.folder / "skills"
        skills.mkdir()
        (skills / "writer.md").write_text("Write.", encoding="utf-8")

    def tearDown(self):
        self._temp.cleanup()

    def test_run_skill_one_shot(self):
        provider = FakeProvider("answer")
        result = run_skill(
            "writer", "hello", folder=self.folder, provider=provider
        )
        self.assertEqual(result.text, "answer")
        self.assertEqual(provider.calls, ["hello"])

    def test_run_skill_can_reuse_a_runtime(self):
        provider = FakeProvider("answer")
        runtime = Runtime(self.folder, provider=provider)
        try:
            result = run_skill("writer", "hello", runtime=runtime)
            again = runtime.ask("writer", "again")
        finally:
            runtime.close()
        self.assertEqual(result.text, "answer")
        self.assertEqual(again.text, "answer")


if __name__ == "__main__":
    unittest.main()
