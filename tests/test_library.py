"""Tests for the embeddable library surface (no HTTP)."""

import asyncio
import io
import json
import tempfile
import threading
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import skl
from skl import Agent, Completion, Runtime, Skill, SkillHandle, Usage
from skl.errors import BatchAskError, BudgetExceeded


class FakeProvider:
    """A Provider that records calls and returns deterministic text."""

    model = "fake"

    def __init__(self, reply=None):
        self.reply = reply or (lambda name, system, user: f"{name}:{user}")
        self.calls = []

    def complete(self, *, system, user, model=None, name=None, response_format=None):
        self.calls.append(
            {
                "system": system,
                "user": user,
                "model": model,
                "name": name,
                "response_format": response_format,
            }
        )
        return Completion(
            text=self.reply(name, system, user),
            model=model or self.model,
            usage=Usage(prompt_tokens=1, completion_tokens=2, total_tokens=3),
        )


class RuntimeTests(unittest.TestCase):
    def test_ask_returns_typed_result_and_usage(self):
        provider = FakeProvider()
        with tempfile.TemporaryDirectory() as directory:
            with Runtime(directory, provider=provider) as runtime:
                runtime.register(
                    Skill(name="writer", instructions="INSTRUCTIONS")
                )

                result = runtime.ask("writer", "hello")

                self.assertEqual(result.text, "writer:hello")
                self.assertEqual(result.skill, "writer")
                self.assertEqual(result.usage.total_tokens, 3)
                self.assertEqual(runtime.requests_used, 1)
                self.assertEqual(runtime.requests_remaining, 19)
                self.assertEqual(provider.calls[0]["system"], "INSTRUCTIONS")
                self.assertEqual(provider.calls[0]["user"], "hello")

    def test_agent_loads_markdown_frontmatter(self):
        provider = FakeProvider()
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            skills = folder / "skills"
            skills.mkdir()
            (skills / "writer.md").write_text(
                "\n".join(
                    [
                        "---",
                        "name: writer",
                        "version: 1.2.0",
                        "model: special-model",
                        "description: Writes things.",
                        "---",
                        "You write.",
                        "",
                    ]
                ),
                encoding="utf-8",
            )

            with Runtime(folder, provider=provider) as runtime:
                writer = runtime.agent("writer")

                self.assertEqual(writer.version, "1.2.0")
                self.assertEqual(writer.skill.description, "Writes things.")
                result = writer.run("hi")

                self.assertEqual(result.text, "writer:hi")
                self.assertEqual(provider.calls[-1]["model"], "special-model")
                self.assertEqual(provider.calls[-1]["system"], "You write.")

    def test_ask_many_runs_concurrently_and_preserves_order(self):
        barrier = threading.Barrier(2)

        def reply(name, system, user):
            barrier.wait(timeout=2)
            return f"{name}:{user}"

        provider = FakeProvider(reply)
        with tempfile.TemporaryDirectory() as directory:
            with Runtime(directory, provider=provider) as runtime:
                runtime.register(Skill(name="a", instructions="A"))
                runtime.register(Skill(name="b", instructions="B"))

                results = runtime.ask_many([("a", "1"), ("b", "2")])

                self.assertEqual([result.text for result in results], ["a:1", "b:2"])
                self.assertEqual(runtime.requests_used, 2)

    def test_ask_many_reports_failed_indexes(self):
        def reply(name, system, user):
            if user == "bad":
                raise RuntimeError("boom")
            return "ok"

        provider = FakeProvider(reply)
        with tempfile.TemporaryDirectory() as directory:
            with Runtime(directory, provider=provider) as runtime:
                runtime.register(Skill(name="a", instructions="A"))
                runtime.register(Skill(name="b", instructions="B"))

                with self.assertRaises(BatchAskError) as error:
                    runtime.ask_many([("a", "fine"), ("b", "bad")])

                self.assertEqual(
                    [index for index, _ in error.exception.failures], [1]
                )
                self.assertIn(
                    "agent b failed: boom",
                    str(error.exception.failures[0][1]),
                )

    def test_budget_is_enforced_per_runtime(self):
        provider = FakeProvider()
        with tempfile.TemporaryDirectory() as directory:
            with Runtime(directory, provider=provider, max_requests=1) as runtime:
                runtime.register(Skill(name="writer", instructions="W"))
                runtime.ask("writer", "one")

                with self.assertRaises(BudgetExceeded):
                    runtime.ask("writer", "two")
                self.assertEqual(runtime.requests_remaining, 0)

    def test_close_stops_the_runtime(self):
        provider = FakeProvider()
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory, provider=provider)
            runtime.register(Skill(name="writer", instructions="W"))
            runtime.ask("writer", "one")
            runtime.close()

            with self.assertRaises(skl.SklError):
                runtime.ask("writer", "two")
            self.assertEqual(runtime._workers, {})

    def test_skill_alias_is_deprecated_but_still_works(self):
        provider = FakeProvider()
        with tempfile.TemporaryDirectory() as directory:
            with Runtime(directory, provider=provider) as runtime:
                runtime.register(Skill(name="writer", instructions="W"))
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    handle = runtime.skill("writer")
                    result = handle.run("hi")

                self.assertEqual(result.text, "writer:hi")
                self.assertTrue(
                    any(
                        issubclass(item.category, DeprecationWarning)
                        for item in caught
                    )
                )

    def test_agent_is_public_and_skill_handle_is_an_alias(self):
        self.assertIs(skl.Agent, Agent)
        self.assertIs(SkillHandle, Agent)

    def test_async_agent_run(self):
        provider = FakeProvider()
        with tempfile.TemporaryDirectory() as directory:
            with Runtime(directory, provider=provider) as runtime:
                runtime.register(Skill(name="writer", instructions="W"))
                result = asyncio.run(runtime.agent("writer").arun("hi"))

        self.assertEqual(result.text, "writer:hi")


class ProviderTests(unittest.TestCase):
    def test_deepseek_provider_sends_messages_and_parses_usage(self):
        captured = {}

        def fake_urlopen(request, timeout):
            captured["payload"] = json.loads(request.data.decode("utf-8"))
            captured["timeout"] = timeout
            reply = {
                "model": "model-x",
                "choices": [{"message": {"content": "hi"}}],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 4,
                    "total_tokens": 7,
                },
            }
            return io.BytesIO(json.dumps(reply).encode("utf-8"))

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            provider = skl.DeepSeekProvider("key", model="model-x")
            completion = provider.complete(system="S", user="U", name="n")

        self.assertEqual(completion.text, "hi")
        self.assertEqual(completion.model, "model-x")
        self.assertEqual(completion.usage.total_tokens, 7)
        self.assertEqual(captured["payload"]["model"], "model-x")
        self.assertEqual(captured["payload"]["messages"][0]["content"], "S")
        self.assertEqual(captured["payload"]["messages"][1]["content"], "U")
        self.assertEqual(
            captured["payload"]["thinking"], {"type": "disabled"}
        )
        self.assertEqual(captured["timeout"], 120.0)


if __name__ == "__main__":
    unittest.main()
