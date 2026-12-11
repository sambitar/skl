"""Tests for streamed runs: events, repair, fallback, usage, budget."""

import io
import json
import tempfile
import unittest
from dataclasses import dataclass
from typing import List
from unittest.mock import patch

from skl import (
    BudgetExceeded,
    Completion,
    DeepSeekProvider,
    Runtime,
    Skill,
    StreamChunk,
    Usage,
)

TITLE_SCHEMA = {
    "type": "object",
    "properties": {"title": {"type": "string"}},
    "required": ["title"],
}


@dataclass
class Article:
    title: str
    tags: List[str]


class StreamProvider:
    model = "fake"

    def __init__(self, scripts):
        self.scripts = list(scripts)
        self.calls = []

    def complete(self, **kwargs):
        raise AssertionError("stream should have been used")

    def stream(
        self,
        *,
        system,
        user,
        model=None,
        name=None,
        response_format=None,
        history=None,
    ):
        self.calls.append(
            {
                "system": system,
                "user": user,
                "name": name,
                "response_format": response_format,
                "history": list(history or []),
            }
        )
        script = self.scripts.pop(0)
        for item in script:
            if isinstance(item, Exception):
                raise item
            if isinstance(item, StreamChunk):
                yield item
            else:
                yield StreamChunk(text=item, model="fake")


class CompleteOnlyProvider:
    model = "fake"

    def __init__(self):
        self.calls = 0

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
        self.calls += 1
        return Completion(
            text="whole response",
            model="fake",
            usage=Usage(1, 2, 3),
        )


def make_runtime(provider):
    directory = tempfile.TemporaryDirectory()
    runtime = Runtime(directory.name, provider=provider)
    runtime.register(Skill(name="writer", instructions="WRITE"))
    return directory, runtime


class StreamTests(unittest.TestCase):
    def test_stream_emits_started_deltas_and_finished(self):
        provider = StreamProvider([["Hel", "lo"]])
        directory, runtime = make_runtime(provider)
        try:
            events = list(runtime.agent("writer").stream("hi"))
        finally:
            runtime.close()
            directory.cleanup()

        self.assertEqual(
            [event.type for event in events],
            ["started", "delta", "delta", "finished"],
        )
        self.assertEqual("".join(e.text for e in events), "Hello")
        self.assertEqual(events[-1].result.text, "Hello")
        self.assertEqual(events[-1].result.attempts, 1)
        self.assertEqual(len(provider.calls), 1)

    def test_structured_stream_validates_final_text(self):
        provider = StreamProvider([['{"title": "Tea"}']])
        directory, runtime = make_runtime(provider)
        try:
            events = list(
                runtime.agent("writer").stream("hi", output=TITLE_SCHEMA)
            )
        finally:
            runtime.close()
            directory.cleanup()

        self.assertEqual(events[-1].type, "finished")
        self.assertEqual(events[-1].result.data, {"title": "Tea"})
        self.assertEqual(
            provider.calls[0]["response_format"], {"type": "json_object"}
        )

    def test_repair_event_and_second_attempt(self):
        provider = StreamProvider([['{"title": 5}'], ['{"title": "fixed"}']])
        directory, runtime = make_runtime(provider)
        try:
            events = list(
                runtime.agent("writer").stream("hi", output=TITLE_SCHEMA)
            )
        finally:
            runtime.close()
            directory.cleanup()

        types = [event.type for event in events]
        self.assertIn("repair", types)
        self.assertEqual(events[-1].type, "finished")
        self.assertEqual(events[-1].result.data, {"title": "fixed"})
        self.assertEqual(events[-1].result.attempts, 2)
        self.assertEqual(len(provider.calls), 2)
        self.assertIn("Validation error", provider.calls[1]["user"])

    def test_stream_failure_is_a_failed_event(self):
        provider = StreamProvider([[RuntimeError("boom")]])
        directory, runtime = make_runtime(provider)
        try:
            events = list(runtime.agent("writer").stream("hi"))
        finally:
            runtime.close()
            directory.cleanup()

        self.assertEqual(events[0].type, "started")
        self.assertEqual(events[-1].type, "failed")
        self.assertIn("agent writer failed: boom", str(events[-1].error))

    def test_fallback_to_complete_when_stream_is_missing(self):
        provider = CompleteOnlyProvider()
        directory, runtime = make_runtime(provider)
        try:
            events = list(runtime.agent("writer").stream("hi"))
        finally:
            runtime.close()
            directory.cleanup()

        self.assertEqual(events[-1].type, "finished")
        self.assertEqual(events[-1].result.text, "whole response")
        self.assertEqual(events[-1].result.usage.total_tokens, 3)
        self.assertEqual(
            [event.type for event in events],
            ["started", "delta", "finished"],
        )

    def test_stream_aggregates_usage_from_chunks(self):
        provider = StreamProvider(
            [
                [
                    StreamChunk(text="a", usage=Usage(1, 2, 3)),
                    StreamChunk(text="b", usage=Usage(2, 3, 5)),
                ]
            ]
        )
        directory, runtime = make_runtime(provider)
        try:
            events = list(runtime.agent("writer").stream("hi"))
        finally:
            runtime.close()
            directory.cleanup()

        usage = events[-1].result.usage
        self.assertEqual(usage.prompt_tokens, 3)
        self.assertEqual(usage.completion_tokens, 5)
        self.assertEqual(usage.total_tokens, 8)

    def test_budget_exhaustion_during_repair_is_a_failed_event(self):
        provider = StreamProvider([['{"title": 5}']])
        directory = tempfile.TemporaryDirectory()
        runtime = Runtime(
            directory.name, provider=provider, max_requests=1
        )
        runtime.register(Skill(name="writer", instructions="W"))
        try:
            events = list(
                runtime.agent("writer").stream("hi", output=TITLE_SCHEMA)
            )
        finally:
            runtime.close()
            directory.cleanup()

        self.assertEqual(events[-1].type, "failed")
        self.assertIsInstance(events[-1].error, BudgetExceeded)
        self.assertEqual(len(provider.calls), 1)

    def test_stream_history_is_forwarded(self):
        provider = StreamProvider([["ok"]])
        directory, runtime = make_runtime(provider)
        try:
            list(
                runtime.agent("writer").stream(
                    "hi", history=[("user", "before"), ("assistant", "reply")]
                )
            )
        finally:
            runtime.close()
            directory.cleanup()

        self.assertEqual(
            provider.calls[0]["history"],
            [("user", "before"), ("assistant", "reply")],
        )


class ProviderStreamTests(unittest.TestCase):
    def test_deepseek_stream_parses_sse_and_history(self):
        captured = {}
        sse = (
            'data: {"model":"m","choices":[{"delta":{"content":"Hel"}}]}\n\n'
            'data: {"model":"m","choices":[{"delta":{"content":"lo"}}]}\n\n'
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1,"
            '"completion_tokens":2,"total_tokens":3}}\n\n'
            "data: [DONE]\n\n"
        )

        def fake_urlopen(request, timeout):
            captured["payload"] = json.loads(
                request.data.decode("utf-8")
            )
            return io.BytesIO(sse.encode("utf-8"))

        provider = DeepSeekProvider("key", model="m")
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            chunks = list(
                provider.stream(
                    system="S",
                    user="U",
                    history=[("user", "a"), ("assistant", "b")],
                )
            )

        self.assertEqual("".join(chunk.text for chunk in chunks), "Hello")
        self.assertEqual(chunks[-1].usage.total_tokens, 3)
        payload = captured["payload"]
        self.assertTrue(payload["stream"])
        self.assertEqual(
            [message["role"] for message in payload["messages"]],
            ["system", "user", "assistant", "user"],
        )


if __name__ == "__main__":
    unittest.main()
