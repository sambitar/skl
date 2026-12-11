"""Tests for parallel and async streaming."""

import asyncio
import tempfile
import threading
import unittest

from skl import (
    Completion,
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


class RaceProvider:
    """Waits for both concurrent streams to start, then emits."""

    model = "fake"

    def __init__(self, wait=True):
        self.wait = wait
        self.barrier = threading.Barrier(2) if wait else None
        self.calls = []
        self.lock = threading.Lock()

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
        with self.lock:
            self.calls.append((name, user))
        if self.barrier is not None:
            self.barrier.wait(timeout=2)
        yield StreamChunk(text=f"[{user}]", model="fake")
        yield StreamChunk(text="!", model="fake")


class RoutedProvider:
    model = "fake"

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
        if user == "json":
            yield StreamChunk(text='{"title": "Tea"}', model="fake")
        else:
            yield StreamChunk(text="plain", model="fake")


class MixedProvider:
    model = "fake"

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
        if user == "bad":
            raise RuntimeError("boom")
        yield StreamChunk(text="ok", model="fake")


def make_runtime(provider):
    directory = tempfile.TemporaryDirectory()
    runtime = Runtime(directory.name, provider=provider)
    runtime.register(Skill(name="writer", instructions="W"))
    return directory, runtime


class ParallelStreamTests(unittest.TestCase):
    def test_stream_many_is_concurrent_and_tagged(self):
        provider = RaceProvider()
        directory, runtime = make_runtime(provider)
        try:
            events = list(
                runtime.stream_many(
                    [("writer", "one"), ("writer", "two")]
                )
            )
        finally:
            runtime.close()
            directory.cleanup()

        started = {
            event.call for event in events if event.type == "started"
        }
        self.assertEqual(started, {0, 1})
        finished = {
            event.call: event
            for event in events
            if event.type == "finished"
        }
        self.assertEqual(finished[0].result.text, "[one]!")
        self.assertEqual(finished[1].result.text, "[two]!")
        self.assertTrue(
            all(event.call in (0, 1) for event in events)
        )

    def test_stream_many_isolates_failures(self):
        provider = MixedProvider()
        directory, runtime = make_runtime(provider)
        try:
            events = list(
                runtime.stream_many(
                    [("writer", "bad"), ("writer", "good")]
                )
            )
        finally:
            runtime.close()
            directory.cleanup()

        finished = {
            event.call: event
            for event in events
            if event.type == "finished"
        }
        failed = {
            event.call: event
            for event in events
            if event.type == "failed"
        }
        self.assertEqual(finished[1].result.text, "ok")
        self.assertIn("boom", str(failed[0].error))
        self.assertNotIn(0, finished)

    def test_stream_many_accepts_per_call_outputs(self):
        provider = RoutedProvider()
        directory, runtime = make_runtime(provider)
        try:
            events = list(
                runtime.stream_many(
                    [
                        ("writer", "json", TITLE_SCHEMA),
                        ("writer", "plain"),
                    ]
                )
            )
        finally:
            runtime.close()
            directory.cleanup()

        finished = {
            event.call: event
            for event in events
            if event.type == "finished"
        }
        self.assertEqual(finished[0].result.data, {"title": "Tea"})
        self.assertIsNone(finished[1].result.data)

    def test_stream_many_empty_and_invalid(self):
        directory, runtime = make_runtime(RaceProvider(wait=False))
        try:
            self.assertEqual(list(runtime.stream_many([])), [])
            with self.assertRaises(Exception):
                list(runtime.stream_many([("writer",)]))
        finally:
            runtime.close()
            directory.cleanup()


class AsyncStreamTests(unittest.TestCase):
    def collect(self, async_iterator):
        async def drive():
            return [event async for event in async_iterator]

        return asyncio.run(drive())

    def test_astream(self):
        provider = RaceProvider(wait=False)
        directory, runtime = make_runtime(provider)
        try:
            events = self.collect(runtime.agent("writer").astream("hi"))
        finally:
            runtime.close()
            directory.cleanup()

        self.assertEqual(events[0].type, "started")
        self.assertEqual(events[-1].type, "finished")
        self.assertEqual(events[-1].result.text, "[hi]!")

    def test_astream_many(self):
        provider = RaceProvider()
        directory, runtime = make_runtime(provider)
        try:
            events = self.collect(
                runtime.astream_many(
                    [("writer", "one"), ("writer", "two")]
                )
            )
        finally:
            runtime.close()
            directory.cleanup()

        finished = {
            event.call: event
            for event in events
            if event.type == "finished"
        }
        self.assertEqual(finished[0].result.text, "[one]!")
        self.assertEqual(finished[1].result.text, "[two]!")

    def test_astream_chat_records_the_turn(self):
        provider = RaceProvider(wait=False)
        directory, runtime = make_runtime(provider)
        try:
            session = runtime.session("s1")
            events = self.collect(
                runtime.agent("writer").astream_chat(session, "hi")
            )
        finally:
            runtime.close()
            directory.cleanup()

        self.assertEqual(events[-1].type, "finished")
        self.assertEqual(
            session.history(),
            [("user", "hi"), ("assistant", "[hi]!")],
        )


if __name__ == "__main__":
    unittest.main()
