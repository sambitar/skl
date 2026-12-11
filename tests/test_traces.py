"""Tests for run traces and metrics collection."""

import tempfile
import unittest

from skl import (
    Completion,
    MemoryStore,
    RunRecord,
    Runtime,
    Skill,
    SqliteStore,
    StreamChunk,
    Usage,
)


class FakeProvider:
    model = "fake"

    def __init__(self, reply="ok", error=None):
        self.reply = reply
        self.error = error

    def complete(self, **kwargs):
        if self.error is not None:
            raise self.error
        return Completion(
            text=self.reply,
            model="fake",
            usage=Usage(prompt_tokens=1, completion_tokens=2, total_tokens=3),
        )


class StreamProvider(FakeProvider):
    def stream(self, **kwargs):
        yield StreamChunk(text="Hel", model="fake")
        yield StreamChunk(
            text="lo", model="fake", usage=Usage(1, 1, 2)
        )


class FailedStreamProvider(FakeProvider):
    def stream(self, **kwargs):
        raise RuntimeError("stream boom")


def make_runtime(provider, store):
    directory = tempfile.TemporaryDirectory()
    runtime = Runtime(directory.name, provider=provider, store=store)
    runtime.register(Skill(name="writer", instructions="W"))
    return directory, runtime


class TraceTests(unittest.TestCase):
    def test_successful_run_is_traced(self):
        store = MemoryStore()
        directory, runtime = make_runtime(FakeProvider(), store)
        try:
            runtime.ask("writer", "hi")
        finally:
            runtime.close()
            directory.cleanup()

        traces = store.list_traces(10)
        self.assertEqual(len(traces), 1)
        trace = traces[0]
        self.assertEqual(trace["agent"], "writer")
        self.assertEqual(trace["status"], "succeeded")
        self.assertEqual(trace["kind"], "run")
        self.assertEqual(trace["attempts"], 1)
        self.assertEqual(trace["usage"]["total_tokens"], 3)
        self.assertGreaterEqual(trace["duration"], 0)

    def test_failed_run_is_traced(self):
        store = MemoryStore()
        directory, runtime = make_runtime(
            FakeProvider(error=RuntimeError("boom")), store
        )
        try:
            with self.assertRaises(Exception):
                runtime.ask("writer", "hi")
        finally:
            runtime.close()
            directory.cleanup()

        trace = store.list_traces(10)[0]
        self.assertEqual(trace["status"], "failed")
        self.assertIn("boom", trace["error"])

    def test_stream_runs_are_traced(self):
        store = MemoryStore()
        directory, runtime = make_runtime(StreamProvider(), store)
        try:
            events = list(runtime.agent("writer").stream("hi"))
        finally:
            runtime.close()
            directory.cleanup()

        self.assertEqual(events[-1].type, "finished")
        trace = store.list_traces(10)[0]
        self.assertEqual(trace["kind"], "stream")
        self.assertEqual(trace["status"], "succeeded")
        self.assertEqual(trace["usage"]["total_tokens"], 2)

    def test_failed_stream_is_traced(self):
        store = MemoryStore()
        directory, runtime = make_runtime(FailedStreamProvider(), store)
        try:
            events = list(runtime.agent("writer").stream("hi"))
        finally:
            runtime.close()
            directory.cleanup()

        self.assertEqual(events[-1].type, "failed")
        trace = store.list_traces(10)[0]
        self.assertEqual(trace["kind"], "stream")
        self.assertEqual(trace["status"], "failed")
        self.assertIn("stream boom", trace["error"])

    def test_batch_runs_are_traced(self):
        store = MemoryStore()
        directory, runtime = make_runtime(FakeProvider(), store)
        try:
            runtime.ask_many([("writer", "one"), ("writer", "two")])
        finally:
            runtime.close()
            directory.cleanup()

        traces = store.list_traces(10)
        self.assertEqual(len(traces), 2)
        self.assertTrue(all(t["kind"] == "batch" for t in traces))

    def test_trace_callback_receives_records(self):
        records = []
        directory = tempfile.TemporaryDirectory()
        runtime = Runtime(
            directory.name,
            provider=FakeProvider(),
            on_trace=records.append,
        )
        runtime.register(Skill(name="writer", instructions="W"))
        try:
            runtime.ask("writer", "hi")
        finally:
            runtime.close()
            directory.cleanup()

        self.assertEqual(len(records), 1)
        self.assertIsInstance(records[0], RunRecord)
        self.assertEqual(records[0].status, "succeeded")

    def test_traces_persist_in_sqlite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = f"{directory}/traces.sqlite3"
            store = SqliteStore(path)
            runtime = Runtime(directory, provider=FakeProvider(), store=store)
            runtime.register(Skill(name="writer", instructions="W"))
            runtime.ask("writer", "hi")
            runtime.close()
            store.close()

            second = SqliteStore(path)
            try:
                trace = second.list_traces(10)[0]
                self.assertEqual(trace["status"], "succeeded")
                self.assertEqual(trace["agent"], "writer")
            finally:
                second.close()


if __name__ == "__main__":
    unittest.main()
