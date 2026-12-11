"""Tests for the memory and SQLite stores."""

import tempfile
import unittest
from pathlib import Path

from skl import (
    Completion,
    MemoryStore,
    Runtime,
    Session,
    Skill,
    SqliteStore,
)


class FakeProvider:
    model = "fake"

    def complete(self, **kwargs):
        return Completion(text="ok", model="fake")


class MemoryStoreTests(unittest.TestCase):
    def test_sessions_round_trip_and_delete(self):
        store = MemoryStore()
        self.assertIsNone(store.load_session("missing"))

        store.save_session("s", [("user", "hi"), ("assistant", "hello")])
        self.assertEqual(
            store.load_session("s"),
            [("user", "hi"), ("assistant", "hello")],
        )

        store.delete_session("s")
        self.assertIsNone(store.load_session("s"))

    def test_jobs_round_trip(self):
        store = MemoryStore()
        job = {
            "id": "j1",
            "status": "succeeded",
            "session_id": None,
            "result": {"text": "ok"},
            "error": None,
            "created": 1.0,
            "updated": 2.0,
        }
        store.save_job(job)
        self.assertEqual(store.load_job("j1"), job)
        self.assertIsNone(store.load_job("missing"))

    def test_traces_are_newest_first_and_limited(self):
        store = MemoryStore()
        store.save_trace({"id": "a", "created": 1})
        store.save_trace({"id": "b", "created": 2})
        self.assertEqual(
            [trace["id"] for trace in store.list_traces(1)], ["b"]
        )

    def test_session_writes_through_to_the_store(self):
        store = MemoryStore()
        session = Session("s1", store=store)
        session.append("user", "hi")
        self.assertEqual(store.load_session("s1"), [("user", "hi")])

        session.clear()
        self.assertIsNone(store.load_session("s1"))

    def test_runtime_reloads_a_persisted_session(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore()
            runtime = Runtime(directory, provider=FakeProvider(), store=store)
            runtime.register(Skill(name="writer", instructions="W"))
            session = runtime.session("s1")
            session.append("user", "hi")
            session.append("assistant", "hello")
            runtime.close()

            second = Runtime(
                directory, provider=FakeProvider(), store=store
            )
            try:
                loaded = second.session("s1")
                self.assertEqual(
                    loaded.history(),
                    [("user", "hi"), ("assistant", "hello")],
                )
            finally:
                second.close()


class SqliteStoreTests(unittest.TestCase):
    def test_records_persist_across_store_instances(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "skl.sqlite3"
            store = SqliteStore(path)
            store.save_session(
                "s1", [("user", "hi"), ("assistant", "hello")]
            )
            store.save_job(
                {
                    "id": "j1",
                    "status": "failed",
                    "session_id": "s1",
                    "result": None,
                    "error": {"code": "X", "message": "boom"},
                    "created": 1.0,
                    "updated": 2.0,
                }
            )
            store.save_trace(
                {
                    "id": "t1",
                    "agent": "writer",
                    "status": "succeeded",
                    "created": 3.0,
                    "usage": {"total_tokens": 7},
                    "duration": 0.5,
                }
            )
            store.close()

            second = SqliteStore(path)
            try:
                self.assertEqual(
                    second.load_session("s1"),
                    [("user", "hi"), ("assistant", "hello")],
                )
                job = second.load_job("j1")
                self.assertEqual(job["status"], "failed")
                self.assertEqual(job["error"]["code"], "X")
                self.assertEqual(job["session_id"], "s1")
                traces = second.list_traces(10)
                self.assertEqual(traces[0]["id"], "t1")
                self.assertEqual(traces[0]["usage"]["total_tokens"], 7)
            finally:
                second.close()


if __name__ == "__main__":
    unittest.main()
