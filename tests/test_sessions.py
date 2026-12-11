"""Tests for session memory and chat turns."""

import tempfile
import unittest

from skl import Completion, Runtime, Session, Skill, StreamChunk, Usage


class HistoryProvider:
    model = "fake"

    def __init__(self):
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
        self.calls.append(list(history or []))
        return Completion(text=f"reply {len(self.calls)}", model="fake")


class StreamHistoryProvider(HistoryProvider):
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
        self.calls.append(list(history or []))
        yield StreamChunk(text=f"reply {len(self.calls)}", model="fake")


def make_runtime(provider):
    directory = tempfile.TemporaryDirectory()
    runtime = Runtime(directory.name, provider=provider)
    runtime.register(Skill(name="writer", instructions="WRITE"))
    return directory, runtime


class SessionTests(unittest.TestCase):
    def test_chat_records_turns_and_sends_history(self):
        provider = HistoryProvider()
        directory, runtime = make_runtime(provider)
        try:
            session = runtime.session("user-1")
            first = runtime.agent("writer").chat(session, "one")
            second = runtime.agent("writer").chat(session, "two")
        finally:
            runtime.close()
            directory.cleanup()

        self.assertEqual(first.text, "reply 1")
        self.assertEqual(second.text, "reply 2")
        self.assertEqual(provider.calls[0], [])
        self.assertEqual(
            provider.calls[1],
            [("user", "one"), ("assistant", "reply 1")],
        )
        self.assertEqual(
            session.history(),
            [
                ("user", "one"),
                ("assistant", "reply 1"),
                ("user", "two"),
                ("assistant", "reply 2"),
            ],
        )

    def test_failed_turn_is_not_recorded(self):
        provider = HistoryProvider()
        directory, runtime = make_runtime(provider)
        try:
            session = runtime.session("user-1")
            with self.assertRaises(Exception):
                runtime.agent("writer").chat(
                    session, "x", output={"type": "object", "required": ["a"]}
                )
            self.assertEqual(session.history(), [])
        finally:
            runtime.close()
            directory.cleanup()

    def test_stream_chat_records_on_finished(self):
        provider = StreamHistoryProvider()
        directory, runtime = make_runtime(provider)
        try:
            session = runtime.session("user-1")
            events = list(runtime.agent("writer").stream_chat(session, "hi"))
        finally:
            runtime.close()
            directory.cleanup()

        self.assertEqual(events[-1].type, "finished")
        self.assertEqual(
            session.history(),
            [("user", "hi"), ("assistant", "reply 1")],
        )

    def test_session_history_is_trimmed(self):
        session = Session("s", max_messages=2)
        session.append("user", "one")
        session.append("assistant", "two")
        session.append("user", "three")
        self.assertEqual(
            session.history(), [("assistant", "two"), ("user", "three")]
        )

    def test_sessions_are_isolated_and_reused(self):
        directory, runtime = make_runtime(HistoryProvider())
        try:
            first = runtime.session("a")
            again = runtime.session("a")
            other = runtime.session("b")
            first.append("user", "hello")
        finally:
            runtime.close()
            directory.cleanup()

        self.assertIs(first, again)
        self.assertIsNot(first, other)
        self.assertEqual(other.history(), [])

    def test_invalid_session_ids_are_rejected(self):
        directory, runtime = make_runtime(HistoryProvider())
        try:
            with self.assertRaises(Exception):
                runtime.session("")
            with self.assertRaises(Exception):
                runtime.session("x" * 129)
        finally:
            runtime.close()
            directory.cleanup()

    def test_history_is_sent_to_a_stream(self):
        provider = StreamHistoryProvider()
        directory, runtime = make_runtime(provider)
        try:
            stream = runtime.agent("writer").stream(
                "hi", history=[("user", "old"), ("assistant", "old reply")]
            )
            list(stream)
        finally:
            runtime.close()
            directory.cleanup()

        self.assertEqual(
            provider.calls[0],
            [("user", "old"), ("assistant", "old reply")],
        )


if __name__ == "__main__":
    unittest.main()
