"""Tests for the ASGI adapter and OpenAPI generation."""

import asyncio
import json
import tempfile
import time
import unittest
from dataclasses import dataclass
from typing import List

from skl import (
    Completion,
    Endpoint,
    Runtime,
    Skill,
    SqliteStore,
    StreamChunk,
    Tool,
    Usage,
    build_openapi,
    create_app,
)


@dataclass
class NoteInput:
    note: str


@dataclass
class NoteOutput:
    text: str
    changes: List[str]


@dataclass
class UpdateArgs:
    note_id: str
    text: str


class ScriptedProvider:
    model = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, *, system, user, model=None, name=None, response_format=None, history=None):
        self.calls.append(
            {
                "system": system,
                "user": user,
                "history": list(history or []),
            }
        )
        if not self.replies:
            raise AssertionError("unexpected provider call")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return Completion(
            text=reply,
            model=model or self.model,
            usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )


class StreamProvider:
    model = "fake"

    def __init__(self, chunks):
        self.chunks = list(chunks)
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
        self.calls.append({"user": user, "history": list(history or [])})
        for text in self.chunks:
            yield StreamChunk(text=text, model="fake")


def call(app, method, path, payload=None):
    """Invoke the ASGI app directly, without a server."""

    status, _, raw = call_raw(app, method, path, payload)
    return status, json.loads(raw) if raw else None


def call_raw(app, method, path, payload=None):
    messages = []
    body = b"" if payload is None else json.dumps(payload).encode("utf-8")

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http",
        "method": method,
        "path": path.partition("?")[0],
        "query_string": path.partition("?")[2].encode("utf-8"),
        "headers": [],
    }
    asyncio.run(app(scope, receive, send))

    start = next(
        message for message in messages
        if message["type"] == "http.response.start"
    )
    headers = dict(start["headers"])
    raw = b"".join(
        message.get("body", b"")
        for message in messages
        if message["type"] == "http.response.body"
    )
    return start["status"], headers, raw.decode("utf-8")


class ServerTests(unittest.TestCase):
    def make_runtime(self, provider, store=None):
        runtime = Runtime(
            self.directory.name, provider=provider, store=store
        )
        runtime.register(Skill(name="editor", instructions="EDIT"))
        return runtime

    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.directory = self._temp

    def tearDown(self):
        self._temp.cleanup()

    def test_run_endpoint_returns_typed_data(self):
        provider = ScriptedProvider(
            [json.dumps({"text": "The cat sat.", "changes": ["Fixed."]})]
        )
        runtime = self.make_runtime(provider)
        try:
            app = create_app(
                runtime,
                [Endpoint(name="edit", agent="editor", input=NoteInput, output=NoteOutput)],
            )
            status, body = call(
                app,
                "POST",
                "/agents/edit/runs",
                {"input": {"note": "teh cat"}},
            )
        finally:
            runtime.close()

        self.assertEqual(status, 200)
        self.assertEqual(body["data"]["text"], "The cat sat.")
        self.assertEqual(body["attempts"], 1)
        self.assertEqual(
            provider.calls[0]["user"], json.dumps({"note": "teh cat"})
        )

    def test_free_text_endpoint_accepts_a_string_input(self):
        provider = ScriptedProvider(["hello"])
        runtime = self.make_runtime(provider)
        try:
            app = create_app(runtime, [Endpoint(name="say", agent="editor")])
            status, body = call(
                app, "POST", "/agents/say/runs", {"input": "hi"}
            )
        finally:
            runtime.close()

        self.assertEqual(status, 200)
        self.assertEqual(body["text"], "hello")
        self.assertIsNone(body["data"])

    def test_invalid_typed_input_is_rejected(self):
        provider = ScriptedProvider([])
        runtime = self.make_runtime(provider)
        try:
            app = create_app(
                runtime,
                [Endpoint(name="edit", agent="editor", input=NoteInput)],
            )
            status, body = call(
                app,
                "POST",
                "/agents/edit/runs",
                {"input": {"note": 5}},
            )
        finally:
            runtime.close()

        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["code"], "ContractError")
        self.assertEqual(provider.calls, [])

    def test_missing_input_and_unknown_routes_are_clean(self):
        runtime = self.make_runtime(ScriptedProvider([]))
        try:
            app = create_app(runtime, [Endpoint(name="say", agent="editor")])
            status, body = call(app, "POST", "/agents/say/runs", {})
            self.assertEqual(status, 400)
            self.assertIn("input", body["error"]["message"])

            status, body = call(app, "POST", "/agents/nope/runs", {"input": "x"})
            self.assertEqual(status, 404)
            self.assertEqual(body["error"]["code"], "NotFound")
        finally:
            runtime.close()

    def test_openapi_describes_request_and_response(self):
        runtime = self.make_runtime(ScriptedProvider([]))
        try:
            app = create_app(
                runtime,
                [Endpoint(name="edit", agent="editor", input=NoteInput, output=NoteOutput)],
            )
            status, document = call(app, "GET", "/openapi.json")
        finally:
            runtime.close()

        self.assertEqual(status, 200)
        path = document["paths"]["/agents/edit/runs"]["post"]
        request = path["requestBody"]["content"]["application/json"]["schema"]
        response = path["responses"]["200"]["content"]["application/json"]["schema"]
        self.assertEqual(request["required"], ["input"])
        self.assertIn("note", request["properties"]["input"]["properties"])
        self.assertIn("session_id", request["properties"])
        self.assertIn("data", response["properties"])
        self.assertIn("/agents/edit/runs/stream", document["paths"])
        self.assertIn("/agents/edit/runs/jobs", document["paths"])
        self.assertIn("/jobs/{job_id}", document["paths"])
        self.assertIn("/traces", document["paths"])
        self.assertIn("/metrics", document["paths"])

    def test_actions_endpoint_returns_proposals(self):
        provider = ScriptedProvider(
            [
                json.dumps(
                    {
                        "summary": "Update it.",
                        "actions": [
                            {
                                "tool": "update_note",
                                "arguments": {"note_id": "7", "text": "hi"},
                                "reason": "requested",
                            }
                        ],
                    }
                )
            ]
        )
        tool = Tool(
            name="update_note",
            description="Update a note.",
            input=UpdateArgs,
        )
        runtime = self.make_runtime(provider)
        try:
            app = create_app(
                runtime,
                [Endpoint(name="act", agent="editor", actions=(tool,))],
            )
            status, body = call(
                app, "POST", "/agents/act/runs", {"input": "update note 7"}
            )
        finally:
            runtime.close()

        self.assertEqual(status, 200)
        self.assertEqual(body["data"]["actions"][0]["tool"], "update_note")
        self.assertEqual(body["data"]["actions"][0]["arguments"]["text"], "hi")

    def test_contract_failure_is_reported_as_400(self):
        provider = ScriptedProvider(["not json", "still not json"])
        runtime = self.make_runtime(provider)
        try:
            app = create_app(
                runtime,
                [Endpoint(name="edit", agent="editor", output=NoteOutput)],
            )
            status, body = call(
                app, "POST", "/agents/edit/runs", {"input": "x"}
            )
        finally:
            runtime.close()

        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["code"], "ContractError")
        self.assertEqual(len(provider.calls), 2)

    def test_stream_endpoint_emits_sse(self):
        provider = StreamProvider(["Hel", "lo"])
        runtime = self.make_runtime(provider)
        try:
            app = create_app(
                runtime, [Endpoint(name="say", agent="editor")]
            )
            status, headers, body = call_raw(
                app,
                "POST",
                "/agents/say/runs/stream",
                {"input": "hi"},
            )
        finally:
            runtime.close()

        self.assertEqual(status, 200)
        self.assertEqual(
            headers[b"content-type"], b"text/event-stream"
        )
        events = [
            line[7:]
            for line in body.splitlines()
            if line.startswith("event: ")
        ]
        self.assertEqual(events[0], "started")
        self.assertIn("delta", events)
        self.assertEqual(events[-1], "finished")
        self.assertIn("Hel", body)

    def test_stream_invalid_input_is_rejected_before_events(self):
        runtime = self.make_runtime(ScriptedProvider([]))
        try:
            app = create_app(
                runtime,
                [Endpoint(name="edit", agent="editor", input=NoteInput)],
            )
            status, headers, body = call_raw(
                app,
                "POST",
                "/agents/edit/runs/stream",
                {"input": {"note": 5}},
            )
        finally:
            runtime.close()

        self.assertEqual(status, 400)
        self.assertEqual(headers[b"content-type"], b"application/json")
        self.assertIn("ContractError", body)

    def test_stream_with_a_session_records_the_turn(self):
        provider = StreamProvider(["Hel", "lo"])
        runtime = self.make_runtime(provider)
        try:
            app = create_app(
                runtime, [Endpoint(name="say", agent="editor")]
            )
            status, _, _ = call_raw(
                app,
                "POST",
                "/agents/say/runs/stream",
                {"input": "hi", "session_id": "s1"},
            )
            session = runtime.session("s1")
            history = session.history()
        finally:
            runtime.close()

        self.assertEqual(status, 200)
        self.assertEqual(
            history, [("user", "hi"), ("assistant", "Hello")]
        )

    def test_session_id_round_trip(self):
        provider = ScriptedProvider(["reply 1", "reply 2"])
        runtime = self.make_runtime(provider)
        try:
            app = create_app(
                runtime, [Endpoint(name="say", agent="editor")]
            )
            first_status, first = call(
                app,
                "POST",
                "/agents/say/runs",
                {"input": "one", "session_id": "s1"},
            )
            second_status, second = call(
                app,
                "POST",
                "/agents/say/runs",
                {"input": "two", "session_id": "s1"},
            )
        finally:
            runtime.close()

        self.assertEqual(first_status, 200)
        self.assertEqual(first["session_id"], "s1")
        self.assertEqual(second_status, 200)
        self.assertEqual(
            provider.calls[1]["history"],
            [("user", "one"), ("assistant", "reply 1")],
        )

    def test_invalid_session_id_is_rejected(self):
        runtime = self.make_runtime(ScriptedProvider([]))
        try:
            app = create_app(
                runtime, [Endpoint(name="say", agent="editor")]
            )
            status, body = call(
                app,
                "POST",
                "/agents/say/runs",
                {"input": "x", "session_id": ""},
            )
        finally:
            runtime.close()

        self.assertEqual(status, 400)
        self.assertIn("session_id", body["error"]["message"])

    def test_background_job_succeeds(self):
        provider = ScriptedProvider(
            [json.dumps({"text": "ok", "changes": []})]
        )
        runtime = self.make_runtime(provider)
        try:
            app = create_app(
                runtime,
                [Endpoint(name="edit", agent="editor", output=NoteOutput)],
            )
            status, body = call(
                app,
                "POST",
                "/agents/edit/runs/jobs",
                {"input": "x"},
            )
            self.assertEqual(status, 202)
            job_id = body["id"]

            deadline = time.time() + 2
            while time.time() < deadline:
                status, job = call(app, "GET", f"/jobs/{job_id}")
                if job["status"] in ("succeeded", "failed"):
                    break
                time.sleep(0.01)
        finally:
            runtime.close()

        self.assertEqual(status, 200)
        self.assertEqual(job["status"], "succeeded")
        self.assertEqual(job["result"]["data"]["text"], "ok")

    def test_background_job_failure_is_reported(self):
        provider = ScriptedProvider(["bad", "still bad"])
        runtime = self.make_runtime(provider)
        try:
            app = create_app(
                runtime,
                [Endpoint(name="edit", agent="editor", output=NoteOutput)],
            )
            status, body = call(
                app,
                "POST",
                "/agents/edit/runs/jobs",
                {"input": "x"},
            )
            job_id = body["id"]

            deadline = time.time() + 2
            while time.time() < deadline:
                status, job = call(app, "GET", f"/jobs/{job_id}")
                if job["status"] in ("succeeded", "failed"):
                    break
                time.sleep(0.01)
        finally:
            runtime.close()

        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["error"]["code"], "ContractError")

    def test_unknown_job_is_404(self):
        runtime = self.make_runtime(ScriptedProvider([]))
        try:
            app = create_app(
                runtime, [Endpoint(name="say", agent="editor")]
            )
            status, body = call(app, "GET", "/jobs/nope")
        finally:
            runtime.close()

        self.assertEqual(status, 404)
        self.assertEqual(body["error"]["code"], "NotFound")

    def test_sessions_persist_across_runtimes(self):
        path = f"{self.directory.name}/sessions.sqlite3"
        first_store = SqliteStore(path)
        first = self.make_runtime(
            ScriptedProvider(["reply 1"]), store=first_store
        )
        try:
            app = create_app(
                first, [Endpoint(name="say", agent="editor")]
            )
            status, body = call(
                app,
                "POST",
                "/agents/say/runs",
                {"input": "one", "session_id": "s1"},
            )
        finally:
            first.close()
            first_store.close()
        self.assertEqual(status, 200)

        second_store = SqliteStore(path)
        second = self.make_runtime(
            ScriptedProvider([]), store=second_store
        )
        try:
            history = second.session("s1").history()
        finally:
            second.close()
            second_store.close()

        self.assertEqual(
            history, [("user", "one"), ("assistant", "reply 1")]
        )

    def test_jobs_persist_across_servers(self):
        path = f"{self.directory.name}/jobs.sqlite3"
        first_store = SqliteStore(path)
        first = self.make_runtime(
            ScriptedProvider(
                [json.dumps({"text": "ok", "changes": []})]
            ),
            store=first_store,
        )
        try:
            app = create_app(
                first,
                [Endpoint(name="edit", agent="editor", output=NoteOutput)],
            )
            status, body = call(
                app,
                "POST",
                "/agents/edit/runs/jobs",
                {"input": "x"},
            )
            job_id = body["id"]
            deadline = time.time() + 2
            while time.time() < deadline:
                _, job = call(app, "GET", f"/jobs/{job_id}")
                if job["status"] in ("succeeded", "failed"):
                    break
                time.sleep(0.01)
        finally:
            first.close()
            first_store.close()
        self.assertEqual(job["status"], "succeeded")

        second_store = SqliteStore(path)
        second = self.make_runtime(
            ScriptedProvider([]), store=second_store
        )
        try:
            app = create_app(
                second,
                [Endpoint(name="edit", agent="editor", output=NoteOutput)],
            )
            status, job = call(app, "GET", f"/jobs/{job_id}")
        finally:
            second.close()
            second_store.close()

        self.assertEqual(status, 200)
        self.assertEqual(job["status"], "succeeded")
        self.assertEqual(job["result"]["data"]["text"], "ok")

    def test_traces_and_metrics(self):
        runtime = self.make_runtime(ScriptedProvider(["hello"]))
        try:
            app = create_app(
                runtime, [Endpoint(name="say", agent="editor")]
            )
            status, _ = call(
                app, "POST", "/agents/say/runs", {"input": "hi"}
            )
            self.assertEqual(status, 200)

            status, traces = call(app, "GET", "/traces?limit=5")
            self.assertEqual(status, 200)
            self.assertEqual(traces[0]["status"], "succeeded")
            self.assertEqual(traces[0]["agent"], "editor")

            status, metrics = call(app, "GET", "/metrics")
            self.assertEqual(status, 200)
            self.assertEqual(metrics["runs"], 1)
            self.assertEqual(metrics["succeeded"], 1)
            self.assertEqual(metrics["failed"], 0)
            self.assertEqual(metrics["total_tokens"], 2)

            status, body = call(app, "GET", "/traces?limit=zero")
            self.assertEqual(status, 400)
            self.assertEqual(body["error"]["code"], "BadRequest")
        finally:
            runtime.close()

    def test_health_and_agents(self):
        runtime = self.make_runtime(ScriptedProvider([]))
        try:
            app = create_app(
                runtime,
                [Endpoint(name="edit", agent="editor", description="Edit notes")],
                cors_origin="https://example.com",
            )
            self.assertEqual(call(app, "GET", "/health")[0], 200)
            status, body = call(app, "GET", "/agents")
        finally:
            runtime.close()

        self.assertEqual(status, 200)
        self.assertEqual(body[0]["name"], "edit")
        self.assertEqual(body[0]["description"], "Edit notes")

    def test_lifespan_is_supported(self):
        runtime = self.make_runtime(ScriptedProvider([]))
        try:
            app = create_app(
                runtime, [Endpoint(name="edit", agent="editor")]
            )

            async def drive():
                messages = []
                queue = [
                    {"type": "lifespan.startup"},
                    {"type": "lifespan.shutdown"},
                ]

                async def receive():
                    return queue.pop(0)

                async def send(message):
                    messages.append(message)

                await app({"type": "lifespan"}, receive, send)
                return messages

            messages = asyncio.run(drive())
        finally:
            runtime.close()

        self.assertEqual(
            [message["type"] for message in messages],
            ["lifespan.startup.complete", "lifespan.shutdown.complete"],
        )

    def test_build_openapi_can_be_used_alone(self):
        document = build_openapi(
            [Endpoint(name="edit", agent="editor", input=NoteInput)],
            title="Notes",
        )
        self.assertEqual(document["info"]["title"], "Notes")
        self.assertIn("/agents/edit/runs", document["paths"])


if __name__ == "__main__":
    unittest.main()
