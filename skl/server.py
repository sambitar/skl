"""A dependency-free ASGI adapter: serve agents as a typed JSON API.

    app = create_app(runtime, [Endpoint(name="edit", input=Request, output=Response)])
    # uvicorn module:app

Routes:

    GET  /health
    GET  /agents
    GET  /openapi.json
    POST /agents/{name}/runs          body: {"input": ..., "session_id": ...}
    POST /agents/{name}/runs/stream   same body, response: text/event-stream
    POST /agents/{name}/runs/jobs     same body, returns 202 {"id", "status"}
    GET  /jobs/{job_id}
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
import uuid
from collections.abc import Mapping as MappingABC
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import parse_qs, unquote

from .actions import Tool, plan_spec
from .errors import (
    BudgetExceeded,
    ConfigError,
    ProviderError,
    SklError,
    SkillNotFound,
)
from .output import OutputSpec, coerce_output, to_jsonable
from .runtime import Runtime
from .version import __version__

MAX_BODY_BYTES = 1_000_000

ERROR_BODY_SCHEMA = {
    "type": "object",
    "properties": {
        "code": {"type": "string"},
        "message": {"type": "string"},
    },
    "required": ["code", "message"],
}

ERROR_SCHEMA = {
    "type": "object",
    "properties": {"error": ERROR_BODY_SCHEMA},
    "required": ["error"],
}

JOB_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "status": {
            "type": "string",
            "enum": ["queued", "running", "succeeded", "failed"],
        },
        "session_id": {"type": ["string", "null"]},
        "result": {"type": ["object", "null"]},
        "error": {"type": ["object", "null"]},
        "created": {"type": "number"},
        "updated": {"type": "number"},
    },
    "required": ["id", "status"],
}


@dataclass
class Endpoint:
    """One agent exposed at ``POST /agents/{name}/runs``."""

    name: str
    agent: Optional[str] = None
    input: object = None
    output: object = None
    actions: tuple = ()
    description: str = ""

    def __post_init__(self):
        if not re.fullmatch(r"\w+", self.name or ""):
            raise ConfigError(f"bad endpoint name: {self.name!r}")
        if self.agent is None:
            self.agent = self.name
        self.actions = tuple(self.actions)
        if self.output is not None and self.actions:
            raise ConfigError("output and actions are mutually exclusive")
        for tool in self.actions:
            if not isinstance(tool, Tool):
                raise ConfigError("actions must contain Tool instances")

    @property
    def input_spec(self) -> OutputSpec | None:
        return coerce_output(self.input)

    @property
    def output_spec(self) -> OutputSpec | None:
        if self.actions:
            return plan_spec(self.actions)
        return coerce_output(self.output)

    def request_schema(self) -> dict:
        spec = self.input_spec
        input_schema = spec.schema if spec is not None else {"type": "string"}
        return {
            "type": "object",
            "properties": {
                "input": input_schema,
                "session_id": {"type": "string"},
            },
            "required": ["input"],
        }

    def response_schema(self) -> dict:
        spec = self.output_spec
        data_schema = spec.schema if spec is not None else {"type": "null"}
        return {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "data": data_schema,
                "attempts": {"type": "integer"},
                "model": {"type": ["string", "null"]},
                "usage": {"type": ["object", "null"]},
                "session_id": {"type": ["string", "null"]},
            },
            "required": ["text"],
        }


def build_openapi(
    endpoints,
    *,
    title: str = "SKL API",
    version: str = __version__,
) -> dict:
    """Build an OpenAPI 3.1 document from endpoint contracts."""

    endpoints = _normalize(endpoints)
    paths = {
        "/health": {
            "get": {
                "summary": "Health check",
                "responses": {
                    "200": {
                        "description": "Service status",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "status": {"type": "string"}
                                    },
                                }
                            }
                        },
                    }
                },
            }
        },
        "/agents": {
            "get": {
                "summary": "List endpoints",
                "responses": {
                    "200": {
                        "description": "Available endpoints",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "name": {"type": "string"},
                                            "agent": {"type": "string"},
                                            "description": {"type": "string"},
                                        },
                                    },
                                }
                            }
                        },
                    }
                },
            }
        },
        "/jobs/{job_id}": {
            "get": {
                "summary": "Get a background job",
                "parameters": [
                    {
                        "name": "job_id",
                        "in": "path",
                        "required": True,
                        "schema": {"type": "string"},
                    }
                ],
                "responses": {
                    "200": {
                        "description": "Job status",
                        "content": {
                            "application/json": {"schema": JOB_SCHEMA}
                        },
                    },
                    "404": {
                        "description": "Unknown job",
                        "content": {
                            "application/json": {"schema": ERROR_SCHEMA}
                        },
                    },
                },
            }
        },
        "/traces": {
            "get": {
                "summary": "Recent run traces",
                "parameters": [
                    {
                        "name": "limit",
                        "in": "query",
                        "required": False,
                        "schema": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 500,
                        },
                    }
                ],
                "responses": {
                    "200": {
                        "description": "Run traces, newest first",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "array",
                                    "items": {"type": "object"},
                                }
                            }
                        },
                    }
                },
            }
        },
        "/metrics": {
            "get": {
                "summary": "Aggregate run metrics",
                "responses": {
                    "200": {
                        "description": "Run counts, tokens, and durations",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "runs": {"type": "integer"},
                                        "succeeded": {"type": "integer"},
                                        "failed": {"type": "integer"},
                                        "total_tokens": {"type": "integer"},
                                        "total_duration": {"type": "number"},
                                        "average_duration": {"type": "number"},
                                    },
                                }
                            }
                        },
                    }
                },
            }
        },
    }

    for name, endpoint in endpoints.items():
        request_content = {
            "application/json": {"schema": endpoint.request_schema()}
        }
        result_response = {
            "description": "Run result",
            "content": {
                "application/json": {"schema": endpoint.response_schema()}
            },
        }
        paths[f"/agents/{name}/runs"] = {
            "post": {
                "summary": f"Run the {endpoint.agent} agent",
                "description": endpoint.description,
                "requestBody": {"required": True, "content": request_content},
                "responses": {
                    "200": result_response,
                    "400": {
                        "description": "Invalid input or contract failure",
                        "content": {
                            "application/json": {"schema": ERROR_SCHEMA}
                        },
                    },
                    "429": {
                        "description": "Request budget exhausted",
                        "content": {
                            "application/json": {"schema": ERROR_SCHEMA}
                        },
                    },
                    "502": {
                        "description": "Provider failure",
                        "content": {
                            "application/json": {"schema": ERROR_SCHEMA}
                        },
                    },
                },
            }
        }
        paths[f"/agents/{name}/runs/stream"] = {
            "post": {
                "summary": f"Stream the {endpoint.agent} agent",
                "description": "Server-sent events; ends with finished or failed.",
                "requestBody": {"required": True, "content": request_content},
                "responses": {
                    "200": {
                        "description": "Event stream",
                        "content": {
                            "text/event-stream": {
                                "schema": {"type": "string"}
                            }
                        },
                    },
                    "400": {
                        "description": "Invalid input",
                        "content": {
                            "application/json": {"schema": ERROR_SCHEMA}
                        },
                    },
                },
            }
        }
        paths[f"/agents/{name}/runs/jobs"] = {
            "post": {
                "summary": f"Submit a background run for {endpoint.agent}",
                "description": "Returns 202; poll /jobs/{job_id}.",
                "requestBody": {"required": True, "content": request_content},
                "responses": {
                    "202": {
                        "description": "Job accepted",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "id": {"type": "string"},
                                        "status": {"type": "string"},
                                    },
                                    "required": ["id", "status"],
                                }
                            }
                        },
                    },
                    "400": {
                        "description": "Invalid input",
                        "content": {
                            "application/json": {"schema": ERROR_SCHEMA}
                        },
                    },
                },
            }
        }

    return {
        "openapi": "3.1.0",
        "info": {"title": title, "version": version},
        "paths": paths,
    }


def create_app(
    runtime: Runtime,
    endpoints,
    *,
    title: str = "SKL API",
    version: str = __version__,
    cors_origin: str | None = None,
) -> "ASGIApp":
    """Create an ASGI app that serves ``endpoints`` on ``runtime``.

    Sessions, jobs, and traces all use ``runtime.store``.
    """

    endpoints = _normalize(endpoints)
    _apply_skill_defaults(runtime, endpoints)
    document = build_openapi(endpoints, title=title, version=version)
    return ASGIApp(runtime, endpoints, document, cors_origin=cors_origin)


class _BadRequest(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class ASGIApp:
    """A minimal ASGI application. No framework dependency."""

    def __init__(
        self,
        runtime: Runtime,
        endpoints: dict[str, Endpoint],
        openapi: dict,
        *,
        cors_origin: str | None = None,
    ):
        self.runtime = runtime
        self.endpoints = endpoints
        self.openapi = openapi
        self.cors_origin = cors_origin
        self.store = runtime.store

    async def __call__(self, scope, receive, send) -> None:
        scope_type = scope.get("type")
        if scope_type == "lifespan":
            await self._lifespan(receive, send)
            return
        if scope_type != "http":
            return
        method = scope.get("method", "GET").upper()
        path = scope.get("path", "/")

        if method == "OPTIONS":
            await self._send(send, 204, None)
            return

        body = await _read_body(receive)
        if body is None:
            await self._send(
                send,
                413,
                _error(
                    "PayloadTooLarge",
                    f"request body exceeds {MAX_BODY_BYTES} bytes",
                ),
            )
            return

        result = await self._dispatch(
            method, path, body, send, scope.get("query_string", b"")
        )
        if result is None:
            return
        status, payload = result
        await self._send(send, status, payload)

    async def _lifespan(self, receive, send) -> None:
        while True:
            message = await receive()
            kind = message.get("type")
            if kind == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            elif kind == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return

    async def _dispatch(
        self, method: str, path: str, body: bytes, send, query_string: bytes
    ):
        if method == "GET" and path in ("/health", "/health/"):
            return 200, {"status": "ok"}
        if method == "GET" and path in ("/openapi.json", "/openapi.json/"):
            return 200, self.openapi
        if method == "GET" and path in ("/agents", "/agents/"):
            return 200, [
                {
                    "name": endpoint.name,
                    "agent": endpoint.agent,
                    "description": endpoint.description,
                }
                for endpoint in self.endpoints.values()
            ]
        if method == "GET" and path in ("/traces", "/traces/"):
            return self._traces(query_string)
        if method == "GET" and path in ("/metrics", "/metrics/"):
            return self._metrics()

        parts = [unquote(part) for part in path.strip("/").split("/")]
        if len(parts) == 2 and parts[0] == "jobs" and method == "GET":
            return self._job_status(parts[1])

        if len(parts) in (3, 4) and parts[0] == "agents" and parts[2] == "runs":
            endpoint = self.endpoints.get(parts[1])
            if endpoint is None:
                return 404, _error(
                    "NotFound", f"unknown endpoint {parts[1]!r}"
                )
            if method != "POST":
                return 404, _error(
                    "NotFound", f"no route {method} {path}"
                )
            if len(parts) == 3:
                return await self._run(endpoint, body)
            if parts[3] == "stream":
                await self._stream(endpoint, body, send)
                return None
            if parts[3] == "jobs":
                return self._submit_job(endpoint, body)

        return 404, _error("NotFound", f"no route {method} {path}")

    def _prepare(self, endpoint: Endpoint, body: bytes):
        try:
            payload = json.loads(body.decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise _BadRequest(
                400, "BadRequest", f"invalid JSON body: {error}"
            ) from error

        if not isinstance(payload, dict) or "input" not in payload:
            raise _BadRequest(
                400, "BadRequest", 'body must be {"input": ...}'
            )

        session_id = payload.get("session_id")
        if session_id is not None:
            if (
                not isinstance(session_id, str)
                or not session_id
                or len(session_id) > 128
            ):
                raise _BadRequest(
                    400,
                    "BadRequest",
                    "session_id must be a non-empty string (max 128)",
                )

        raw_input = payload["input"]
        if endpoint.input is None:
            if not isinstance(raw_input, str):
                raise _BadRequest(
                    400, "BadRequest", "input must be a string"
                )
            value: Any = raw_input
        else:
            try:
                value = endpoint.input_spec.parse_value(raw_input)
            except SklError as error:
                raise _BadRequest(
                    400, type(error).__name__, str(error)
                ) from error
        return value, session_id

    def _execute(self, endpoint: Endpoint, value, session_id, *, stream=False):
        agent = self.runtime.agent(endpoint.agent)
        session = (
            self.runtime.session(session_id) if session_id is not None else None
        )
        kwargs = {
            "output": endpoint.output,
            "actions": endpoint.actions or None,
        }
        if stream:
            if session is not None:
                return agent.stream_chat(session, value, **kwargs)
            return agent.stream(value, **kwargs)
        if session is not None:
            return agent.chat(session, value, **kwargs)
        return agent.run(value, **kwargs)

    async def _run(self, endpoint: Endpoint, body: bytes):
        try:
            value, session_id = self._prepare(endpoint, body)
        except _BadRequest as error:
            return error.status, _error(error.code, error.message)

        try:
            result = self._execute(endpoint, value, session_id)
            response = self._result_payload(result, session_id)
        except SklError as error:
            return _status_for(error), _error(
                type(error).__name__, str(error)
            )
        except Exception:
            return 500, _error("InternalError", "internal server error")
        return 200, response

    def _result_payload(self, result, session_id) -> dict:
        payload = {
            "text": result.text,
            "data": to_jsonable(result.data),
            "attempts": result.attempts,
            "model": result.model,
            "usage": to_jsonable(result.usage),
        }
        if session_id is not None:
            payload["session_id"] = session_id
        return payload

    async def _stream(self, endpoint: Endpoint, body: bytes, send) -> None:
        try:
            value, session_id = self._prepare(endpoint, body)
        except _BadRequest as error:
            await self._send(
                send, error.status, _error(error.code, error.message)
            )
            return

        generator = self._execute(
            endpoint, value, session_id, stream=True
        )
        await self._send_stream(send, generator, session_id)

    async def _send_stream(self, send, generator, session_id) -> None:
        headers = self._headers(b"text/event-stream")
        headers.append((b"cache-control", b"no-cache"))
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": headers,
            }
        )

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def push(item):
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:
                pass

        def produce():
            try:
                for event in generator:
                    push(event)
            except BaseException as error:
                push(error)
            finally:
                push(None)

        threading.Thread(target=produce, daemon=True).start()

        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    await self._send_event(
                        send,
                        "failed",
                        {
                            "type": "failed",
                            "error": {
                                "code": type(item).__name__,
                                "message": str(item),
                            },
                        },
                    )
                    continue
                await self._send_event(
                    send,
                    item.type,
                    self._event_payload(item, session_id),
                )
        except Exception:
            return
        finally:
            try:
                await send(
                    {
                        "type": "http.response.body",
                        "body": b"",
                        "more_body": False,
                    }
                )
            except Exception:
                pass

    def _event_payload(self, event, session_id) -> dict:
        payload = {"type": event.type, "attempt": event.attempt}
        if event.agent:
            payload["agent"] = event.agent
        if event.text:
            payload["text"] = event.text
        if event.result is not None:
            payload["result"] = self._result_payload(event.result, None)
        if event.error is not None:
            payload["error"] = {
                "code": type(event.error).__name__,
                "message": str(event.error),
            }
        if session_id is not None:
            payload["session_id"] = session_id
        return payload

    async def _send_event(self, send, event_type: str, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False)
        chunk = f"event: {event_type}\ndata: {data}\n\n".encode("utf-8")
        await send(
            {
                "type": "http.response.body",
                "body": chunk,
                "more_body": True,
            }
        )

    def _submit_job(self, endpoint: Endpoint, body: bytes):
        try:
            value, session_id = self._prepare(endpoint, body)
        except _BadRequest as error:
            return error.status, _error(error.code, error.message)

        job_id = uuid.uuid4().hex
        now = time.time()
        job = {
            "id": job_id,
            "status": "queued",
            "session_id": session_id,
            "result": None,
            "error": None,
            "created": now,
            "updated": now,
        }
        self.store.save_job(job)

        def save():
            job["updated"] = time.time()
            self.store.save_job(job)

        def run():
            job["status"] = "running"
            save()
            try:
                result = self._execute(endpoint, value, session_id)
                job["result"] = self._result_payload(result, None)
                job["status"] = "succeeded"
            except SklError as error:
                job["status"] = "failed"
                job["error"] = {
                    "code": type(error).__name__,
                    "message": str(error),
                }
            except Exception:
                job["status"] = "failed"
                job["error"] = {
                    "code": "InternalError",
                    "message": "internal server error",
                }
            save()

        threading.Thread(target=run, daemon=True).start()
        return 202, {"id": job_id, "status": "queued"}

    def _job_status(self, job_id: str):
        job = self.store.load_job(job_id)
        if job is None:
            return 404, _error(
                "NotFound", f"unknown job {job_id!r}"
            )
        return 200, job

    def _traces(self, query_string: bytes):
        limit = 50
        if query_string:
            try:
                params = parse_qs(
                    query_string.decode("utf-8", "replace")
                )
            except Exception:
                params = {}
            raw = params.get("limit", [None])[0]
            if raw is not None:
                try:
                    limit = int(raw)
                except ValueError:
                    return 400, _error(
                        "BadRequest", "limit must be an integer"
                    )
                if limit < 1 or limit > 500:
                    return 400, _error(
                        "BadRequest", "limit must be between 1 and 500"
                    )
        return 200, self.store.list_traces(limit)

    def _metrics(self):
        records = self.store.list_traces(1000)
        succeeded = sum(
            1 for record in records if record.get("status") == "succeeded"
        )
        failed = sum(
            1 for record in records if record.get("status") == "failed"
        )
        total_tokens = sum(
            int((record.get("usage") or {}).get("total_tokens") or 0)
            for record in records
        )
        total_duration = sum(
            float(record.get("duration") or 0) for record in records
        )
        return 200, {
            "runs": len(records),
            "succeeded": succeeded,
            "failed": failed,
            "total_tokens": total_tokens,
            "total_duration": total_duration,
            "average_duration": (
                total_duration / len(records) if records else 0.0
            ),
        }

    def _headers(self, content_type: bytes = b"application/json"):
        headers = [(b"content-type", content_type)]
        if self.cors_origin:
            headers.extend(
                [
                    (
                        b"access-control-allow-origin",
                        self.cors_origin.encode(),
                    ),
                    (
                        b"access-control-allow-methods",
                        b"GET, POST, OPTIONS",
                    ),
                    (
                        b"access-control-allow-headers",
                        b"content-type, authorization",
                    ),
                ]
            )
        return headers

    async def _send(self, send, status: int, payload) -> None:
        body = (
            b""
            if payload is None
            else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        )
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": self._headers(),
            }
        )
        await send({"type": "http.response.body", "body": body})


async def _read_body(receive):
    chunks = []
    total = 0
    while True:
        message = await receive()
        if message.get("type") != "http.request":
            break
        chunk = message.get("body", b"")
        total += len(chunk)
        if total > MAX_BODY_BYTES:
            return None
        chunks.append(chunk)
        if not message.get("more_body", False):
            break
    return b"".join(chunks)


def _normalize(endpoints) -> dict[str, Endpoint]:
    if isinstance(endpoints, MappingABC):
        values = list(endpoints.values())
    else:
        values = list(endpoints)
    result = {}
    for endpoint in values:
        if not isinstance(endpoint, Endpoint):
            raise ConfigError("endpoints must be Endpoint instances")
        if endpoint.name in result:
            raise ConfigError(f"duplicate endpoint: {endpoint.name}")
        result[endpoint.name] = endpoint
    if not result:
        raise ConfigError("at least one endpoint is required")
    return result


def _apply_skill_defaults(runtime: Runtime, endpoints) -> None:
    """Fill endpoint contracts from the skill package when not explicit."""

    for endpoint in endpoints.values():
        skill = runtime.load_skill(endpoint.agent)
        if endpoint.input is None and skill.input is not None:
            endpoint.input = skill.input
        if endpoint.actions or endpoint.output is not None:
            continue
        if skill.mode == "actions" and skill.tools:
            endpoint.actions = tuple(skill.tools)
        elif skill.mode == "json" and skill.output is not None:
            endpoint.output = skill.output


def _error(code: str, message: str) -> dict:
    return {"error": {"code": code, "message": message}}


def _status_for(error: SklError) -> int:
    if isinstance(error, BudgetExceeded):
        return 429
    if isinstance(error, ProviderError):
        return 502
    if isinstance(error, SkillNotFound):
        return 500
    return 400
