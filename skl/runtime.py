"""The embeddable runtime: skills, workers, budget, and typed results."""

from __future__ import annotations

import asyncio
import queue
import re
import threading
import time
import uuid
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import AsyncIterator, Iterable, Iterator

from .actions import plan_spec
from .errors import (
    BatchAskError,
    BudgetExceeded,
    ConfigError,
    ContractError,
    SklError,
    SkillNotFound,
)
from .output import (
    OutputSpec,
    coerce_output,
    serialize_input,
    to_jsonable,
)
from .provider import Completion, Provider, StreamChunk, Usage, default_provider
from .session import Session
from .skill import Skill, load_skill_package, parse_skill
from .store import MemoryStore, Store

MAX_AGENT_REQUESTS = 20


@dataclass(frozen=True)
class Result:
    """One completed agent call."""

    text: str
    skill: str
    model: str | None = None
    usage: Usage | None = None
    duration: float = 0.0
    data: object | None = None
    attempts: int = 1


@dataclass(frozen=True)
class StreamEvent:
    """One event in a streamed run.

    ``type`` is ``started``, ``delta``, ``repair``, ``finished``, or ``failed``.
    A stream always ends with ``finished`` or ``failed``.
    """

    type: str
    text: str = ""
    result: Result | None = None
    error: SklError | None = None
    attempt: int = 1
    agent: str = ""
    call: int = 0


@dataclass(frozen=True)
class RunRecord:
    """One recorded run, suitable for logs, metrics, or traces."""

    id: str
    agent: str
    status: str
    model: str | None = None
    session_id: str | None = None
    attempts: int = 0
    duration: float = 0.0
    usage: Usage | None = None
    error: str | None = None
    created: float = 0.0
    kind: str = "run"


class Agent:
    """A runnable agent: a skill bound to a runtime and a provider."""

    def __init__(self, runtime: "Runtime", skill: Skill):
        self.runtime = runtime
        self.skill = skill

    @property
    def name(self) -> str:
        return self.skill.name

    @property
    def version(self) -> str | None:
        return self.skill.version

    @property
    def instructions(self) -> str:
        return self.skill.instructions

    def run(
        self,
        text: object,
        *,
        output=None,
        actions=None,
        repair_attempts: int = 1,
        history=None,
    ) -> Result:
        return self.runtime.ask(
            self.skill.name,
            text,
            output=output,
            actions=actions,
            repair_attempts=repair_attempts,
            history=history,
        )

    def ask(
        self,
        text: object,
        *,
        output=None,
        actions=None,
        repair_attempts: int = 1,
        history=None,
    ) -> Result:
        return self.run(
            text,
            output=output,
            actions=actions,
            repair_attempts=repair_attempts,
            history=history,
        )

    async def arun(
        self,
        text: object,
        *,
        output=None,
        actions=None,
        repair_attempts: int = 1,
        history=None,
    ) -> Result:
        return await self.runtime.aask(
            self.skill.name,
            text,
            output=output,
            actions=actions,
            repair_attempts=repair_attempts,
            history=history,
        )

    def chat(
        self,
        session: Session,
        text: object,
        *,
        output=None,
        actions=None,
        repair_attempts: int = 1,
    ) -> Result:
        """Continue a session; the turn is recorded only on success."""

        result = self.runtime.ask(
            self.skill.name,
            text,
            output=output,
            actions=actions,
            repair_attempts=repair_attempts,
            history=session.history(),
            session_id=session.id,
        )
        session.append("user", serialize_input(text))
        session.append("assistant", result.text)
        return result

    def stream(
        self,
        text: object,
        *,
        output=None,
        actions=None,
        repair_attempts: int = 1,
        history=None,
    ) -> Iterator[StreamEvent]:
        """Yield stream events for one run. Ends with ``finished`` or ``failed``."""

        return self.runtime.stream(
            self.skill.name,
            text,
            output=output,
            actions=actions,
            repair_attempts=repair_attempts,
            history=history,
        )

    def stream_chat(
        self,
        session: Session,
        text: object,
        *,
        output=None,
        actions=None,
        repair_attempts: int = 1,
    ) -> Iterator[StreamEvent]:
        """Stream a session turn; the turn is recorded on ``finished``."""

        user_text = serialize_input(text)
        for event in self.runtime.stream(
            self.skill.name,
            text,
            output=output,
            actions=actions,
            repair_attempts=repair_attempts,
            history=session.history(),
            session_id=session.id,
        ):
            if event.type == "finished":
                session.append("user", user_text)
                session.append("assistant", event.result.text)
            yield event

    async def astream(
        self,
        text: object,
        *,
        output=None,
        actions=None,
        repair_attempts: int = 1,
        history=None,
    ) -> AsyncIterator[StreamEvent]:
        async for event in self.runtime.astream(
            self.skill.name,
            text,
            output=output,
            actions=actions,
            repair_attempts=repair_attempts,
            history=history,
        ):
            yield event

    async def astream_chat(
        self,
        session: Session,
        text: object,
        *,
        output=None,
        actions=None,
        repair_attempts: int = 1,
    ) -> AsyncIterator[StreamEvent]:
        user_text = serialize_input(text)
        async for event in self.runtime.astream(
            self.skill.name,
            text,
            output=output,
            actions=actions,
            repair_attempts=repair_attempts,
            history=session.history(),
            session_id=session.id,
        ):
            if event.type == "finished":
                session.append("user", user_text)
                session.append("assistant", event.result.text)
            yield event

    def __repr__(self) -> str:
        version = f" {self.version}" if self.version else ""
        return f"<Agent {self.name}{version}>"


# Deprecated alias, kept for one release.
SkillHandle = Agent


class Runtime:
    """Executes skills with a provider, sessions, and a call budget.

    A runtime owns its worker threads and configuration. It never reads process
    state (environment variables, stdin, argv) and never calls ``sys.exit``.
    """

    def __init__(
        self,
        folder: str | Path | None = None,
        *,
        provider: Provider,
        max_requests: int = MAX_AGENT_REQUESTS,
        store: Store | None = None,
        on_trace=None,
        require_skill_files: bool | None = None,
    ):
        if max_requests < 0:
            raise ValueError("max_requests must be zero or greater")
        self.folder = Path(folder).resolve() if folder is not None else None
        if require_skill_files is None:
            require_skill_files = self._default_require_skill_files()
        self.require_skill_files = require_skill_files
        self.provider = provider
        self.max_requests = max_requests
        self.store = store or MemoryStore()
        self.on_trace = on_trace
        self._requests = 0
        self._lock = threading.Lock()
        self._worker_lock = threading.Lock()
        self._skills: dict[str, Skill] = {}
        self._workers: dict[str, "_AgentWorker"] = {}
        self._sessions: dict[str, Session] = {}
        self._session_lock = threading.Lock()
        self._closed = False

    # -- skills ---------------------------------------------------------

    def _default_require_skill_files(self) -> bool:
        """Skills become file-only once the project has a ``skills/`` folder.

        Pass ``require_skill_files=False`` for tests or host-supplied stubs.
        """

        return bool(
            self.folder is not None and (self.folder / "skills").is_dir()
        )

    def register(self, skill: Skill) -> Skill:
        """Register a skill.

        In strict mode (the default once ``<folder>/skills`` exists), only
        skills loaded from a file are accepted. Applications must put their
        instructions in ``skills/<name>/SKILL.md``; use
        ``require_skill_files=False`` for tests and host-supplied stubs.
        """

        if not skill.name:
            raise ConfigError("skill name must not be empty")
        if self.require_skill_files and skill.path is None:
            location = (
                f"{self.folder}/skills/{skill.name}/SKILL.md"
                if self.folder is not None
                else f"skills/{skill.name}/SKILL.md"
            )
            raise ConfigError(
                f"in-memory skill {skill.name!r} is not allowed in this runtime; "
                f"put the instructions in {location} and let the runtime load it"
            )
        with self._worker_lock:
            previous = self._workers.pop(skill.name, None)
            self._skills[skill.name] = skill
        if previous is not None:
            previous.close()
        return skill

    def load_skill(self, name: str) -> Skill:
        """Load ``skills/NAME.md`` or ``NAME.md`` under the runtime folder."""

        name = name.removesuffix(".md")
        if not re.fullmatch(r"\w+", name):
            raise SkillNotFound(f"bad skill name: {name}")

        cached = self._skills.get(name)
        if cached is not None:
            return cached
        if self.folder is None:
            raise SkillNotFound(f"skill not found: {name} (no folder configured)")

        package = self.folder / "skills" / name
        if (package / "skill.json").is_file():
            return self.register(load_skill_package(name, package))
        instructions = package / "SKILL.md"
        if instructions.is_file():
            try:
                text = instructions.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as error:
                raise SkillNotFound(
                    f"could not read skill {name}: {error}"
                ) from error
            return self.register(
                parse_skill(name, text, path=instructions)
            )

        for path in (self.folder / "skills" / f"{name}.md", self.folder / f"{name}.md"):
            if path.is_file():
                try:
                    text = path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError) as error:
                    raise SkillNotFound(
                        f"could not read skill {name}: {error}"
                    ) from error
                return self.register(parse_skill(name, text, path=path))
        raise SkillNotFound(f"skill not found: {name} (expected skills/{name}.md)")

    def agent(self, name: str) -> Agent:
        """Return a runnable agent, e.g. ``runtime.agent("writer").run(text)``."""

        return Agent(self, self.load_skill(name))

    def skill(self, name: str) -> Agent:
        """Deprecated alias for :meth:`agent`."""

        warnings.warn(
            "Runtime.skill() is deprecated; use Runtime.agent()",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.agent(name)

    def session(self, session_id: str, *, max_messages: int = 20) -> Session:
        """Get or create an in-memory conversation session."""

        if not isinstance(session_id, str) or not session_id:
            raise ConfigError("session_id must be a non-empty string")
        if len(session_id) > 128:
            raise ConfigError("session_id is too long (max 128 characters)")
        with self._session_lock:
            session = self._sessions.get(session_id)
            if session is None:
                stored = self.store.load_session(session_id)
                session = Session(
                    session_id,
                    max_messages=max_messages,
                    _messages=list(stored or []),
                    store=self.store,
                )
                self._sessions[session_id] = session
            return session

    # -- calls ----------------------------------------------------------

    @property
    def requests_used(self) -> int:
        return self._requests

    @property
    def requests_remaining(self) -> int:
        return max(0, self.max_requests - self._requests)

    def ask(
        self,
        name: str,
        text: object,
        *,
        output=None,
        actions=None,
        repair_attempts: int = 1,
        history=None,
        session_id: str | None = None,
    ) -> Result:
        """Run one skill synchronously and return its result.

        ``text`` may be a string, a dataclass instance, or a mapping; non-strings
        are serialized as JSON for the model. ``output`` may be a dataclass type
        or a JSON Schema mapping. ``actions`` may be a list of :class:`Tool`;
        when given, the result's ``data`` is an :class:`ActionPlan`. ``output``
        and ``actions`` are mutually exclusive. ``history`` is an optional list
        of prior ``(role, content)`` turns. ``session_id`` is recorded in the run
        trace.

        Failed structured output is retried up to ``repair_attempts`` times, with
        each retry counted against the request budget.
        """

        if actions is not None and output is not None:
            raise ConfigError("output and actions are mutually exclusive")
        _check_repair_attempts(repair_attempts)
        skill = self.load_skill(name)
        self._validate_skill_input(skill, text)
        output, actions = self._resolve_skill_defaults(
            skill, output, actions
        )
        spec = (
            plan_spec(list(actions))
            if actions is not None
            else coerce_output(output)
        )
        payload = serialize_input(text)
        self._reserve(1)

        run_id = uuid.uuid4().hex
        created = time.time()
        started = time.perf_counter()
        try:
            result = self._dispatch(
                skill, payload, spec, repair_attempts, history
            )
        except Exception as error:
            self._emit_trace(
                RunRecord(
                    id=run_id,
                    agent=skill.name,
                    status="failed",
                    session_id=session_id,
                    error=str(error),
                    created=created,
                    duration=time.perf_counter() - started,
                    kind="run",
                )
            )
            raise
        self._emit_trace(
            RunRecord(
                id=run_id,
                agent=skill.name,
                status="succeeded",
                model=result.model,
                session_id=session_id,
                attempts=result.attempts,
                duration=result.duration,
                usage=result.usage,
                created=created,
                kind="run",
            )
        )
        return result

    async def aask(
        self,
        name: str,
        text: object,
        *,
        output=None,
        actions=None,
        repair_attempts: int = 1,
        history=None,
        session_id: str | None = None,
    ) -> Result:
        """Async facade for :meth:`ask`, for asyncio hosts and ASGI servers."""

        return await asyncio.to_thread(
            self.ask,
            name,
            text,
            output=output,
            actions=actions,
            repair_attempts=repair_attempts,
            history=history,
            session_id=session_id,
        )

    def stream(
        self,
        name: str,
        text: object,
        *,
        output=None,
        actions=None,
        repair_attempts: int = 1,
        history=None,
        session_id: str | None = None,
    ) -> Iterator[StreamEvent]:
        """Stream one run as events.

        The final event is ``finished`` or ``failed``. A ``repair`` event means
        validation failed and the next attempt replaces the partial text; the
        caller should clear what it has shown so far.
        """

        if actions is not None and output is not None:
            raise ConfigError("output and actions are mutually exclusive")
        _check_repair_attempts(repair_attempts)
        skill = self.load_skill(name)
        self._validate_skill_input(skill, text)
        output, actions = self._resolve_skill_defaults(
            skill, output, actions
        )
        spec = (
            plan_spec(list(actions))
            if actions is not None
            else coerce_output(output)
        )
        payload = serialize_input(text)
        self._reserve(1)

        started = time.perf_counter()
        run_id = uuid.uuid4().hex
        created = time.time()
        yield StreamEvent(type="started", agent=skill.name)

        total_usage = None
        model = None
        attempts = 0
        current_user = payload

        for attempt in range(repair_attempts + 1):
            attempts += 1
            buffer = []
            attempt_usage = None
            completion_model = None
            try:
                for chunk in self._stream_provider(
                    skill, current_user, spec, history
                ):
                    if chunk.text:
                        buffer.append(chunk.text)
                        yield StreamEvent(
                            type="delta",
                            text=chunk.text,
                            attempt=attempts,
                            agent=skill.name,
                        )
                    if chunk.usage is not None:
                        attempt_usage = _add_usage(
                            attempt_usage, chunk.usage
                        )
                    if chunk.model:
                        completion_model = chunk.model
            except Exception as error:
                if not isinstance(error, SklError):
                    error = SklError(f"agent {skill.name} failed: {error}")
                self._emit_trace(
                    RunRecord(
                        id=run_id,
                        agent=skill.name,
                        status="failed",
                        session_id=session_id,
                        error=str(error),
                        created=created,
                        duration=time.perf_counter() - started,
                        attempts=attempts,
                        kind="stream",
                    )
                )
                yield StreamEvent(
                    type="failed",
                    error=error,
                    attempt=attempts,
                    agent=skill.name,
                )
                return

            total_usage = _add_usage(total_usage, attempt_usage)
            model = completion_model or model
            final_text = "".join(buffer)

            if spec is None:
                result = Result(
                    text=final_text,
                    skill=skill.name,
                    model=model or skill.model or self.provider.model,
                    usage=total_usage,
                    duration=time.perf_counter() - started,
                    attempts=attempts,
                )
                self._emit_trace(
                    RunRecord(
                        id=run_id,
                        agent=skill.name,
                        status="succeeded",
                        model=result.model,
                        session_id=session_id,
                        attempts=attempts,
                        duration=result.duration,
                        usage=total_usage,
                        created=created,
                        kind="stream",
                    )
                )
                yield StreamEvent(
                    type="finished",
                    result=result,
                    attempt=attempts,
                    agent=skill.name,
                )
                return

            try:
                data = spec.parse(final_text)
            except ContractError as error:
                if attempt >= repair_attempts:
                    failure = ContractError(
                        f"{skill.name} output did not match the contract: {error}"
                    )
                    self._emit_trace(
                        RunRecord(
                            id=run_id,
                            agent=skill.name,
                            status="failed",
                            session_id=session_id,
                            error=str(failure),
                            created=created,
                            duration=time.perf_counter() - started,
                            attempts=attempts,
                            kind="stream",
                        )
                    )
                    yield StreamEvent(
                        type="failed",
                        error=failure,
                        attempt=attempts,
                        agent=skill.name,
                    )
                    return
                try:
                    self._reserve(1)
                except SklError as budget_error:
                    self._emit_trace(
                        RunRecord(
                            id=run_id,
                            agent=skill.name,
                            status="failed",
                            session_id=session_id,
                            error=str(budget_error),
                            created=created,
                            duration=time.perf_counter() - started,
                            attempts=attempts,
                            kind="stream",
                        )
                    )
                    yield StreamEvent(
                        type="failed",
                        error=budget_error,
                        attempt=attempts,
                        agent=skill.name,
                    )
                    return
                current_user = _repair_text(payload, final_text, error)
                yield StreamEvent(
                    type="repair",
                    error=error,
                    attempt=attempts,
                    agent=skill.name,
                )
                continue

            result = Result(
                text=final_text,
                skill=skill.name,
                model=model or skill.model or self.provider.model,
                usage=total_usage,
                duration=time.perf_counter() - started,
                data=data,
                attempts=attempts,
            )
            self._emit_trace(
                RunRecord(
                    id=run_id,
                    agent=skill.name,
                    status="succeeded",
                    model=result.model,
                    session_id=session_id,
                    attempts=attempts,
                    duration=result.duration,
                    usage=total_usage,
                    created=created,
                    kind="stream",
                )
            )
            yield StreamEvent(
                type="finished",
                result=result,
                attempt=attempts,
                agent=skill.name,
            )
            return

    def stream_many(
        self,
        calls: Iterable[tuple],
        *,
        repair_attempts: int = 1,
    ) -> Iterator[StreamEvent]:
        """Stream several runs concurrently.

        Each call is ``(name, text)`` or ``(name, text, output)``. Events carry a
        ``call`` index. A failed call emits a ``failed`` event without cancelling
        the others. The iterator ends when every call has ended.
        """

        calls = list(calls)
        if not calls:
            return
        _check_repair_attempts(repair_attempts)

        prepared = []
        for call in calls:
            if not isinstance(call, (tuple, list)) or len(call) not in (2, 3):
                raise ConfigError(
                    "stream_many calls must be (name, text) or "
                    "(name, text, output)"
                )
            prepared.append(
                (
                    call[0],
                    call[1],
                    call[2] if len(call) == 3 else None,
                )
            )

        events: queue.Queue = queue.Queue()
        finished = object()

        def worker(index, name, text, output):
            try:
                for event in self.stream(
                    name,
                    text,
                    output=output,
                    repair_attempts=repair_attempts,
                ):
                    events.put(replace(event, call=index))
            except BaseException as error:
                if not isinstance(error, SklError):
                    error = SklError(f"agent {name} failed: {error}")
                events.put(
                    StreamEvent(
                        type="failed",
                        error=error,
                        agent=name,
                        call=index,
                    )
                )
            finally:
                events.put(finished)

        for index, (name, text, output) in enumerate(prepared):
            threading.Thread(
                target=worker,
                args=(index, name, text, output),
                daemon=True,
            ).start()

        remaining = len(prepared)
        while remaining:
            item = events.get()
            if item is finished:
                remaining -= 1
                continue
            yield item

    async def astream(
        self,
        name: str,
        text: object,
        *,
        output=None,
        actions=None,
        repair_attempts: int = 1,
        history=None,
        session_id: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Async facade for :meth:`stream`."""

        async for event in _bridge(
            self.stream(
                name,
                text,
                output=output,
                actions=actions,
                repair_attempts=repair_attempts,
                history=history,
                session_id=session_id,
            )
        ):
            yield event

    async def astream_many(
        self,
        calls: Iterable[tuple],
        *,
        repair_attempts: int = 1,
    ) -> AsyncIterator[StreamEvent]:
        """Async facade for :meth:`stream_many`."""

        async for event in _bridge(
            self.stream_many(
                calls, repair_attempts=repair_attempts
            )
        ):
            yield event

    def ask_many(
        self,
        calls: Iterable[tuple],
        *,
        repair_attempts: int = 1,
    ) -> list[Result]:
        """Run several calls concurrently; return results in input order.

        Each call is ``(name, text)`` or ``(name, text, output)``. A failure in
        any call raises :class:`BatchAskError` with per-index failures; no
        partial result list is returned.
        """

        calls = list(calls)
        if not calls:
            return []
        _check_repair_attempts(repair_attempts)

        prepared = []
        for call in calls:
            if not isinstance(call, (tuple, list)) or len(call) not in (2, 3):
                raise ConfigError(
                    "ask_many calls must be (name, text) or (name, text, output)"
                )
            name, text = call[0], call[1]
            explicit = call[2] if len(call) == 3 else None
            skill = self.load_skill(name)
            self._validate_skill_input(skill, text)
            if explicit is not None:
                spec = coerce_output(explicit)
            elif skill.mode == "json" and skill.output is not None:
                spec = coerce_output(skill.output)
            elif skill.mode == "actions" and skill.tools:
                spec = plan_spec(list(skill.tools))
            else:
                spec = None
            prepared.append(
                (skill, serialize_input(text), spec)
            )

        self._reserve(len(calls))
        started = time.perf_counter()
        created = [time.time() for _ in calls]
        run_ids = [uuid.uuid4().hex for _ in calls]
        workers = [
            (self._worker(skill), text, spec)
            for skill, text, spec in prepared
        ]

        boxes: list[queue.Queue] = []
        for worker, text, spec in workers:
            box: queue.Queue = queue.Queue()
            worker.inbox.put((text, spec, repair_attempts, None, box))
            boxes.append(box)

        results: list[Result | None] = [None] * len(calls)
        failures: dict[int, Exception] = {}
        for index, box in enumerate(boxes):
            ok, value = box.get()
            if ok:
                results[index] = value
            else:
                failures[index] = value

        for index, result in enumerate(results):
            skill = prepared[index][0]
            if result is not None:
                self._emit_trace(
                    RunRecord(
                        id=run_ids[index],
                        agent=skill.name,
                        status="succeeded",
                        model=result.model,
                        attempts=result.attempts,
                        duration=result.duration,
                        usage=result.usage,
                        created=created[index],
                        kind="batch",
                    )
                )
            else:
                error = failures.get(index)
                self._emit_trace(
                    RunRecord(
                        id=run_ids[index],
                        agent=skill.name,
                        status="failed",
                        error=str(error),
                        created=created[index],
                        duration=time.perf_counter() - started,
                        kind="batch",
                    )
                )

        if failures:
            raise BatchAskError(sorted(failures.items()))
        return [result for result in results if result is not None]

    async def aask_many(
        self,
        calls: Iterable[tuple],
        *,
        repair_attempts: int = 1,
    ) -> list[Result]:
        """Async facade for :meth:`ask_many`."""

        return await asyncio.to_thread(
            self.ask_many,
            calls,
            repair_attempts=repair_attempts,
        )

    def close(self) -> None:
        """Stop worker threads. Idempotent; safe to call from ``finally``."""

        with self._worker_lock:
            workers = list(self._workers.values())
            self._workers.clear()
            self._closed = True
        for worker in workers:
            worker.close()

    def __enter__(self) -> "Runtime":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    # -- internals ------------------------------------------------------

    def _reserve(self, count: int) -> None:
        with self._lock:
            if self._closed:
                raise SklError("runtime is closed")
            if self._requests + count > self.max_requests:
                raise BudgetExceeded(
                    f"agent request limit of {self.max_requests} exceeded"
                )
            self._requests += count

    def _emit_trace(self, record: RunRecord) -> None:
        """Record a run. Trace failures never fail the user's call."""

        try:
            self.store.save_trace(to_jsonable(record))
        except Exception:
            pass
        if self.on_trace is not None:
            try:
                self.on_trace(record)
            except Exception:
                pass

    def _validate_skill_input(self, skill: Skill, text) -> None:
        if skill.input is None:
            return
        value = text if isinstance(text, str) else to_jsonable(text)
        coerce_output(skill.input).parse_value(value)

    def _resolve_skill_defaults(self, skill: Skill, output, actions):
        if actions is None and output is None:
            if skill.mode == "actions" and skill.tools:
                return None, list(skill.tools)
            if skill.mode == "json" and skill.output is not None:
                return skill.output, None
        return output, actions

    def _dispatch(
        self,
        skill: Skill,
        text: str,
        spec: OutputSpec | None,
        repair_attempts: int,
        history,
    ) -> Result:
        return self._worker(skill).ask(
            text, spec, repair_attempts, history
        )

    def _worker(self, skill: Skill) -> "_AgentWorker":
        with self._worker_lock:
            if self._closed:
                raise SklError("runtime is closed")
            worker = self._workers.get(skill.name)
            if worker is None:
                worker = _AgentWorker(self, skill)
                self._workers[skill.name] = worker
            return worker

    def _complete(
        self,
        skill: Skill,
        text: str,
        spec: OutputSpec | None,
        repair_attempts: int,
        history,
    ) -> Result:
        started = time.perf_counter()
        system = skill.instructions
        response_format = None
        if spec is not None:
            system = f"{system}\n\n{spec.instruction()}"
            response_format = {"type": "json_object"}

        completions = [
            self._call_provider(
                skill, system, text, response_format, history
            )
        ]
        if spec is None:
            return self._result(skill, completions, started)

        completion = completions[0]
        for attempt in range(repair_attempts + 1):
            try:
                data = spec.parse(completion.text)
                return self._result(skill, completions, started, data=data)
            except ContractError as error:
                if attempt >= repair_attempts:
                    raise ContractError(
                        f"{skill.name} output did not match the contract: {error}"
                    ) from error
                self._reserve(1)
                completion = self._call_provider(
                    skill,
                    system,
                    _repair_text(text, completion.text, error),
                    response_format,
                    history,
                )
                completions.append(completion)
        raise ContractError(
            f"{skill.name} output did not match the contract"
        )  # pragma: no cover

    def _call_provider(
        self,
        skill: Skill,
        system: str,
        user: str,
        response_format: dict | None,
        history,
    ) -> Completion:
        kwargs = {
            "system": system,
            "user": user,
            "model": skill.model,
            "name": skill.name,
        }
        # Old providers that predate these features do not accept the
        # keywords; only pass them when actually used.
        if response_format is not None:
            kwargs["response_format"] = response_format
        if history:
            kwargs["history"] = list(history)
        try:
            return self.provider.complete(**kwargs)
        except Exception as error:
            raise SklError(f"agent {skill.name} failed: {error}") from error

    def _stream_provider(
        self,
        skill: Skill,
        user: str,
        spec: OutputSpec | None,
        history,
    ):
        system = skill.instructions
        response_format = None
        if spec is not None:
            system = f"{system}\n\n{spec.instruction()}"
            response_format = {"type": "json_object"}

        kwargs = {
            "system": system,
            "user": user,
            "model": skill.model,
            "name": skill.name,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        if history:
            kwargs["history"] = list(history)

        if hasattr(self.provider, "stream"):
            try:
                yield from self.provider.stream(**kwargs)
                return
            except Exception as error:
                raise SklError(
                    f"agent {skill.name} failed: {error}"
                ) from error

        try:
            completion = self.provider.complete(**kwargs)
        except Exception as error:
            raise SklError(f"agent {skill.name} failed: {error}") from error
        yield StreamChunk(
            text=completion.text,
            model=completion.model,
            usage=completion.usage,
        )

    def _result(
        self,
        skill: Skill,
        completions: list[Completion],
        started: float,
        data: object | None = None,
    ) -> Result:
        completion = completions[-1]
        return Result(
            text=completion.text,
            skill=skill.name,
            model=completion.model or skill.model or self.provider.model,
            usage=_merge_usage(completions),
            duration=time.perf_counter() - started,
            data=data,
            attempts=len(completions),
        )


class _AgentWorker:
    """An idle thread that sleeps on its inbox until a job arrives."""

    def __init__(self, runtime: Runtime, skill: Skill):
        self.runtime = runtime
        self.skill = skill
        self.inbox: queue.Queue = queue.Queue()
        self._closed = False
        self._thread = threading.Thread(
            target=self._wait_for_work,
            name=f"skl-{skill.name}",
            daemon=True,
        )
        self._thread.start()

    def _wait_for_work(self) -> None:
        while True:
            job = self.inbox.get()
            if job is None:
                return
            text, spec, repair_attempts, history, reply = job
            try:
                reply.put(
                    (
                        True,
                        self.runtime._complete(
                            self.skill,
                            text,
                            spec,
                            repair_attempts,
                            history,
                        ),
                    )
                )
            except Exception as error:
                reply.put((False, error))

    def ask(
        self,
        text: str,
        spec: OutputSpec | None,
        repair_attempts: int,
        history,
    ) -> Result:
        reply: queue.Queue = queue.Queue()
        self.inbox.put((text, spec, repair_attempts, history, reply))
        ok, value = reply.get()
        if not ok:
            raise value
        return value

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.inbox.put(None)
        self._thread.join(timeout=2)


async def _bridge(iterator) -> AsyncIterator[StreamEvent]:
    """Bridge a blocking event iterator into an async iterator."""

    loop = asyncio.get_running_loop()
    queue_: asyncio.Queue = asyncio.Queue()

    def push(item):
        try:
            loop.call_soon_threadsafe(queue_.put_nowait, item)
        except RuntimeError:
            pass

    def produce():
        try:
            for item in iterator:
                push(item)
        except BaseException as error:
            push(error)
        finally:
            push(None)

    threading.Thread(target=produce, daemon=True).start()

    while True:
        item = await queue_.get()
        if item is None:
            return
        if isinstance(item, BaseException):
            raise item
        yield item


def _check_repair_attempts(value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ConfigError("repair_attempts must be an integer >= 0")


def _merge_usage(completions: list[Completion]) -> Usage | None:
    usages = [item.usage for item in completions if item.usage is not None]
    if not usages:
        return None

    def total(attribute: str) -> int | None:
        values = [
            getattr(usage, attribute)
            for usage in usages
            if getattr(usage, attribute) is not None
        ]
        return sum(values) if values else None

    return Usage(
        prompt_tokens=total("prompt_tokens"),
        completion_tokens=total("completion_tokens"),
        total_tokens=total("total_tokens"),
    )


def _add_usage(
    left: Usage | None, right: Usage | None
) -> Usage | None:
    if left is None:
        return right
    if right is None:
        return left

    def add(first, second):
        if first is None and second is None:
            return None
        return (first or 0) + (second or 0)

    return Usage(
        prompt_tokens=add(left.prompt_tokens, right.prompt_tokens),
        completion_tokens=add(
            left.completion_tokens, right.completion_tokens
        ),
        total_tokens=add(left.total_tokens, right.total_tokens),
    )


def _repair_text(original: str, previous: str, error: ContractError) -> str:
    excerpt = previous.strip()
    if len(excerpt) > 4000:
        excerpt = excerpt[:4000] + "\n...[truncated]"
    return (
        f"{original}\n\n"
        "Your previous reply was rejected because it did not satisfy the "
        "required JSON contract.\n"
        f"Previous reply:\n{excerpt}\n\n"
        f"Validation error: {error}\n\n"
        "Reply again with only corrected JSON."
    )


def run_skill(
    name: str,
    text: object,
    *,
    folder: str | Path = ".",
    provider: Provider | None = None,
    output=None,
    actions=None,
    repair_attempts: int = 1,
    history=None,
    runtime: Runtime | None = None,
) -> Result:
    """One-shot convenience: run a skill and close the owned runtime.

    ``run_skill("unscramble", text)`` is shorthand for creating a runtime,
    loading the skill, and calling :meth:`Agent.run`. Pass ``runtime=`` to reuse
    an existing runtime; it is then left open for the caller.
    """

    owns = runtime is None
    if runtime is None:
        runtime = Runtime(folder, provider=provider or default_provider())
    try:
        return runtime.agent(name).run(
            text,
            output=output,
            actions=actions,
            repair_attempts=repair_attempts,
            history=history,
        )
    finally:
        if owns:
            runtime.close()
