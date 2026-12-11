# SKL — Agent as a Library (3aL)

**Embed model-backed agents in Python applications the same way you use any other library — with typed contracts, zero runtime dependencies, and host-owned side effects.**

[![CI](https://github.com/sambitar/skl/actions/workflows/ci.yml/badge.svg)](https://github.com/sambitar/skl/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/skl-3al.svg)](https://pypi.org/project/skl-3al/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](pyproject.toml)

SKL lets your application import and compose LLM-powered skills in ordinary Python code instead of adopting a heavy agent framework, spinning up a separate agent microservice, or scattering fragile prompt strings across your codebase.

---

## Why SKL?

Most LLM integrations start simple and quickly turn into spaghetti: prompt strings buried in business logic, brittle `json.loads()` wrappers, unbounded retry loops, and unsafe tool execution.

SKL gives you a clean architectural boundary:

- **Skills are files, not inline strings.** Each skill lives in `skills/<name>/` (`SKILL.md` + `skill.json`) where humans can review, version, and lint it with `skl-lint`.
- **Typed contracts with auto-repair.** Pass a Python `@dataclass` or JSON Schema as `output=`. SKL validates the model's JSON, constructs the dataclass, and automatically retries with the validation error if the output is malformed — all within your token/request budget.
- **Host-owned side effects (Propose / Apply).** Agents never get direct database or network access. They return an `ActionPlan` of typed `Tool` proposals; your application decides what to execute.
- **Zero-dependency core.** Pure Python 3.9+ standard library. No bloated dependency tree.
- **Concurrency, streaming, and sessions built in.** Run independent skills in parallel (`ask_many`, `stream_many`), stream SSE/async events, and persist conversation sessions, background jobs, and run traces to SQLite.
- **Instant ASGI API + OpenAPI.** Expose any agent as a typed HTTP/SSE endpoint with `create_app()` — complete with `/openapi.json` for frontend codegen.
- **Offline-first testing.** Built-in `PracticeProvider` lets you run pipelines, demos, and unit tests deterministically with zero API calls or cost.

---

## 30-Second Quickstart

```python
from dataclasses import dataclass
from skl import DeepSeekProvider, Runtime, default_provider

@dataclass
class Summary:
    title: str
    bullets: list[str]

# Uses DEEPSEEK_API_KEY if set, or falls back to offline PracticeProvider
with Runtime("my_project", provider=default_provider()) as runtime:
    result = runtime.agent("summarizer").run(
        "Explain why typed contracts matter for LLM apps.",
        output=Summary,
    )
    print(result.data.title)
    print(result.data.bullets)
```

---

## Installation

Requires **Python 3.9+**.

```sh
# Install from PyPI
pip install skl-3al

# Or install from a local clone
pip install -e .

# Optional extras for the Flask demo, ASGI server, or packaging tools
pip install -e '.[demo,server,dev]'
```

> The PyPI package is `skl-3al`; the Python import is `skl`. Installing it also provides the `skl-skill`, `skl-lint`, and `skl-agent` CLI tools.

---

## Core Workflows

### 1. Contract-First Skill Packages

In SKL, each capability is a self-contained directory under `skills/`:

```text
skills/invoice_fields/
  SKILL.md      # Human-readable instructions & rules
  skill.json    # Version, model, mode, input/output JSON Schemas, tools
```

Scaffold a new skill package from the CLI or Python:

```sh
skl-skill invoice_fields \
  --description "Extract structured fields from an invoice." \
  --task "Read the invoice text and return its number and total." \
  --output-schema invoice_fields.schema.json
```

Or in Python with `@dataclass` contracts:

```python
from dataclasses import dataclass
from skl import SkillSpec, create_skill

@dataclass
class InvoiceText:
    text: str

@dataclass
class InvoiceFields:
    number: str
    total: float

create_skill(SkillSpec(
    name="invoice_fields",
    description="Extract structured fields from an invoice.",
    task="Read the invoice text and return its number and total.",
    input=InvoiceText,
    output=InvoiceFields,
))
```

Once created, `Runtime` automatically enforces the package's input/output contracts:

```python
with Runtime("my_project", provider=provider) as runtime:
    result = runtime.agent("invoice_fields").run(
        InvoiceText(text="Invoice INV-1042: $95.00")
    )
    print(result.data)  # {"number": "INV-1042", "total": 95.0}
```

Run `skl-lint` in CI or locally to ensure no raw prompt strings or un-packaged skills sneak into your codebase:

```sh
skl-lint path/to/project
```

---

### 2. Structured Outputs & Automatic Repair

Pass any `@dataclass` (including nested dataclasses, `Optional[T]`, `list[T]`, `dict[str, T]`, `Literal[...]`, and `tuple[T, ...]`) or a JSON Schema dict as `output=`:

```python
from dataclasses import dataclass

@dataclass
class Article:
    title: str
    tags: list[str]

result = runtime.agent("writer").run(
    "Write a short article about tea.",
    output=Article,
)
result.data      # Article(title=..., tags=[...])
result.attempts  # Total model calls used, including repairs
result.usage     # Aggregated token usage across all attempts
```

If the model returns invalid JSON or misses a required field, SKL automatically retries up to `repair_attempts` (default `1`), feeding the validation error back to the model while respecting `Runtime(..., max_requests=20)`.

---

### 3. Safe Tool Use (Propose / Apply)

Instead of letting an LLM execute arbitrary code or mutate your database directly, SKL uses a **propose/apply** model:

```python
from dataclasses import dataclass
from skl import Tool

@dataclass
class UpdateNote:
    note_id: str
    text: str

def update_note(note_id: str, text: str) -> str:
    ...  # Your app's database write or API call

tool = Tool(
    name="update_note",
    description="Replace the text of an existing note.",
    input=UpdateNote,
    handler=update_note,
)

plan = runtime.agent("editor").run("Fix note 7.", actions=[tool]).data

for action in plan.actions:
    print(action.tool, action.arguments, action.reason)
    # Your application inspects, authorizes, and decides whether to apply:
    tool.call(action.arguments)
```

Invalid tool names or arguments are caught and repaired automatically before your code ever sees `plan.actions`.

---

### 4. Parallel Multi-Skill Pipelines

Compose dependent and independent steps in plain Python. `runtime.ask_many()` executes independent calls concurrently on per-agent worker threads and returns results in input order:

```text
topic
  └─ article_writer ──> title + article
        ├─ svg_illustrator ──> SVG
        ├─ translator_ar ────> Arabic title + article   (parallel)
        └─ quiz_maker ───────> 3 questions
                                └─ render HTML in Python
```

```python
with Runtime("examples/article_pipeline", provider=default_provider()) as runtime:
    article = runtime.agent("article_writer").run(
        ArticleRequest(topic=topic), output=Article
    ).data

    svg_res, ar_res, quiz_res = runtime.ask_many([
        ("svg_illustrator", IllustrationRequest(title=article.title), Illustration),
        ("translator_ar", TranslationRequest(title=article.title, body=article.body), ArabicArticle),
        ("quiz_maker", QuizRequest(body=article.body), Quiz),
    ])
```

---

### 5. Streaming, Async, and Sessions

**Streaming** emits typed `StreamEvent` objects (`started`, `delta`, `repair`, `finished`, `failed`), with full support for structured-output validation and parallel streams:

```python
# Single stream
for event in runtime.agent("editor").stream("Fix this note."):
    if event.type == "delta":
        print(event.text, end="", flush=True)
    elif event.type == "finished":
        print("\nDone:", event.result.text)

# Parallel streams
for event in runtime.stream_many([
    ("writer", "Draft one."),
    ("translator", "Translate one."),
]):
    print(event.call, event.type, event.text)
```

**Async** hosts can use `await agent.arun(...)`, `await runtime.aask(...)`, `async for event in agent.astream(...)`, `runtime.astream_many(...)`, and `agent.astream_chat(...)`.

**Sessions** maintain multi-turn conversation memory (default last 20 turns):

```python
session = runtime.session("user-123")
first = runtime.agent("editor").chat(session, "Draft an intro for my blog.")
second = runtime.agent("editor").chat(session, "Make it punchier.")
```

---

### 6. Serve a Typed HTTP / SSE API + OpenAPI

`create_app()` turns your `Runtime` and typed `Endpoint` definitions into a **dependency-free ASGI application** with request validation, SSE streaming, background jobs, metrics, and an OpenAPI 3.1 spec:

```python
from dataclasses import dataclass
from skl import Endpoint, Runtime, SqliteStore, create_app

@dataclass
class EditRequest:
    note: str

@dataclass
class ImprovedNote:
    note: str
    changes: list[str]

store = SqliteStore("skl.sqlite3")
runtime = Runtime("project", provider=provider, store=store)

app = create_app(
    runtime,
    [Endpoint(name="edit", agent="editor", input=EditRequest, output=ImprovedNote)],
    cors_origin="https://your.app",
)
```

Run it with any ASGI server:

```sh
pip install -e '.[server]'
uvicorn examples.api_app:app --reload
```

**Built-in routes:**

| Method & Path | Description |
|---|---|
| `POST /agents/{name}/runs` | Synchronous run (`{"input": ..., "session_id": ...}`) |
| `POST /agents/{name}/runs/stream` | Server-Sent Events (`text/event-stream`) |
| `POST /agents/{name}/runs/jobs` | Enqueue background job (`202` + `job_id`) |
| `GET /jobs/{job_id}` | Poll background job status & result |
| `GET /traces?limit=50` | Recent `RunRecord` traces (newest first) |
| `GET /metrics` | Run counts, success/failure totals, tokens, duration |
| `GET /openapi.json` | OpenAPI schema (generate TS types with `openapi-typescript`) |
| `GET /agents` | List registered agents & contracts |
| `GET /health` | Health check |

> **Security note:** `create_app()` intentionally includes no authentication layer — mount it behind your application's existing auth middleware.

---

### 7. Budgets, Persistence & Observability

- **Request budgets:** `Runtime(..., max_requests=20)` caps total model calls per runtime and raises `BudgetExceeded` (mapped to HTTP `429`) when exhausted.
- **Persistence:** Swap `MemoryStore()` for `SqliteStore("skl.sqlite3")` to persist sessions, job records, and run traces across restarts.
- **Tracing hook:** Pass `on_trace=lambda record: ...` to `Runtime` to forward `RunRecord`s (agent, status, attempts, model, tokens, duration, error) to OpenTelemetry or structured logs.

---

## Included Examples

Try every example immediately — all work offline with `PracticeProvider` when `DEEPSEEK_API_KEY` is unset:

1. **Multi-Skill Article Pipeline** ([examples/article_pipeline/](examples/article_pipeline/))
   Generates an HTML page from a topic (`article_writer` → parallel `svg_illustrator`, `translator_ar`, `quiz_maker`):
   ```sh
   python3 article_app.py "the quiet power of tea" --demo
   ```

2. **Flask Notes App** ([examples/notes_app/](examples/notes_app/))
   Demonstrates the host/agent split: the agent proposes an `ImprovedNote`, and the Flask app decides whether to save it:
   ```sh
   pip install -e '.[demo]'
   python3 -m examples.notes_app.app
   # Open http://127.0.0.1:5000
   ```

3. **ASGI Typed API** ([examples/api_app.py](examples/api_app.py))
   Serves the notes editor as a typed JSON/SSE API with OpenAPI:
   ```sh
   pip install -e '.[server]'
   uvicorn examples.api_app:app --reload
   ```

---

## For AI Coding Agents (Claude Code, Codex, Antigravity, etc.)

SKL ships an agent-facing skill (`skl/agent_skill.md`) inside the wheel that teaches IDE coding agents how to decompose tasks into skill packages and orchestrate them cleanly with SKL.

Install it into your project:

```sh
skl-agent install                  # .claude/skills/skl/SKILL.md (Claude Code)
skl-agent install --target agents  # AGENTS.md (generic agents)
skl-agent install --target all     # Both
skl-agent print                    # Print the skill to stdout
```

Or run without installing globally using `pipx` or `uvx`:

```sh
pipx run --spec skl-3al skl-agent install
uvx --from skl-3al skl-agent install
```

---

## Providers

`DeepSeekProvider` speaks the OpenAI-compatible Chat Completions API (configured via `DEEPSEEK_API_KEY`, `SKL_MODEL` defaulting to `deepseek-flash`, `SKL_API_URL`, and `SKL_TIMEOUT`).

You can plug in **any LLM backend** (OpenAI, Anthropic, local Ollama, vLLM, etc.) by implementing the two-method `Provider` protocol:

```python
from typing import Iterator, Protocol, Sequence
from skl import Completion, StreamChunk

class Provider(Protocol):
    model: str | None

    def complete(
        self,
        *,
        system: str,
        user: str,
        model: str | None = None,
        name: str | None = None,
        response_format: dict | None = None,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> Completion: ...

    # Optional: implement for token-by-token streaming
    def stream(self, ...) -> Iterator[StreamChunk]: ...
```

If a provider does not implement `stream()`, SKL automatically falls back to emitting a single `delta` from `complete()`.

---

## API Overview

| Symbol | Purpose |
|---|---|
| `Runtime(folder, provider=..., max_requests=20, store=..., on_trace=...)` | Owns provider, budget, stores, sessions, and worker threads |
| `runtime.agent(name)` / `runtime.ask(name, text)` | Load an agent and run it synchronously |
| `agent.arun(...)` / `runtime.aask(...)` | Async execution for `asyncio` hosts |
| `runtime.ask_many(calls)` | Run independent calls concurrently; returns results in order |
| `agent.stream(...)` / `runtime.stream_many(...)` | Sync streaming (`started`, `delta`, `repair`, `finished`, `failed`) |
| `agent.astream(...)` / `runtime.astream_many(...)` | Async streaming |
| `runtime.session(id)` / `agent.chat(...)` / `agent.astream_chat(...)` | Multi-turn conversation memory |
| `run_skill(name, text)` | One-shot convenience helper (creates and closes its own runtime) |
| `SkillSpec` / `create_skill` | Scaffold contract-first skill packages programmatically |
| `Tool` / `ActionPlan` / `ProposedAction` | Host-controlled propose/apply tool execution |
| `create_app(runtime, endpoints, ...)` | Dependency-free ASGI app with OpenAPI, SSE, jobs, traces, metrics |
| `MemoryStore` / `SqliteStore` | Persistence backends for sessions, jobs, and `RunRecord` traces |
| `SklError` | Base exception (`SkillNotFound`, `ContractError`, `ProviderError`, `BudgetExceeded`, `BatchAskError`) |

---

## Repository Layout

```text
skl/
  __init__.py      Public API exports
  runtime.py       Runtime, Agent, workers, budgets, Result, streaming
  skill.py         Skill file/package parsing and manifest validation
  creator.py       SkillSpec, create_skill, and skl-skill CLI
  lint.py          skl-lint static checks for skill packages & embedded prompts
  output.py        Structured-output JSON Schema validation & dataclass construction
  actions.py       Tool, ActionPlan, and propose/apply validation
  provider.py      Provider protocol, DeepSeekProvider, PracticeProvider
  session.py       Conversation session memory
  store.py         MemoryStore and SqliteStore
  server.py        Dependency-free ASGI adapter, SSE, jobs, OpenAPI
  errors.py        Typed SklError hierarchy
  agent_skill.py   skl-agent CLI installer
  agent_skill.md   Packaged skill for IDE coding agents
  version.py       Package version
examples/
  article_pipeline/  Multi-skill pipeline (topic -> article -> SVG/Arabic/quiz -> HTML)
  notes_app/         Reference Flask host (agent proposes; app saves)
  api_app.py         ASGI + OpenAPI example
tests/             Unit and end-to-end test suite
docs/adr/          Architecture Decision Records
GLOSSARY.md        Canonical terminology
AGENTS.md          Guide for coding agents working in this repo
```

---

## Development & Testing

Run the full test suite (all tests run offline):

```sh
python3 -m unittest discover -s tests -t . -v
```

Build and verify the distribution:

```sh
pip install -e '.[dev]'
python3 -m build
python3 -m twine check dist/*
```

---

## Documentation & Architecture

- [GLOSSARY.md](GLOSSARY.md) — Canonical vocabulary (`3aL`, `Agent`, `Skill`, `Runtime`, `Host`, `Contract`, `ActionPlan`)
- [AGENTS.md](AGENTS.md) — Workflow and rules for coding agents
- [docs/adr/](docs/adr/) — Architecture Decision Records (`0001-sdk-first`, `0002-propose-apply`, `0003-skill-packages`, `0004-python-only`)

## License

[MIT](LICENSE)
