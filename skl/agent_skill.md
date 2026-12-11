---
name: skl
description: Build Python applications with SKL (Agent as a Library). Use when the user wants LLM agents, Markdown skill packages, structured outputs, tool actions, streaming, sessions, background jobs, or an ASGI API. Create skills with SkillSpec/create_skill and orchestrate them with Runtime.
---

# SKL: Agent as a Library

SKL is a Python library. A **skill** is a Markdown prompt plus an optional
manifest with input/output contracts and tools. An **agent** is a skill loaded
into a **Runtime**. The host application owns side effects.

There is no `.skl` scripting language; write orchestration in Python.

## Install

```sh
python3 -m pip install skl-3al
```

Optional extras: `skl-3al[demo]` (Flask), `skl-3al[server]` (uvicorn).

## Build a feature

1. **Decompose** the request into narrow skills. For each, write down its input
   fields, output fields, and whether it depends on another step.
2. **Create** the skills with `SkillSpec` + `create_skill`, or the `skl-skill`
   CLI. Use `mode="json"` when Python reads fields, `"text"` for prose, and
   `"actions"` for tools.
3. **Orchestrate** in Python with one shared `Runtime`. Use `agent.run(...)` for
   dependent steps and `ask_many(...)` for independent steps.
4. **Render** the final artifact (HTML, JSON, files) in Python.
5. **Verify** offline with a demo or fake provider, and run `skl-lint` on the
   project.

## Minimal shape

```python
from dataclasses import dataclass
from skl import Runtime, SkillSpec, create_skill, default_provider

@dataclass
class Request:
    topic: str

@dataclass
class Result:
    title: str
    body: str

create_skill(
    SkillSpec(
        name="writer",
        description="Write a short article about a topic.",
        task="Write four paragraphs with a title.",
        input=Request,
        output=Result,
    ),
    ".",
)

with Runtime(".", provider=default_provider()) as runtime:
    result = runtime.agent("writer").run(
        Request(topic="tea"), output=Result
    )
    print(result.data.title)
```

`create_skill` writes `skills/writer/SKILL.md` and
`skills/writer/skill.json`. The runtime applies the declared input/output
contracts by default.

## Parallel work

```python
results = runtime.ask_many([
    ("illustrator", IllustrationRequest(...), Illustration),
    ("translator", TranslationRequest(...), ArabicArticle),
    ("quiz", QuizRequest(...), Quiz),
])
```

Use `runtime.stream_many(...)` / `astream(...)` for a live UI. Use
`run_skill(name, text)` only for one-off calls; a pipeline should share one
runtime.

## HTTP

```python
from skl import Endpoint, create_app

app = create_app(
    runtime,
    [Endpoint(name="write", agent="writer", input=Request, output=Result)],
)
```

Run it with uvicorn. OpenAPI is served at `/openapi.json`.

## Rules

- Skills MUST be file packages: `skills/<name>/SKILL.md` plus
  `skills/<name>/skill.json`. Never embed a prompt string in Python, and never
  call `runtime.register(Skill(...))` in application code. `Runtime` rejects
  in-memory skills once `skills/` exists; tests can opt out with
  `require_skill_files=False`.
- Run `skl-lint <project>` before finishing. It reports embedded prompts,
  `register()` calls, flat skill files, and missing packages.
- Put prompts in skill packages, not in pipeline code.
- One job per skill; one shared runtime per pipeline.
- Escape model text before HTML; validate SVG before inlining.
- The host owns side effects; tools are proposals.
- Tests run offline with a demo or fake provider; assert on structure and
  validation, not on model prose.
