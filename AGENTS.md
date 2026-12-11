# AGENTS.md

SKL is a Python library for composing model-backed skills. The SDK is the
product: build narrow skill packages and orchestrate them in Python. There is no
scripting language in this repository.

## Vocabulary

- **Agent** — a runnable unit loaded from a skill.
- **Skill** — a file package: `skills/<name>/SKILL.md` + `skill.json`. Flat
  `.md` skills remain loadable for tests and legacy code, but application
  projects must use packages.
- **Runtime** — owns the provider, budget, store, sessions, and workers.
- **Host** — the Python application; owns rendering and side effects.

`GLOSSARY.md` is authoritative if terms conflict.

## Build a feature

### 1. Decompose into narrow skills

Name each step, its input fields, its output fields, and whether it depends on
another step. Give each skill one job. Independent steps run in parallel.

Done when every step maps to exactly one skill and one contract.

### 2. Create the skill packages

Use `SkillSpec` + `create_skill`, or `skl-skill`. Choose `mode="json"` when
Python reads fields, `mode="text"` for prose, and `mode="actions"` for tools.
Put the task and rules in the skill's `SKILL.md`, not in Python.

Done when each `skills/<name>/skill.json` validates, the runtime loads it, and
`skl-lint` reports no problems.

### 3. Orchestrate in Python

Use one shared `Runtime`. Dependent steps call `agent.run(...)`; independent
steps use `ask_many(...)` or `stream_many(...)`. Render HTML, JSON, or files in
Python, never inside a skill.

Done when the script produces the requested artifact end to end.

### 4. Verify offline

Use a demo or fake provider. Add a test that runs the pipeline without a network
call. `python3 -m unittest ...` must pass.

Done when a demo run produces the artifact and the suite is green.

## Reference pipeline

The exact “topic → article → SVG → Arabic → quiz → HTML” feature lives in
`examples/article_pipeline/`:

- `setup_skills.py` creates four packages with the creator.
- `build.py` writes the article, then uses `ask_many` for the illustration,
  translation, and quiz, then renders HTML.
- `skills/` contains the generated packages.

The core shape:

```python
with Runtime(FOLDER, provider=default_provider()) as runtime:
    article = runtime.agent("article_writer").run(
        ArticleRequest(topic=topic), output=Article
    ).data
    results = runtime.ask_many([
        ("svg_illustrator", IllustrationRequest(...), Illustration),
        ("translator_ar", TranslationRequest(...), ArabicArticle),
        ("quiz_maker", QuizRequest(...), Quiz),
    ])
page = render(Document(
    article,
    results[0].data,
    results[1].data,
    results[2].data,
))
```

Copy that structure when a user asks for a similar multi-skill pipeline.

## Rules

- Skill instructions are files: `skills/<name>/SKILL.md` plus
  `skills/<name>/skill.json`. Never embed a prompt string in application Python
  and never call `runtime.register(Skill(...))` outside tests. `skl-lint
  <project>` enforces this, and `Runtime` rejects in-memory skills once
  `skills/` exists.
- Create a skill package for each narrow task; keep long prompts out of pipeline code.
- Use one `Runtime` for a pipeline. `run_skill` is for one-off calls.
- Use `ask_many` for independent calls; use `stream_many` / `astream` only for a live UI.
- Escape model text before inserting it into HTML. Validate SVG with `safe_svg`.
- The host owns side effects; tools are proposals the host applies.
- Orchestrate with Python; there is no `.skl` language to update.
- Tests run offline with a demo or fake provider.

## Pointers

- `README.md` — full API, serving, sessions, jobs, and traces.
- `examples/article_pipeline/README.md` — reference pipeline and commands.
- `GLOSSARY.md` — canonical terms.
- `docs/adr/` — architecture decisions.
