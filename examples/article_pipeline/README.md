# Article pipeline

A complete example of the workflow an IDE agent should build from a natural
language request:

> Take a topic, write an article, create an SVG illustration, translate the
> article to Arabic, add a quiz, and output HTML.

## Run it

```sh
# Offline, deterministic demo provider:
python3 -m examples.article_pipeline.build "the quiet power of tea" --demo

# Real model:
export DEEPSEEK_API_KEY=sk-...
python3 -m examples.article_pipeline.build "the quiet power of tea" --out article.html
```

Without `DEEPSEEK_API_KEY` the script automatically uses the demo provider.

## Files

- `contracts.py` — dataclasses for every input and output.
- `setup_skills.py` — creates the four skill packages with `SkillSpec` /
  `create_skill`.
- `build.py` — the host script: article first, then parallel illustration +
  translation + quiz, then HTML rendering.
- `skills/` — the generated packages, committed so the example runs immediately.

Regenerate the skills after editing `setup_skills.py`:

```sh
python3 -m examples.article_pipeline.setup_skills --force
```

## Pipeline

```text
topic
  └─ article_writer ──> title + article
        ├─ svg_illustrator ──> SVG
        ├─ translator_ar ────> Arabic title + article   (parallel)
        └─ quiz_maker ───────> 3 questions
                                └─ render HTML in Python
```

The three enrichments call `runtime.ask_many`, so they run concurrently. All
side effects (writing the HTML file) happen in Python, not in a skill.

## Safety

Model output is untrusted. Article text is HTML-escaped, and `safe_svg` refuses
incomplete SVGs, scripts, event handlers, embedded content, and external
references before inlining the illustration.

## Test

```sh
python3 -m unittest -v test_article_pipeline
```
