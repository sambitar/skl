"""Create the four narrow skills used by the article pipeline.

Run from the repository root:

    python3 -m examples.article_pipeline.setup_skills
    python3 -m examples.article_pipeline.setup_skills --force

The skills are also committed under ``examples/article_pipeline/skills/`` so the
pipeline runs without a setup step.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from skl import SkillSpec, create_skill

from .contracts import (
    ArabicArticle,
    Article,
    ArticleRequest,
    Illustration,
    IllustrationRequest,
    Quiz,
    QuizRequest,
    TranslationRequest,
)

FOLDER = Path(__file__).resolve().parent

ARTICLE_PROMPT = """\
You are a careful magazine writer. Given a topic, write an engaging article of
four to six paragraphs of plain prose. Use clear, concrete language. Do not
invent statistics, quotes, or sources. Give the piece a short title. Do not use
Markdown headings or bullet lists.
"""

SVG_PROMPT = """\
You are an SVG illustrator. Given an article title and body, create one complete,
standalone SVG illustration inspired by the article. Use a viewBox of 0 0 800
500, simple shapes, and a restrained color palette. Do not use external assets,
scripts, event handlers, or embedded fonts. Return only the <svg>...</svg>
element in the svg field.
"""

TRANSLATE_PROMPT = """\
You are a professional English-to-Arabic translator. Translate the title and
article into Modern Standard Arabic. Preserve the meaning and the paragraph
breaks. Do not add commentary, explanations, or transliteration.
"""

QUIZ_PROMPT = """\
You are a quiz writer. From the article, create exactly three multiple-choice
questions. Each question has four options, and the answer field must match one
of those options exactly. Use only facts stated in the article. Do not include
the answers inside the question text.
"""


def specs() -> list:
    return [
        SkillSpec(
            name="article_writer",
            description="Write a short article about a topic.",
            task="Write an article of four to six plain-text paragraphs with a title.",
            instructions=ARTICLE_PROMPT,
            input=ArticleRequest,
            output=Article,
            rules=(
                "Return a short title and the article body.",
                "Plain paragraphs only: no Markdown, lists, or headings.",
            ),
        ),
        SkillSpec(
            name="svg_illustrator",
            description="Illustrate an article with a standalone SVG.",
            task="Create one SVG illustration inspired by the article.",
            instructions=SVG_PROMPT,
            input=IllustrationRequest,
            output=Illustration,
        ),
        SkillSpec(
            name="translator_ar",
            description="Translate an article into Modern Standard Arabic.",
            task="Translate the title and article into Arabic.",
            instructions=TRANSLATE_PROMPT,
            input=TranslationRequest,
            output=ArabicArticle,
        ),
        SkillSpec(
            name="quiz_maker",
            description="Write a three-question multiple-choice quiz.",
            task="Create three questions from the article.",
            instructions=QUIZ_PROMPT,
            input=QuizRequest,
            output=Quiz,
        ),
    ]


def create_skills(root=FOLDER, force: bool = False) -> None:
    for spec in specs():
        create_skill(spec, root, force=force)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Create the article pipeline skills."
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    create_skills(force=args.force)
    print(f"Created skills in {FOLDER / 'skills'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
