"""End-to-end example: topic -> article -> SVG -> Arabic -> quiz -> HTML.

Run from the repository root:

    python3 -m examples.article_pipeline.build "the history of tea"

Without DEEPSEEK_API_KEY it uses a deterministic demo provider, so the full
pipeline and HTML output can be exercised offline.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from skl import Completion, Runtime, default_provider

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


class DemoProvider:
    """Deterministic provider for the offline example and tests."""

    model = "demo"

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
        self.calls.append(name)
        return Completion(
            text=json.dumps(self._payload(name), ensure_ascii=False),
            model="demo",
        )

    def _payload(self, name):
        if name == "article_writer":
            return {
                "title": "The Quiet Power of Tea",
                "article": (
                    "Tea begins as a leaf and ends as a ritual. Across "
                    "centuries and continents, people have turned a simple "
                    "infusion into a pause in the day.\n\n"
                    "The plant is modest, but the practice is not. Water "
                    "temperature, steeping time, and the shape of the cup all "
                    "change what arrives in the glass.\n\n"
                    "Tea also travels well. It has crossed trade routes, "
                    "colonies, and kitchens, picking up local habits while "
                    "keeping its quiet center.\n\n"
                    "Perhaps that is the appeal: a small, repeatable act that "
                    "asks for attention and gives back calm."
                ),
            }
        if name == "svg_illustrator":
            return {
                "svg": (
                    '<svg xmlns="http://www.w3.org/2000/svg" '
                    'viewBox="0 0 800 500">'
                    '<rect width="800" height="500" fill="#0f172a"/>'
                    '<circle cx="250" cy="230" r="120" fill="#38bdf8" '
                    'opacity="0.85"/>'
                    '<circle cx="520" cy="280" r="150" fill="#f472b6" '
                    'opacity="0.65"/>'
                    '<path d="M70 420 C 250 300, 550 500, 730 350" '
                    'stroke="#fde68a" stroke-width="10" fill="none"/>'
                    '<path d="M300 150 C 360 90, 460 90, 520 150" '
                    'stroke="#e2e8f0" stroke-width="6" fill="none"/>'
                    "</svg>"
                )
            }
        if name == "translator_ar":
            return {
                "title": "القوة الهادئة للشاي",
                "article": (
                    "يبدأ الشاي ورقةً وينتهي طقسًا. وعلى مدى قرون وقارات، "
                    "حوّل الناس نقيعًا بسيطًا إلى وقفة في اليوم.\n\n"
                    "النبتة متواضعة، لكن الممارسة ليست كذلك. درجة حرارة "
                    "الماء ومدة النقع وشكل الكوب تغيّر ما يصل إلى الكأس.\n\n"
                    "يسافر الشاي جيدًا أيضًا. عبر طرق التجارة والمستعمرات "
                    "والمطابخ، واكتسب عادات محلية مع احتفاظه بمركزه الهادئ."
                ),
            }
        if name == "quiz_maker":
            return {
                "questions": [
                    {
                        "question": "What does tea begin as?",
                        "options": ["A leaf", "A root", "A seed", "A flower"],
                        "answer": "A leaf",
                    },
                    {
                        "question": "What changes what arrives in the glass?",
                        "options": [
                            "Water temperature",
                            "The color of the table",
                            "The time of day",
                            "The size of the room",
                        ],
                        "answer": "Water temperature",
                    },
                    {
                        "question": "What does tea ask for?",
                        "options": [
                            "Attention",
                            "Speed",
                            "Silence",
                            "Company",
                        ],
                        "answer": "Attention",
                    },
                ]
            }
        return {"text": f"[demo] {user}"}


@dataclass
class Document:
    article: Article
    illustration: Illustration
    arabic: ArabicArticle
    quiz: Quiz


def generate(topic: str, runtime: Runtime) -> Document:
    """Run the pipeline: article first, then three independent enrichments."""

    article = runtime.agent("article_writer").run(
        ArticleRequest(topic=topic), output=Article
    ).data
    results = runtime.ask_many(
        [
            (
                "svg_illustrator",
                IllustrationRequest(
                    title=article.title, article=article.article
                ),
                Illustration,
            ),
            (
                "translator_ar",
                TranslationRequest(
                    title=article.title, article=article.article
                ),
                ArabicArticle,
            ),
            (
                "quiz_maker",
                QuizRequest(title=article.title, article=article.article),
                Quiz,
            ),
        ]
    )
    return Document(
        article=article,
        illustration=results[0].data,
        arabic=results[1].data,
        quiz=results[2].data,
    )


def safe_svg(value: str) -> str:
    """Only inline a complete SVG with no scripts, handlers, or external refs."""

    svg = (value or "").strip()
    if not svg.startswith("<svg") or "</svg>" not in svg:
        raise ValueError("illustrator did not return a complete SVG element")
    if re.search(r"<script\b", svg, re.IGNORECASE):
        raise ValueError("generated SVG contains a script")
    if re.search(r"\son[a-z]+\s*=", svg, re.IGNORECASE):
        raise ValueError("generated SVG contains an event handler")
    if re.search(r"<(?:foreignObject|iframe|object|embed)\b", svg, re.IGNORECASE):
        raise ValueError("generated SVG contains embedded content")
    if re.search(
        r"(?:href|src)\s*=\s*[\"'](?:https?:)?//", svg, re.IGNORECASE
    ):
        raise ValueError("generated SVG references an external resource")
    return svg


def _paragraphs(text: str) -> str:
    blocks = [block.strip() for block in (text or "").split("\n\n")]
    return "\n".join(
        f"<p>{html.escape(block)}</p>" for block in blocks if block
    )


def render(document: Document) -> str:
    title = html.escape(document.article.title)
    svg = safe_svg(document.illustration.svg)
    questions = []
    for question in document.quiz.questions:
        options = "".join(
            f"<li>{html.escape(option)}</li>"
            for option in question.options
        )
        questions.append(
            "<li>"
            f"<p>{html.escape(question.question)}</p>"
            f'<ol type="A">{options}</ol>'
            "<details><summary>Show answer</summary>"
            f"<p>{html.escape(question.answer)}</p></details>"
            "</li>"
        )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{
    margin: 0;
    font-family: Georgia, "Times New Roman", serif;
    line-height: 1.65;
    background: #faf7f0;
    color: #1f2933;
  }}
  main {{ max-width: 820px; margin: 0 auto; padding: 2.5rem 1.25rem 5rem; }}
  h1 {{ font-size: clamp(2rem, 5vw, 3.25rem); line-height: 1.1; }}
  h2 {{ margin-top: 3rem; font-size: 1.4rem; }}
  figure {{ margin: 2rem 0; }}
  figure svg {{ width: 100%; height: auto; border-radius: 14px; display: block; }}
  figcaption {{ color: #616e7c; font-size: .9rem; margin-top: .6rem; }}
  .article p {{ font-size: 1.08rem; }}
  .quiz li {{ margin-bottom: 1.5rem; }}
  details {{ color: #486581; }}
  .arabic {{ direction: rtl; text-align: right; font-family: "Noto Naskh Arabic",
             "Geeza Pro", "Times New Roman", serif; }}
  .arabic p {{ font-size: 1.15rem; }}
  @media (prefers-color-scheme: dark) {{
    body {{ background: #111827; color: #e5e7eb; }}
    figcaption, details {{ color: #9ca3af; }}
  }}
</style>
</head>
<body>
<main>
  <h1>{title}</h1>
  <figure>
    {svg}
    <figcaption>Illustration generated from the article.</figcaption>
  </figure>
  <section class="article">
    {_paragraphs(document.article.article)}
  </section>
  <section class="quiz">
    <h2>Quiz</h2>
    <ol>{''.join(questions)}</ol>
  </section>
  <section class="arabic" lang="ar" dir="rtl">
    <h2>{html.escape(document.arabic.title)}</h2>
    {_paragraphs(document.arabic.article)}
  </section>
</main>
</body>
</html>
"""


def build(topic: str, out: str, *, demo: bool = False) -> Path:
    provider = (
        DemoProvider()
        if demo or not os.environ.get("DEEPSEEK_API_KEY")
        else default_provider()
    )
    with Runtime(FOLDER, provider=provider) as runtime:
        document = generate(topic, runtime)
    path = Path(out)
    path.write_text(render(document), encoding="utf-8")
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Build an HTML article with illustration, quiz, and translation."
    )
    parser.add_argument("topic", nargs="?", help="subject of the article")
    parser.add_argument("--out", default="article.html", help="output HTML path")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="use the deterministic demo provider",
    )
    args = parser.parse_args(argv)

    topic = args.topic or input("Topic: ").strip()
    if not topic:
        parser.error("a topic is required")

    demo_mode = args.demo or not os.environ.get("DEEPSEEK_API_KEY")
    if demo_mode:
        print("Demo mode: set DEEPSEEK_API_KEY for a real model.")
    path = build(topic, args.out, demo=demo_mode)
    print(f"Wrote {path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
