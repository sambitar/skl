"""Tests for the end-to-end article pipeline example."""

import tempfile
import unittest
from pathlib import Path

from skl import Runtime

from examples.article_pipeline.build import (
    DemoProvider,
    build,
    generate,
    render,
    safe_svg,
)
from examples.article_pipeline.setup_skills import create_skills


class ArticlePipelineTests(unittest.TestCase):
    def test_demo_pipeline_generates_all_parts(self):
        with tempfile.TemporaryDirectory() as root:
            create_skills(root)
            provider = DemoProvider()
            runtime = Runtime(root, provider=provider)
            try:
                document = generate("the quiet power of tea", runtime)
            finally:
                runtime.close()

            self.assertEqual(document.article.title, "The Quiet Power of Tea")
            self.assertIn("<svg", document.illustration.svg)
            self.assertEqual(
                document.arabic.title, "القوة الهادئة للشاي"
            )
            self.assertEqual(len(document.quiz.questions), 3)
            self.assertEqual(
                set(provider.calls),
                {
                    "article_writer",
                    "svg_illustrator",
                    "translator_ar",
                    "quiz_maker",
                },
            )

            page = render(document)
            self.assertIn("<!doctype html>", page)
            self.assertIn("The Quiet Power of Tea", page)
            self.assertIn("<svg", page)
            self.assertIn('dir="rtl"', page)
            self.assertIn("What does tea begin as?", page)
            self.assertIn("القوة الهادئة للشاي", page)

    def test_build_writes_an_html_file(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "article.html"
            path = build(
                "the quiet power of tea", str(out), demo=True
            )
            self.assertEqual(path, out)
            text = out.read_text(encoding="utf-8")
            self.assertIn("Quiz", text)
            self.assertIn("<svg", text)

    def test_safe_svg_rejects_unsafe_input(self):
        with self.assertRaises(ValueError):
            safe_svg("<p>not an svg</p>")
        with self.assertRaises(ValueError):
            safe_svg(
                '<svg xmlns="http://www.w3.org/2000/svg">'
                "<script>alert(1)</script></svg>"
            )
        with self.assertRaises(ValueError):
            safe_svg(
                '<svg xmlns="http://www.w3.org/2000/svg">'
                '<image href="https://example.com/x.png"/></svg>'
            )
        self.assertTrue(
            safe_svg(
                '<svg xmlns="http://www.w3.org/2000/svg">'
                '<rect width="1" height="1"/></svg>'
            ).startswith("<svg")
        )


if __name__ == "__main__":
    unittest.main()
