#!/usr/bin/env python3
"""Generate an HTML article with SVG, Arabic translation, and quiz.

Run from the repository root:

    python3 article_app.py "the history of tea" --demo
    python3 article_app.py "the history of tea" --out article.html

The implementation is in examples/article_pipeline/build.py.
"""

from examples.article_pipeline.build import main

if __name__ == "__main__":
    raise SystemExit(main())
