"""Reference SKL host: a one-page notes app.

Run from the repository root:

    python3 -m pip install -e '.[demo]'
    python3 -m examples.notes_app.app

The agent proposes an improved note. The app decides what to do with it.
"""

from __future__ import annotations

import atexit
import sys

try:
    from flask import Flask, redirect, render_template_string, request, url_for
except ImportError:  # pragma: no cover - exercised only without Flask
    Flask = None
    redirect = render_template_string = request = url_for = None

from skl import SklError

from .demo import build_runtime, improve_note

PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>SKL notes</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 42rem;
         margin: 3rem auto; padding: 0 1rem; }
  textarea { width: 100%; font: inherit; padding: .5rem;
             box-sizing: border-box; }
  button { font: inherit; padding: .4rem .9rem; margin-top: .5rem; }
  .error { color: #a00; }
  ul { color: #444; }
</style>
<h1>SKL notes</h1>
<p>The agent proposes an improved note. You decide whether to save it.</p>
{% if error %}<p class="error">{{ error }}</p>{% endif %}
<form method="post" action="{{ url_for('improve') }}">
  <textarea name="note" rows="6">{{ note }}</textarea>
  <button>Improve</button>
</form>
{% if result %}
  <h2>Proposed version</h2>
  <form method="post" action="{{ url_for('save') }}">
    <textarea name="text" rows="6">{{ result.text }}</textarea>
    <ul>
      {% for change in result.changes %}<li>{{ change }}</li>{% endfor %}
    </ul>
    <button>Save this version</button>
  </form>
{% endif %}
"""


def create_app(runtime=None):
    """Create the Flask app. Pass a runtime in tests to control the provider."""

    if Flask is None:
        raise RuntimeError(
            "Flask is required for the notes demo: "
            "python3 -m pip install -e '.[demo]'"
        )

    app = Flask(__name__)
    if runtime is None:
        runtime = build_runtime()
        atexit.register(runtime.close)
    app.config["RUNTIME"] = runtime
    app.config["NOTE"] = ""

    @app.get("/")
    def index():
        return render_template_string(
            PAGE, note=app.config["NOTE"], result=None, error=None
        )

    @app.post("/improve")
    def improve():
        note = request.form.get("note", "")
        app.config["NOTE"] = note
        try:
            result = improve_note(app.config["RUNTIME"], note)
        except SklError as error:
            return (
                render_template_string(
                    PAGE, note=note, result=None, error=str(error)
                ),
                400,
            )
        return render_template_string(
            PAGE, note=note, result=result, error=None
        )

    @app.post("/save")
    def save():
        app.config["NOTE"] = request.form.get("text", "")
        return redirect(url_for("index"))

    return app


def main() -> int:
    try:
        app = create_app()
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1
    app.run(host="127.0.0.1", port=5000, debug=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
