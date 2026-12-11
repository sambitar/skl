"""Demo pieces that do not depend on Flask.

The notes app uses these directly; tests import them without installing Flask.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

from skl import Completion, PracticeProvider, Runtime, default_provider

FOLDER = Path(__file__).resolve().parent


@dataclass
class ImprovedNote:
    """The contract the editor agent must satisfy."""

    text: str
    changes: List[str]


class DemoProvider:
    """Deterministic provider so the demo runs without an API key."""

    model = "demo"

    def complete(
        self,
        *,
        system: str,
        user: str,
        model=None,
        name=None,
        response_format=None,
        history=None,
    ) -> Completion:
        chosen = model or self.model
        if response_format is not None:
            note = _note_text(user)
            payload = {
                "text": f"{note}\n\n(Demo mode: no model was called.)",
                "changes": ["Demo mode: the note was wrapped, not rewritten."],
            }
            return Completion(text=json.dumps(payload), model=chosen)
        return Completion(text=f"[demo] {user}", model=chosen)


def _note_text(user: str) -> str:
    """Accept either plain text or the JSON produced from a dataclass input."""

    text = user.strip() or "An empty note."
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return text
    if isinstance(value, dict) and isinstance(value.get("note"), str):
        return value["note"]
    return text


def build_runtime(provider=None, folder=None) -> Runtime:
    """Build the demo runtime, substituting the demo provider when offline."""

    chosen = provider or default_provider()
    if isinstance(chosen, PracticeProvider):
        chosen = DemoProvider()
    return Runtime(folder or FOLDER, provider=chosen)


def improve_note(runtime: Runtime, text: str) -> ImprovedNote:
    """Ask the editor agent for a structured improvement of ``text``."""

    result = runtime.agent("editor").run(text, output=ImprovedNote)
    if result.data is None:
        raise RuntimeError("editor returned no structured data")
    return result.data
