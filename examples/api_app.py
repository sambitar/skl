"""Serve the notes editor as a typed JSON API.

Install an ASGI server and run from the repository root:

    python3 -m pip install -e '.[server]'
    uvicorn examples.api_app:app --reload

OpenAPI is at http://127.0.0.1:8000/openapi.json.
"""

import atexit
from dataclasses import dataclass

from skl import Endpoint, create_app

from examples.notes_app.demo import ImprovedNote, build_runtime


@dataclass
class EditRequest:
    note: str


runtime = build_runtime()
atexit.register(runtime.close)

app = create_app(
    runtime,
    [
        Endpoint(
            name="edit",
            agent="editor",
            input=EditRequest,
            output=ImprovedNote,
            description="Improve a note and return the changes.",
        )
    ],
    title="Notes API",
    cors_origin="*",
)
