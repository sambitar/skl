"""Tests for the skill creator, packages, and runtime defaults."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path

from skl import (
    ActionPlan,
    Completion,
    ConfigError,
    ContractError,
    Endpoint,
    Runtime,
    SkillSpec,
    StreamChunk,
    Tool,
    Usage,
    create_app,
    create_skill,
)
from skl.creator import main as creator_main


@dataclass
class InvoiceText:
    text: str


@dataclass
class InvoiceFields:
    number: str
    total: float


@dataclass
class UpdateArgs:
    note_id: str
    text: str


class ScriptedProvider:
    model = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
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
        self.calls.append(
            {
                "system": system,
                "user": user,
                "response_format": response_format,
            }
        )
        reply = self.replies.pop(0)
        return Completion(
            text=reply,
            model="fake",
            usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )


class StreamProvider(ScriptedProvider):
    def stream(self, **kwargs):
        self.calls.append(
            {
                "system": kwargs.get("system"),
                "user": kwargs.get("user"),
                "response_format": kwargs.get("response_format"),
            }
        )
        for text in self.replies:
            yield StreamChunk(text=text, model="fake")


def invoice_spec():
    return SkillSpec(
        name="invoice_fields",
        description="Extract structured fields from an invoice.",
        task="Read the invoice text and return its number and total.",
        input=InvoiceText,
        output=InvoiceFields,
    )


class CreatorTests(unittest.TestCase):
    def test_package_is_written_and_loaded_with_defaults(self):
        with tempfile.TemporaryDirectory() as root:
            directory = create_skill(invoice_spec(), root)
            manifest = json.loads(
                (directory / "skill.json").read_text(encoding="utf-8")
            )
            instructions = (directory / "SKILL.md").read_text(
                encoding="utf-8"
            )

            self.assertEqual(manifest["apiVersion"], "skl/v1")
            self.assertEqual(manifest["mode"], "json")
            self.assertEqual(manifest["input"]["required"], ["text"])
            self.assertIn("Task:", instructions)

            provider = ScriptedProvider(
                [json.dumps({"number": "INV-1", "total": 9.5})]
            )
            runtime = Runtime(root, provider=provider)
            try:
                agent = runtime.agent("invoice_fields")
                self.assertEqual(agent.skill.mode, "json")
                result = agent.run(InvoiceText(text="Invoice INV-1: 9.50"))
            finally:
                runtime.close()

            self.assertEqual(
                result.data, {"number": "INV-1", "total": 9.5}
            )
            self.assertEqual(
                provider.calls[0]["response_format"],
                {"type": "json_object"},
            )
            self.assertIn("Read the invoice text", provider.calls[0]["system"])

    def test_input_contract_is_checked_before_a_model_call(self):
        with tempfile.TemporaryDirectory() as root:
            create_skill(invoice_spec(), root)
            provider = ScriptedProvider([])
            runtime = Runtime(root, provider=provider)
            try:
                with self.assertRaises(ContractError):
                    runtime.agent("invoice_fields").run({"text": 5})
            finally:
                runtime.close()
            self.assertEqual(provider.calls, [])

    def test_explicit_output_overrides_the_skill_default(self):
        with tempfile.TemporaryDirectory() as root:
            create_skill(invoice_spec(), root)
            provider = ScriptedProvider(['{"x": "y"}'])
            runtime = Runtime(root, provider=provider)
            try:
                result = runtime.agent("invoice_fields").run(
                    InvoiceText(text="x"),
                    output={
                        "type": "object",
                        "properties": {"x": {"type": "string"}},
                        "required": ["x"],
                    },
                )
            finally:
                runtime.close()
            self.assertEqual(result.data, {"x": "y"})

    def test_actions_mode_uses_tools_by_default(self):
        with tempfile.TemporaryDirectory() as root:
            tool = Tool(
                name="update_note",
                description="Update a note.",
                input=UpdateArgs,
            )
            create_skill(
                SkillSpec(
                    name="note_actions",
                    description="Propose note updates.",
                    task="Decide which note action to propose.",
                    tools=(tool,),
                ),
                root,
            )
            provider = ScriptedProvider(
                [
                    json.dumps(
                        {
                            "summary": "Update it.",
                            "actions": [
                                {
                                    "tool": "update_note",
                                    "arguments": {
                                        "note_id": "7",
                                        "text": "hi",
                                    },
                                    "reason": "requested",
                                }
                            ],
                        }
                    )
                ]
            )
            runtime = Runtime(root, provider=provider)
            try:
                result = runtime.agent("note_actions").run(
                    "Update note 7."
                )
            finally:
                runtime.close()

            self.assertIsInstance(result.data, ActionPlan)
            self.assertEqual(result.data.actions[0].tool, "update_note")
            self.assertIn("update_note", provider.calls[0]["system"])

    def test_streaming_uses_the_skill_output_contract(self):
        with tempfile.TemporaryDirectory() as root:
            create_skill(invoice_spec(), root)
            provider = StreamProvider(
                [json.dumps({"number": "INV-1", "total": 9.5})]
            )
            runtime = Runtime(root, provider=provider)
            try:
                events = list(
                    runtime.agent("invoice_fields").stream(
                        InvoiceText(text="invoice text")
                    )
                )
            finally:
                runtime.close()

            self.assertEqual(events[-1].type, "finished")
            self.assertEqual(
                events[-1].result.data,
                {"number": "INV-1", "total": 9.5},
            )

    def test_examples_and_evals_are_stored_and_loaded(self):
        with tempfile.TemporaryDirectory() as root:
            example = {"input": {"text": "x"}, "output": {"number": "1"}}
            case = {"name": "case", "input": {"text": "y"}}
            create_skill(
                SkillSpec(
                    name="with_cases",
                    description="Extract.",
                    task="Extract.",
                    input=InvoiceText,
                    output=InvoiceFields,
                    examples=(example,),
                    evals=(case,),
                ),
                root,
            )
            runtime = Runtime(root, provider=ScriptedProvider([]))
            try:
                skill = runtime.load_skill("with_cases")
            finally:
                runtime.close()

            self.assertEqual(skill.examples, (example,))
            self.assertEqual(skill.evals, (case,))

    def test_existing_package_requires_force(self):
        with tempfile.TemporaryDirectory() as root:
            create_skill(invoice_spec(), root)
            with self.assertRaises(ConfigError):
                create_skill(invoice_spec(), root)
            create_skill(invoice_spec(), root, force=True)

    def test_invalid_specs_are_rejected(self):
        cases = [
            SkillSpec(name="bad-name", description="x"),
            SkillSpec(name="x", description=""),
            SkillSpec(
                name="x",
                description="x",
                output=InvoiceFields,
                mode="text",
            ),
            SkillSpec(
                name="x",
                description="x",
                tools=(Tool(name="t", description="t"),),
                output=InvoiceFields,
            ),
            SkillSpec(name="x", description="x", mode="json"),
            SkillSpec(name="x", description="x", mode="actions"),
            SkillSpec(
                name="x",
                description="x",
                output={"type": "not-a-type"},
            ),
        ]
        with tempfile.TemporaryDirectory() as root:
            for spec in cases:
                with self.subTest(spec=spec):
                    with self.assertRaises(ConfigError):
                        create_skill(spec, root)

    def test_flat_skill_files_still_load(self):
        with tempfile.TemporaryDirectory() as root:
            skills = Path(root) / "skills"
            skills.mkdir()
            (skills / "legacy.md").write_text(
                "Legacy instructions.", encoding="utf-8"
            )
            runtime = Runtime(root, provider=ScriptedProvider(["ok"]))
            try:
                agent = runtime.agent("legacy")
                self.assertEqual(agent.skill.mode, "text")
                self.assertIsNone(agent.skill.input)
                self.assertEqual(agent.run("hi").text, "ok")
            finally:
                runtime.close()

    def test_bad_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            package = Path(root) / "skills" / "broken"
            package.mkdir(parents=True)
            (package / "SKILL.md").write_text("X", encoding="utf-8")
            (package / "skill.json").write_text(
                json.dumps({"apiVersion": "skl/v2", "name": "broken"}),
                encoding="utf-8",
            )
            runtime = Runtime(root, provider=ScriptedProvider([]))
            try:
                with self.assertRaises(ConfigError):
                    runtime.agent("broken")
            finally:
                runtime.close()


class CreatorCliTests(unittest.TestCase):
    def test_cli_creates_a_package_non_interactively(self):
        with tempfile.TemporaryDirectory() as root:
            schema_path = Path(root) / "out.json"
            schema_path.write_text(
                json.dumps(
                    {
                        "type": "object",
                        "properties": {"title": {"type": "string"}},
                        "required": ["title"],
                    }
                ),
                encoding="utf-8",
            )
            output = io.StringIO()
            with redirect_stdout(output):
                code = creator_main(
                    [
                        "--root",
                        root,
                        "--description",
                        "Write a title.",
                        "--task",
                        "Return one title.",
                        "--output-schema",
                        str(schema_path),
                        "--no-input",
                        "title_skill",
                    ]
                )
            self.assertEqual(code, 0)
            manifest = json.loads(
                (
                    Path(root) / "skills" / "title_skill" / "skill.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["mode"], "json")
            self.assertIn("title_skill", output.getvalue())

    def test_cli_reports_invalid_input(self):
        with tempfile.TemporaryDirectory() as root:
            bad = Path(root) / "bad.json"
            bad.write_text('{"type": "not-a-type"}', encoding="utf-8")
            output = io.StringIO()
            errors = io.StringIO()
            with redirect_stdout(output), redirect_stderr(errors):
                code = creator_main(
                    [
                        "--root",
                        root,
                        "--description",
                        "x",
                        "--task",
                        "y",
                        "--output-schema",
                        str(bad),
                        "--no-input",
                        "bad",
                    ]
                )
            self.assertEqual(code, 1)
            self.assertIn("error:", errors.getvalue())


class ServerInheritanceTests(unittest.TestCase):
    def test_endpoint_inherits_package_contracts(self):
        with tempfile.TemporaryDirectory() as root:
            create_skill(invoice_spec(), root)
            runtime = Runtime(root, provider=ScriptedProvider([]))
            try:
                app = create_app(
                    runtime,
                    [Endpoint(name="invoice", agent="invoice_fields")],
                )
                path = app.openapi["paths"][
                    "/agents/invoice/runs"
                ]["post"]
                request = path["requestBody"]["content"][
                    "application/json"
                ]["schema"]
                response = path["responses"]["200"]["content"][
                    "application/json"
                ]["schema"]
            finally:
                runtime.close()

            self.assertIn(
                "text", request["properties"]["input"]["properties"]
            )
            self.assertIn("number", response["properties"]["data"]["properties"])


if __name__ == "__main__":
    unittest.main()
