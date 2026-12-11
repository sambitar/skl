"""Tests for tools, action proposals, and typed inputs."""

import json
import tempfile
import unittest
from dataclasses import dataclass

from skl import (
    ActionPlan,
    Completion,
    ConfigError,
    ContractError,
    ProposedAction,
    Runtime,
    Skill,
    Tool,
    Usage,
)
from skl.actions import plan_spec


@dataclass
class UpdateArgs:
    note_id: str
    text: str


UPDATE = Tool(
    name="update_note",
    description="Replace the text of a note.",
    input=UpdateArgs,
)


class ScriptedProvider:
    model = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, *, system, user, model=None, name=None, response_format=None):
        self.calls.append(
            {
                "system": system,
                "user": user,
                "model": model,
                "name": name,
                "response_format": response_format,
            }
        )
        if not self.replies:
            raise AssertionError("unexpected provider call")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return Completion(
            text=reply,
            model=model or self.model,
            usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )


def plan(*actions, summary="Done."):
    return json.dumps(
        {
            "summary": summary,
            "actions": [
                {
                    "tool": tool,
                    "arguments": arguments,
                    "reason": "because",
                }
                for tool, arguments in actions
            ],
        }
    )


class ToolTests(unittest.TestCase):
    def test_tool_parses_and_calls_typed_arguments(self):
        seen = []

        def handler(note_id, text):
            seen.append((note_id, text))
            return "applied"

        tool = Tool(
            name="update_note",
            description="Update a note.",
            input=UpdateArgs,
            handler=handler,
        )

        parsed = tool.parse({"note_id": "7", "text": "hello"})
        self.assertEqual(parsed, UpdateArgs(note_id="7", text="hello"))
        self.assertEqual(
            tool.call({"note_id": "7", "text": "hello"}), "applied"
        )
        self.assertEqual(seen, [("7", "hello")])

    def test_tool_rejects_bad_arguments(self):
        with self.assertRaises(ContractError):
            UPDATE.parse({"note_id": 7, "text": "hello"})

    def test_tool_without_handler_cannot_be_applied(self):
        with self.assertRaises(ConfigError):
            UPDATE.call({"note_id": "7", "text": "hello"})


class ActionPlanTests(unittest.TestCase):
    def test_agent_returns_a_validated_action_plan(self):
        provider = ScriptedProvider(
            [plan(("update_note", {"note_id": "7", "text": "hello"}))]
        )
        with tempfile.TemporaryDirectory() as directory:
            with Runtime(directory, provider=provider) as runtime:
                runtime.register(Skill(name="editor", instructions="EDIT"))
                result = runtime.ask("editor", "do it", actions=[UPDATE])

        self.assertIsInstance(result.data, ActionPlan)
        self.assertEqual(result.data.summary, "Done.")
        self.assertEqual(
            result.data.actions,
            [
                ProposedAction(
                    tool="update_note",
                    arguments={"note_id": "7", "text": "hello"},
                    reason="because",
                )
            ],
        )
        call = provider.calls[0]
        self.assertEqual(call["response_format"], {"type": "json_object"})
        self.assertIn("update_note", call["system"])
        self.assertIn("note_id", call["system"])

    def test_unknown_tool_triggers_a_repair(self):
        provider = ScriptedProvider(
            [
                plan(("delete_everything", {})),
                plan(("update_note", {"note_id": "7", "text": "fixed"})),
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            with Runtime(directory, provider=provider) as runtime:
                runtime.register(Skill(name="editor", instructions="EDIT"))
                result = runtime.ask("editor", "do it", actions=[UPDATE])

        self.assertEqual(result.attempts, 2)
        self.assertIn("Validation error", provider.calls[1]["user"])
        self.assertEqual(
            result.data.actions[0].tool, "update_note"
        )

    def test_invalid_tool_arguments_trigger_a_repair(self):
        provider = ScriptedProvider(
            [
                plan(("update_note", {"note_id": 7})),
                plan(("update_note", {"note_id": "7", "text": "fixed"})),
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            with Runtime(directory, provider=provider) as runtime:
                runtime.register(Skill(name="editor", instructions="EDIT"))
                result = runtime.ask("editor", "do it", actions=[UPDATE])

        self.assertEqual(result.attempts, 2)
        self.assertIn("$.actions[0].arguments", provider.calls[1]["user"])

    def test_output_and_actions_are_mutually_exclusive(self):
        provider = ScriptedProvider([])
        with tempfile.TemporaryDirectory() as directory:
            with Runtime(directory, provider=provider) as runtime:
                runtime.register(Skill(name="editor", instructions="EDIT"))
                with self.assertRaises(ConfigError):
                    runtime.ask(
                        "editor",
                        "do it",
                        output={"type": "object"},
                        actions=[UPDATE],
                    )
                self.assertEqual(runtime.requests_used, 0)
        self.assertEqual(provider.calls, [])

    def test_actions_require_at_least_one_tool(self):
        provider = ScriptedProvider([])
        with tempfile.TemporaryDirectory() as directory:
            with Runtime(directory, provider=provider) as runtime:
                runtime.register(Skill(name="editor", instructions="EDIT"))
                with self.assertRaises(ConfigError):
                    runtime.ask("editor", "do it", actions=[])
        self.assertEqual(provider.calls, [])

    def test_duplicate_tool_names_are_rejected(self):
        with self.assertRaises(ConfigError):
            plan_spec([UPDATE, UPDATE])

    def test_dataclass_input_is_serialized_for_the_model(self):
        provider = ScriptedProvider(["ok"])
        with tempfile.TemporaryDirectory() as directory:
            with Runtime(directory, provider=provider) as runtime:
                runtime.register(Skill(name="editor", instructions="EDIT"))
                runtime.ask("editor", UpdateArgs(note_id="7", text="hi"))

        self.assertEqual(
            provider.calls[0]["user"],
            json.dumps({"note_id": "7", "text": "hi"}),
        )


if __name__ == "__main__":
    unittest.main()
