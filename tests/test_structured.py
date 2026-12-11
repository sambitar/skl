"""Tests for structured outputs: normalization, validation, repair, budget."""

import io
import json
import tempfile
import unittest
from dataclasses import dataclass
from typing import List, Optional
from unittest.mock import patch

from skl import (
    BudgetExceeded,
    Completion,
    ConfigError,
    ContractError,
    DeepSeekProvider,
    Runtime,
    Skill,
    Usage,
)
from skl.output import coerce_output, parse_json_text, validate_json

TITLE_SCHEMA = {
    "type": "object",
    "properties": {"title": {"type": "string"}},
    "required": ["title"],
    "additionalProperties": False,
}


@dataclass
class Author:
    name: str


@dataclass
class Article:
    title: str
    tags: List[str]
    author: Author
    subtitle: Optional[str] = None


class ScriptedProvider:
    """Returns scripted replies, one per call, and records the requests."""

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
            usage=Usage(prompt_tokens=2, completion_tokens=3, total_tokens=5),
        )


def run_structured(provider, **kwargs):
    with tempfile.TemporaryDirectory() as directory:
        with Runtime(directory, provider=provider) as runtime:
            runtime.register(Skill(name="writer", instructions="WRITE"))
            return runtime.ask("writer", "prompt", **kwargs)


class StructuredOutputTests(unittest.TestCase):
    def test_dict_schema_returns_validated_data(self):
        provider = ScriptedProvider(['{"title": "Tea"}'])
        result = run_structured(provider, output=TITLE_SCHEMA)

        self.assertEqual(result.data, {"title": "Tea"})
        self.assertEqual(result.text, '{"title": "Tea"}')
        self.assertEqual(result.attempts, 1)
        call = provider.calls[0]
        self.assertEqual(call["response_format"], {"type": "json_object"})
        self.assertIn("JSON Schema", call["system"])
        self.assertIn('"title"', call["system"])
        self.assertEqual(call["user"], "prompt")

    def test_dataclass_output_is_constructed(self):
        provider = ScriptedProvider(
            [
                json.dumps(
                    {
                        "title": "Tea",
                        "tags": ["drink", "hot"],
                        "author": {"name": "Sam"},
                    }
                )
            ]
        )
        result = run_structured(provider, output=Article)

        self.assertIsInstance(result.data, Article)
        self.assertEqual(result.data.title, "Tea")
        self.assertEqual(result.data.tags, ["drink", "hot"])
        self.assertIsInstance(result.data.author, Author)
        self.assertEqual(result.data.author.name, "Sam")
        self.assertIsNone(result.data.subtitle)

        spec = coerce_output(Article)
        self.assertEqual(
            spec.schema["required"], ["title", "tags", "author"]
        )
        self.assertEqual(
            spec.schema["properties"]["subtitle"],
            {"anyOf": [{"type": "string"}, {"type": "null"}]},
        )

    def test_repair_retry_sends_validation_error_and_counts_usage(self):
        provider = ScriptedProvider(
            ['{"title": 5}', '{"title": "fixed"}']
        )
        result = run_structured(provider, output=TITLE_SCHEMA)

        self.assertEqual(result.data, {"title": "fixed"})
        self.assertEqual(result.attempts, 2)
        self.assertEqual(result.usage.total_tokens, 10)
        repair_call = provider.calls[1]
        self.assertIn("Validation error", repair_call["user"])
        self.assertIn('{"title": 5}', repair_call["user"])
        self.assertIn("corrected JSON", repair_call["user"])

    def test_repair_exhaustion_raises_contract_error(self):
        provider = ScriptedProvider(['{"title": 5}', '{"title": 6}'])
        with self.assertRaises(ContractError) as error:
            run_structured(provider, output=TITLE_SCHEMA)

        self.assertEqual(len(provider.calls), 2)
        self.assertIn("$.title", str(error.exception))

    def test_zero_repair_attempts_does_not_retry(self):
        provider = ScriptedProvider(['{"title": 5}'])
        with self.assertRaises(ContractError):
            run_structured(
                provider, output=TITLE_SCHEMA, repair_attempts=0
            )
        self.assertEqual(len(provider.calls), 1)

    def test_repairs_are_counted_against_the_budget(self):
        provider = ScriptedProvider(['{"title": 5}', '{"title": "fixed"}'])
        with tempfile.TemporaryDirectory() as directory:
            with Runtime(directory, provider=provider, max_requests=1) as runtime:
                runtime.register(Skill(name="writer", instructions="W"))
                with self.assertRaises(BudgetExceeded):
                    runtime.ask("writer", "p", output=TITLE_SCHEMA)
                self.assertEqual(len(provider.calls), 1)
                self.assertEqual(runtime.requests_used, 1)

    def test_fenced_json_is_accepted(self):
        provider = ScriptedProvider(
            ['Here you go:\n```json\n{"title": "Tea"}\n```\nThanks.']
        )
        result = run_structured(provider, output=TITLE_SCHEMA)
        self.assertEqual(result.data, {"title": "Tea"})

    def test_ask_many_accepts_per_call_output(self):
        class RoutedProvider:
            model = "fake"

            def __init__(self):
                self.calls = []

            def complete(
                self, *, system, user, model=None, name=None, response_format=None
            ):
                self.calls.append(
                    {"user": user, "response_format": response_format}
                )
                text = (
                    '{"title": "Tea"}' if user == "one" else "plain text"
                )
                return Completion(
                    text=text, model="fake", usage=Usage(1, 2, 3)
                )

        provider = RoutedProvider()
        with tempfile.TemporaryDirectory() as directory:
            with Runtime(directory, provider=provider) as runtime:
                runtime.register(Skill(name="a", instructions="A"))
                runtime.register(Skill(name="b", instructions="B"))
                results = runtime.ask_many(
                    [("a", "one", TITLE_SCHEMA), ("b", "two")]
                )

        self.assertEqual(results[0].data, {"title": "Tea"})
        self.assertIsNone(results[1].data)
        self.assertEqual(results[1].text, "plain text")
        by_user = {call["user"]: call for call in provider.calls}
        self.assertEqual(
            by_user["one"]["response_format"], {"type": "json_object"}
        )
        self.assertIsNone(by_user["two"]["response_format"])

    def test_unsupported_output_is_rejected_before_spending_a_request(self):
        provider = ScriptedProvider([])
        with tempfile.TemporaryDirectory() as directory:
            with Runtime(directory, provider=provider) as runtime:
                runtime.register(Skill(name="writer", instructions="W"))
                with self.assertRaises(ConfigError):
                    runtime.ask("writer", "p", output=int)
                self.assertEqual(runtime.requests_used, 0)


class ValidationTests(unittest.TestCase):
    def test_missing_required_property_is_reported(self):
        with self.assertRaises(ContractError) as error:
            validate_json({}, TITLE_SCHEMA)
        self.assertIn("missing required property 'title'", str(error.exception))

    def test_wrong_type_is_reported_with_path(self):
        with self.assertRaises(ContractError) as error:
            validate_json({"title": 3}, TITLE_SCHEMA)
        self.assertIn("$.title", str(error.exception))

    def test_additional_properties_can_be_forbidden(self):
        with self.assertRaises(ContractError):
            validate_json({"title": "ok", "extra": 1}, TITLE_SCHEMA)

    def test_enum_and_nested_items_are_validated(self):
        schema = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"kind": {"enum": ["a", "b"]}},
                "required": ["kind"],
            },
        }
        validate_json([{"kind": "a"}], schema)
        with self.assertRaises(ContractError) as error:
            validate_json([{"kind": "c"}], schema)
        self.assertIn("$[0].kind", str(error.exception))

    def test_unsupported_schema_type_fails_early(self):
        with self.assertRaises(ConfigError):
            coerce_output({"type": "object", "$ref": "#/definitions/x"})


class ParseTests(unittest.TestCase):
    def test_json_can_be_extracted_from_prose(self):
        self.assertEqual(parse_json_text('prefix {"a": 1} suffix'), {"a": 1})

    def test_non_json_is_an_error(self):
        with self.assertRaises(ContractError):
            parse_json_text("no json here")


class ProviderWireTests(unittest.TestCase):
    def test_deepseek_provider_forwards_json_mode(self):
        captured = {}

        def fake_urlopen(request, timeout):
            captured.update(json.loads(request.data.decode("utf-8")))
            reply = {"choices": [{"message": {"content": "{}"}}]}
            return io.BytesIO(json.dumps(reply).encode("utf-8"))

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            DeepSeekProvider("key").complete(
                system="S", user="U", response_format={"type": "json_object"}
            )

        self.assertEqual(captured["response_format"], {"type": "json_object"})


if __name__ == "__main__":
    unittest.main()
