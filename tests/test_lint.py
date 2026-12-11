"""Tests for file-only skills and the skl-lint checks."""

import json
import tempfile
import unittest
from pathlib import Path

from skl import Completion, Runtime, Skill
from skl.errors import ConfigError
from skl.lint import lint


class DummyProvider:
    model = "dummy"

    def complete(self, *, system, user, model=None, name=None,
                 response_format=None, history=None):
        return Completion(text="{}", model=model or self.model)


def make_skill(root: Path, name: str = "writer") -> Path:
    package = root / "skills" / name
    package.mkdir(parents=True)
    (package / "SKILL.md").write_text("You are a writer.\n", encoding="utf-8")
    (package / "skill.json").write_text(
        json.dumps({
            "apiVersion": "skl/v1",
            "name": name,
            "version": "1.0.0",
            "description": "Writes short pieces.",
        }),
        encoding="utf-8",
    )
    return package


class StrictSkillFilesTest(unittest.TestCase):
    def test_register_rejected_once_skills_folder_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "skills").mkdir()
            runtime = Runtime(root, provider=DummyProvider())
            try:
                with self.assertRaises(ConfigError):
                    runtime.register(Skill(name="writer", instructions="W"))
            finally:
                runtime.close()

    def test_register_allowed_without_skills_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = Runtime(Path(tmp), provider=DummyProvider())
            try:
                runtime.register(Skill(name="writer", instructions="W"))
            finally:
                runtime.close()

    def test_explicit_opt_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "skills").mkdir()
            runtime = Runtime(
                root, provider=DummyProvider(), require_skill_files=False
            )
            try:
                runtime.register(Skill(name="writer", instructions="W"))
            finally:
                runtime.close()

    def test_file_skill_loads_in_strict_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_skill(root)
            runtime = Runtime(root, provider=DummyProvider())
            try:
                skill = runtime.load_skill("writer")
                self.assertEqual(
                    skill.path.resolve(),
                    (root / "skills" / "writer" / "SKILL.md").resolve(),
                )
            finally:
                runtime.close()


class LintTest(unittest.TestCase):
    def test_clean_project_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_skill(root)
            (root / "app.py").write_text(
                "runtime.ask('writer', 'hello')\n", encoding="utf-8"
            )
            self.assertEqual(lint(root), [])

    def test_register_call_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_skill(root)
            (root / "app.py").write_text(
                "runtime.register(Skill(name='writer', instructions='W'))\n",
                encoding="utf-8",
            )
            messages = [problem.message for problem in lint(root)]
            self.assertTrue(any("register" in message for message in messages))

    def test_missing_skill_for_ask_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_skill(root)
            (root / "app.py").write_text(
                "runtime.ask('ghost', 'hello')\n", encoding="utf-8"
            )
            messages = [problem.message for problem in lint(root)]
            self.assertTrue(any("ghost" in message for message in messages))

    def test_flat_skill_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "skills").mkdir()
            (root / "skills" / "writer.md").write_text("Write.\n", encoding="utf-8")
            messages = [problem.message for problem in lint(root)]
            self.assertTrue(any("flat skill files" in message for message in messages))

    def test_missing_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "skills" / "writer"
            package.mkdir(parents=True)
            (package / "SKILL.md").write_text("Write.\n", encoding="utf-8")
            messages = [problem.message for problem in lint(root)]
            self.assertTrue(any("skill.json" in message for message in messages))

    def test_missing_skills_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertTrue(lint(root))
            self.assertEqual(lint(root, allow_no_skills=True), [])


if __name__ == "__main__":
    unittest.main()
