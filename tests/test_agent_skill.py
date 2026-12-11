"""Tests for the packaged agent skill and its installer."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from skl.agent_skill import (
    install,
    main,
    skill_path,
    skill_text,
    strip_frontmatter,
)
from skl.errors import ConfigError


class AgentSkillTests(unittest.TestCase):
    def test_packaged_skill_has_frontmatter_and_guidance(self):
        text = skill_text()
        self.assertTrue(text.startswith("---"))
        self.assertIn("name: skl", text)
        self.assertIn("Runtime", text)
        self.assertIn("create_skill", text)
        self.assertIn("ask_many", text)
        self.assertTrue(skill_path().is_file())

    def test_frontmatter_is_stripped_for_agents_md(self):
        body = strip_frontmatter(skill_text())
        self.assertTrue(body.startswith("# SKL"))
        self.assertNotIn("name: skl", body)

    def test_install_claude_skill(self):
        with tempfile.TemporaryDirectory() as root:
            written = install(root, target="claude")
            path = Path(root) / ".claude" / "skills" / "skl" / "SKILL.md"
            self.assertEqual(written, [path])
            self.assertTrue(path.is_file())
            self.assertIn("name: skl", path.read_text(encoding="utf-8"))

    def test_install_agents_md(self):
        with tempfile.TemporaryDirectory() as root:
            written = install(root, target="agents")
            path = Path(root) / "AGENTS.md"
            self.assertEqual(written, [path])
            text = path.read_text(encoding="utf-8")
            self.assertTrue(text.startswith("# SKL"))
            self.assertNotIn("name: skl", text)

    def test_install_all_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as root:
            written = install(root, target="all")
            self.assertEqual(len(written), 2)
            with self.assertRaises(ConfigError):
                install(root, target="all")
            install(root, target="all", force=True)

    def test_print_and_path_actions(self):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["print"]), 0)
        self.assertIn("Agent as a Library", output.getvalue())

        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["path"]), 0)
        self.assertTrue(Path(output.getvalue().strip()).is_file())

    def test_install_action_reports_errors(self):
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "AGENTS.md").write_text("mine", encoding="utf-8")
            errors = io.StringIO()
            with redirect_stderr(errors):
                code = main(
                    ["install", "--root", root, "--target", "agents"]
                )
            self.assertEqual(code, 1)
            self.assertIn("already exists", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
