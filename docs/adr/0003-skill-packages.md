---
status: accepted
---

# Skill packages use a sidecar JSON manifest and contract-first defaults

A skill package is a directory with `SKILL.md` for instructions and `skill.json` for the manifest: JSON Schemas for input/output, tool declarations, examples, and evals. YAML frontmatter cannot express nested schemas without adding a YAML dependency or a partial parser, while JSON is standard-library, machine-checkable, and feeds OpenAPI. The runtime applies the declared input contract, output contract, or tools by default, so a narrow skill is a typed unit in a pipeline rather than a loose prompt; explicit call arguments still override the defaults.
