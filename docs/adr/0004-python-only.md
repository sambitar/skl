---
status: accepted
---

# Python-only: remove the .skl interpreter

SKL's users write Python applications, and each project has its own personal
skills. The `.skl` language, its CLI, save policy, and tests added a second
syntax, error surface, and maintenance path without serving that host model.
The runtime, skill packages, server, sessions, jobs, traces, and creator remain.
`.skl` files and the pre-refactor monolith are preserved only in the workspace
backup, not in the repository.
