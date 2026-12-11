---
status: superseded by ADR-0004
---

# SDK first; the .skl language is a client

SKL is positioned as "Agent as a Library", so the Python SDK is the product and `.skl` is a supported orchestration client. An existing application cannot import a language; making the SDK primary lets hosts embed agents as dependencies, while the language remains useful for demos and ops. The alternative — language-first — would force application developers through a subprocess boundary and split the roadmap.
