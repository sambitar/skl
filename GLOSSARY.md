# SKL

SKL ("Agent as a Library", 3aL) is infrastructure for embedding model-backed agents in existing or new applications. This glossary fixes the vocabulary used by the code, docs, and skill packages.

## Language

**3aL (Agent as a Library)**:
The principle that agents are consumed the way libraries are: imported by an application, composed in ordinary code, and versioned as dependencies.
_Avoid_: agent platform, agent framework, agent service

**Agent**:
A runnable unit that a host imports and calls. An agent is defined by a skill and executed by a runtime.
_Avoid_: worker, bot, assistant, model

**Skill**:
The authored package of instructions and optional metadata that defines an agent's behaviour. A skill is loaded; it is not itself called.
_Avoid_: prompt, plugin, tool

**Skill package**:
A directory containing `SKILL.md` and `skill.json`, declaring the skill's input/output contracts, tools, examples, and evals.
_Avoid_: prompt folder, plugin

**Runtime**:
The host-owned object that executes agents and enforces the request budget and write policy.
_Avoid_: engine, server, executor, orchestrator

**Library**:
A distributable collection of agents that a host can depend on as a unit.
_Avoid_: package, registry, SDK

**Host**:
The application that creates a runtime, supplies the model provider, and owns all side effects.
_Avoid_: client, caller, end user

## Contracts and actions

**Contract**:
The declared shape of an agent's input or output, expressed as a dataclass type or a JSON Schema.
_Avoid_: schema (the encoding), model (the provider)

**Tool**:
A capability with a typed argument contract that an agent may propose the host run.
_Avoid_: function, plugin, command

**Action**:
A proposed tool call with arguments and a reason. The host decides whether to apply it.
_Avoid_: command, task

**Action plan**:
An agent's structured reply containing a summary and zero or more proposed actions.
_Avoid_: tool call, tool result

**Endpoint**:
A named HTTP route that runs one agent with a declared input and output contract.
_Avoid_: route, API

## Runtime state

**Session**:
An ordered conversation between a host and one or more agents, identified by a host-chosen id.
_Avoid_: thread, conversation object

**Job**:
A background agent run identified by an id and polled for status.
_Avoid_: task, async run

**Stream event**:
A typed progress message from a streaming run: started, delta, repair, finished, or failed.
_Avoid_: chunk, token event

**Store**:
The persistence seam for sessions, jobs, and run traces. The default is in-memory; a SQLite implementation is provided.
_Avoid_: database, cache

**Run trace**:
A record of one run's agent, status, attempts, tokens, duration, and error.
_Avoid_: log line, span
