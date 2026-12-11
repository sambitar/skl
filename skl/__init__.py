"""SKL — Agent as a Library (3aL).

Embed model-backed skills in a Python application:

    from skl import Runtime, DeepSeekProvider

    with Runtime("project", provider=DeepSeekProvider(api_key="...")) as runtime:
        result = runtime.agent("writer").run("Write a title about tea.")
        print(result.text)
"""

from .version import __version__
from .errors import (
    BatchAskError,
    BudgetExceeded,
    ConfigError,
    ContractError,
    ProviderError,
    SklError,
    SkillNotFound,
)
from .provider import (
    DEFAULT_API_URL,
    DEFAULT_MODEL,
    Completion,
    DeepSeekProvider,
    PracticeProvider,
    Provider,
    StreamChunk,
    Usage,
    default_provider,
)
from .session import Session
from .skill import Skill, parse_skill
from .actions import ActionPlan, ProposedAction, Tool
from .runtime import (
    MAX_AGENT_REQUESTS,
    Agent,
    Result,
    RunRecord,
    Runtime,
    SkillHandle,
    StreamEvent,
    run_skill,
)
from .store import MemoryStore, SqliteStore, Store
from .server import ASGIApp, Endpoint, build_openapi, create_app


def __getattr__(name):
    # Kept lazy so ``python -m skl.creator`` does not pre-import the module.
    if name == "SkillSpec":
        from .creator import SkillSpec

        return SkillSpec
    if name == "create_skill":
        from .creator import create_skill

        return create_skill
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "BatchAskError",
    "BudgetExceeded",
    "ConfigError",
    "ContractError",
    "ProviderError",
    "SklError",
    "SkillNotFound",
    "DEFAULT_API_URL",
    "DEFAULT_MODEL",
    "Completion",
    "DeepSeekProvider",
    "PracticeProvider",
    "Provider",
    "StreamChunk",
    "Usage",
    "default_provider",
    "Session",
    "Skill",
    "parse_skill",
    "ActionPlan",
    "ProposedAction",
    "Tool",
    "MAX_AGENT_REQUESTS",
    "Agent",
    "Result",
    "Runtime",
    "SkillHandle",
    "StreamEvent",
    "RunRecord",
    "run_skill",
    "MemoryStore",
    "SqliteStore",
    "Store",
    "ASGIApp",
    "Endpoint",
    "build_openapi",
    "create_app",
    "SkillSpec",
    "create_skill",
]
