"""Typed exceptions shared by the SKL library."""

from __future__ import annotations


class SklError(Exception):
    """Base error for SKL. ``line`` is available for line-numbered callers."""

    def __init__(self, message: str, line: int | None = None):
        super().__init__(message)
        self.line = line


class ConfigError(SklError):
    """Invalid configuration, skill metadata, or runtime setup."""


class SkillNotFound(SklError):
    """A skill name could not be resolved."""


class ProviderError(SklError):
    """The model provider could not be reached or returned a bad response."""


class BudgetExceeded(SklError):
    """The runtime's agent-call budget was exhausted."""


class ContractError(SklError):
    """Model output did not satisfy the requested output contract."""


class BatchAskError(SklError):
    """One or more calls in :meth:`skl.Runtime.ask_many` failed."""

    def __init__(self, failures: list[tuple[int, Exception]]):
        self.failures = failures
        message = str(failures[0][1]) if failures else "batch failed"
        super().__init__(message)
