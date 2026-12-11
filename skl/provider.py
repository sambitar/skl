"""Model providers.

A host application injects a provider into :class:`skl.Runtime`;
:func:`default_provider` builds one from the environment. Providers only do one
thing: turn a system prompt and a user message into text plus usage data.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol, Sequence

from .errors import ProviderError

DEFAULT_MODEL = "deepseek-flash"
DEFAULT_API_URL = "https://api.deepseek.com/chat/completions"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


@dataclass(frozen=True)
class Usage:
    """Token accounting returned by the provider, when available."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class Completion:
    """One model completion. ``model`` is the model that actually answered."""

    text: str
    model: str | None = None
    usage: Usage | None = None


@dataclass(frozen=True)
class StreamChunk:
    """One piece of a streamed completion. The iterator ending is the only done signal."""

    text: str = ""
    model: str | None = None
    usage: Usage | None = None


class Provider(Protocol):
    """The seam a host implements to bring its own model.

    ``stream`` is optional. If a provider implements it, the runtime uses it for
    streaming calls; otherwise it falls back to ``complete`` and emits one chunk.
    """

    model: str | None

    def complete(
        self,
        *,
        system: str,
        user: str,
        model: str | None = None,
        name: str | None = None,
        response_format: dict | None = None,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> Completion:
        ...


class PracticeProvider:
    """Offline provider that echoes the request.

    Useful for tests, demos, and trying a script without an API key.
    """

    def __init__(self, model: str | None = DEFAULT_MODEL):
        self.model = model

    def complete(
        self,
        *,
        system: str,
        user: str,
        model: str | None = None,
        name: str | None = None,
        response_format: dict | None = None,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> Completion:
        label = name or "agent"
        return Completion(
            text=f"[practice mode: {label} received] {user}",
            model=model or self.model,
        )


class DeepSeekProvider:
    """OpenAI-compatible chat-completions provider (DeepSeek by default)."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str | None = None,
        api_url: str = DEFAULT_API_URL,
        timeout: float = 120.0,
        max_tokens: int = 4000,
        retries: int = 0,
        thinking: str | None = "disabled",
    ):
        if not api_key:
            raise ProviderError("DEEPSEEK_API_KEY is not set")
        self.api_key = api_key
        self.model = model or DEFAULT_MODEL
        self.api_url = api_url
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.retries = max(0, retries)
        self.thinking = thinking

    def complete(
        self,
        *,
        system: str,
        user: str,
        model: str | None = None,
        name: str | None = None,
        response_format: dict | None = None,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> Completion:
        chosen_model = model or self.model
        request = self._request(
            system,
            user,
            chosen_model,
            response_format,
            history,
            stream=False,
        )
        reply = self._send(request)
        try:
            content = reply["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise ProviderError(f"malformed response: {reply!r}") from error
        if not isinstance(content, str):
            raise ProviderError("malformed response: content is not text")
        return Completion(
            text=content,
            model=reply.get("model") or chosen_model,
            usage=_usage(reply.get("usage")),
        )

    def stream(
        self,
        *,
        system: str,
        user: str,
        model: str | None = None,
        name: str | None = None,
        response_format: dict | None = None,
        history: Sequence[tuple[str, str]] | None = None,
    ):
        """Yield :class:`StreamChunk` objects from an SSE response."""

        chosen_model = model or self.model
        request = self._request(
            system,
            user,
            chosen_model,
            response_format,
            history,
            stream=True,
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                for raw in response:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    if not data:
                        continue
                    try:
                        payload = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(payload.get("error"), dict):
                        raise ProviderError(
                            payload["error"].get("message", "stream error")
                        )
                    choices = payload.get("choices") or []
                    delta = ""
                    if choices:
                        delta = (
                            (choices[0].get("delta") or {}).get("content") or ""
                        )
                    usage = _usage(payload.get("usage"))
                    if delta or usage:
                        yield StreamChunk(
                            text=delta,
                            model=payload.get("model"),
                            usage=usage,
                        )
        except urllib.error.HTTPError as error:
            raise ProviderError(
                f"HTTP {error.code}: {_http_detail(error)}"
            ) from error
        except ProviderError:
            raise
        except (OSError, ValueError) as error:
            raise ProviderError(str(error)) from error

    def _request(
        self,
        system: str,
        user: str,
        model: str,
        response_format: dict | None,
        history: Sequence[tuple[str, str]] | None,
        *,
        stream: bool,
    ) -> urllib.request.Request:
        body: dict = {
            "model": model,
            "max_tokens": self.max_tokens,
            "messages": _messages(system, user, history),
        }
        if self.thinking:
            body["thinking"] = {"type": self.thinking}
        if response_format is not None:
            body["response_format"] = response_format
        if stream:
            body["stream"] = True
        return urllib.request.Request(
            self.api_url,
            data=json.dumps(body).encode(),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )

    def _send(self, request: urllib.request.Request) -> dict:
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.load(response)
            except urllib.error.HTTPError as error:
                if attempt >= self.retries or error.code not in RETRYABLE_STATUS:
                    detail = _http_detail(error)
                    raise ProviderError(f"HTTP {error.code}: {detail}") from error
            except (OSError, ValueError) as error:
                # URLError is an OSError; ValueError covers JSON decoding.
                if attempt >= self.retries:
                    raise ProviderError(str(error)) from error
            time.sleep(0.5 * (2**attempt))
        raise ProviderError("request failed")  # pragma: no cover


def _messages(
    system: str,
    user: str,
    history: Sequence[tuple[str, str]] | None,
) -> list[dict]:
    messages = [{"role": "system", "content": system}]
    turns = list(history or ())
    # A trimmed session may start with an assistant turn; providers expect the
    # first conversational turn to be the user's.
    while turns and turns[0][0] != "user":
        turns.pop(0)
    for role, content in turns:
        if role not in ("user", "assistant"):
            raise ProviderError(f"bad history role: {role!r}")
        messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user})
    return messages


def _http_detail(error: urllib.error.HTTPError) -> str:
    try:
        body = error.read().decode("utf-8", "replace").strip()
    except Exception:
        body = ""
    return (body or str(error.reason))[:500]


def _usage(raw: object) -> Usage | None:
    if not isinstance(raw, dict):
        return None
    return Usage(
        prompt_tokens=raw.get("prompt_tokens"),
        completion_tokens=raw.get("completion_tokens"),
        total_tokens=raw.get("total_tokens"),
    )


def default_provider(model: str | None = None) -> Provider:
    """Build a provider from the environment. No network call is made here."""

    chosen = model or os.environ.get("SKL_MODEL") or DEFAULT_MODEL
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        return PracticeProvider(model=chosen)
    try:
        timeout = float(os.environ.get("SKL_TIMEOUT", "120"))
    except ValueError:
        timeout = 120.0
    return DeepSeekProvider(
        key,
        model=chosen,
        api_url=os.environ.get("SKL_API_URL", DEFAULT_API_URL),
        timeout=timeout,
    )
