"""Model backends for the DiVE + BaseRSI try-out repo.

One interface, every backend behind it:

    generate(prompt) -> str

plus one optional call used ONLY by BaseRSI's inner loop:

    activation_gap(prompt_with_entry, prompt_without_entry) -> float

Stdlib only (urllib for HTTP). No torch, no extra installs.

What is real and what is not — read this before trusting a run:
- FakeBackend: fully implemented and unit-tested. Scripted answers,
  deterministic, for offline tests and demos. Its results are a
  SIMULATION, never a measurement on a real model.
- OllamaBackend / VLLMBackend / TinkerBackend: real HTTP code, but
  UNVERIFIED against live servers. No GPU or model server was available
  in this environment, so no live call has ever succeeded through them.
- activation_gap: NO backend here implements it. Every backend raises
  NotImplementedError, because chat/generation APIs do not expose
  per-block hidden states. A real implementation would need a model
  server that captures hidden states (for example a custom vLLM/SGLang
  endpoint) — see basesi.py for the note.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


class BackendError(Exception):
    """A model call failed (network, server error, bad response)."""


class ModelBackend:
    """Text-in, text-out model backend.

    Subclasses implement generate(). The default activation_gap() refuses:
    returning a made-up number would be worse than refusing.
    """

    name = "base"
    deterministic = False

    def generate(self, prompt: str, timeout_s: int = 30) -> str:
        raise NotImplementedError

    def activation_gap(
        self, prompt_with_entry: str, prompt_without_entry: str
    ) -> float:
        """Per-block activation gap between two prompts (BaseRSI ReGap).

        Returns a single number summarising how far apart the two prompts'
        hidden states are. Only a backend that can read per-block hidden
        states may implement this. Chat/generation APIs cannot, so the
        default is a refusal, not a guess.
        """
        raise NotImplementedError(
            f"{self.name}: activation_gap is not available. ReGap needs "
            "per-block hidden states from the model, which chat/generation "
            "APIs do not expose. A real implementation needs a model server "
            "that captures hidden states (for example a custom vLLM/SGLang "
            "endpoint). See basesi.py."
        )


class FakeBackend(ModelBackend):
    """Scripted backend for offline tests and demos. Deterministic.

    rules: ordered list of (substring, response). The first rule whose
    substring appears in the prompt wins. If no rule matches, the
    default_response is returned. Every call is recorded in `calls`
    so tests can assert on what the loop asked.
    """

    name = "fake"
    deterministic = True

    def __init__(
        self,
        rules: list[tuple[str, str]] | None = None,
        default_response: str = "I don't know.",
    ) -> None:
        self.rules = list(rules or [])
        self.default_response = default_response
        self.calls: list[str] = []

    def generate(self, prompt: str, timeout_s: int = 30) -> str:
        self.calls.append(prompt)
        for substring, response in self.rules:
            if substring in prompt:
                return response
        return self.default_response


def _post_json(url: str, payload: dict, timeout_s: int,
               headers: dict | None = None) -> dict:
    """POST a JSON body with stdlib urllib and return the parsed JSON."""
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as reply:
            return json.loads(reply.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise BackendError(
            f"HTTP {exc.code} from {url}: {exc.read().decode('utf-8', 'replace')[:200]}"
        ) from exc
    except urllib.error.URLError as exc:
        raise BackendError(f"cannot reach {url}: {exc.reason}") from exc


class OllamaBackend(ModelBackend):
    """Local Ollama server (default http://localhost:11434).

    UNVERIFIED: no live Ollama server was available here, so no call
    through this backend has ever succeeded. Model tags carry the
    quantization, for example "qwen3:8b" or "qwen3:8b-instruct-q4_K_M".
    """

    name = "ollama"

    def __init__(self, model: str, base_url: str = "http://localhost:11434") -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")

    def generate(self, prompt: str, timeout_s: int = 30) -> str:
        data = _post_json(
            f"{self.base_url}/api/generate",
            {"model": self.model, "prompt": prompt, "stream": False},
            timeout_s,
        )
        try:
            return str(data["response"])
        except KeyError as exc:
            raise BackendError(f"unexpected Ollama reply: {data!r}") from exc


class OpenAICompatibleBackend(ModelBackend):
    """Any OpenAI-compatible /v1/completions endpoint (vLLM, Tinker, ...).

    UNVERIFIED: no live server was available here, so no call through
    this backend has ever succeeded.
    """

    name = "openai-compatible"

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def generate(self, prompt: str, timeout_s: int = 30) -> str:
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = _post_json(
            f"{self.base_url}/v1/completions",
            {"model": self.model, "prompt": prompt, "max_tokens": 1024},
            timeout_s,
            headers=headers,
        )
        try:
            return str(data["choices"][0]["text"])
        except (KeyError, IndexError, TypeError) as exc:
            raise BackendError(f"unexpected completion reply: {data!r}") from exc


class VLLMBackend(OpenAICompatibleBackend):
    """vLLM server with an OpenAI-compatible endpoint.

    UNVERIFIED: no live vLLM server was available here.
    """

    name = "vllm"

    def __init__(self, model: str, base_url: str = "http://localhost:8000/v1") -> None:
        super().__init__(model=model, base_url=base_url)


class TinkerBackend(OpenAICompatibleBackend):
    """Thinking Machines Tinker (OpenAI-compatible endpoint).

    UNVERIFIED: no live call has ever succeeded through this backend.
    The API key is read from the TINKER_API_KEY environment variable at
    run time and is never stored in this repo. Aileen's Tinker key must
    never be pasted into chat or into any file here.
    """

    name = "tinker"

    def __init__(
        self,
        model: str,
        base_url: str = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1",
        api_key: str | None = None,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("TINKER_API_KEY")
        if not key:
            raise ValueError(
                "TinkerBackend needs an API key: set TINKER_API_KEY in the "
                "environment. Never paste the key into chat or into a file."
            )
        super().__init__(model=model, base_url=base_url, api_key=key)


def make_backend(config) -> ModelBackend:
    """Build the backend named by a RunConfig."""
    if config.backend == "fake":
        return FakeBackend()
    if config.backend == "ollama":
        return OllamaBackend(model=config.model)
    if config.backend == "vllm":
        return VLLMBackend(model=config.model)
    if config.backend == "tinker":
        return TinkerBackend(model=config.model)
    raise ValueError(f"unknown backend: {config.backend!r}")
