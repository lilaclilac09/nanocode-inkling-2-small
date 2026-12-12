"""Run configuration for the DiVE + BaseRSI try-out repo.

Stdlib only. No secrets are ever read from here: model names and
quantization labels are plain strings, and API keys (only needed by the
Tinker backend) come from the environment at run time, never from a file
in this repo.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class RunConfig:
    """Everything one loop run needs to know.

    backend: which backend to use — "fake", "ollama", "vllm", "tinker".
    model: model name passed to the backend (for example "qwen3:8b").
    quantization: quantization label for the model weights, for example
        "q4_0", "q4_k_m", "nf4". This is a label only: Ollama reads it
        from the model tag, Hugging Face 4-bit loading is documented in
        the README and NOT implemented here (it needs torch).
    members: how many ensemble members DiVE runs per round.
    rounds: maximum DiVE rounds / BaseRSI proposal rounds per task.
    timeout_s: per-call timeout in seconds for real backends.
    task_set: name of the task set in tasks.py (only "default" exists).
    """

    backend: str = "fake"
    model: str = "fake-scripted"
    quantization: str = "q4_0"
    members: int = 3
    rounds: int = 3
    timeout_s: int = 30
    task_set: str = "default"

    @classmethod
    def from_env(cls) -> "RunConfig":
        """Build a config from environment variables, falling back to defaults.

        DIVE_BACKEND, DIVE_MODEL, DIVE_QUANTIZATION, DIVE_MEMBERS,
        DIVE_ROUNDS, DIVE_TIMEOUT_S, DIVE_TASK_SET.
        """
        return cls(
            backend=os.environ.get("DIVE_BACKEND", "fake"),
            model=os.environ.get("DIVE_MODEL", "fake-scripted"),
            quantization=os.environ.get("DIVE_QUANTIZATION", "q4_0"),
            members=int(os.environ.get("DIVE_MEMBERS", "3")),
            rounds=int(os.environ.get("DIVE_ROUNDS", "3")),
            timeout_s=int(os.environ.get("DIVE_TIMEOUT_S", "30")),
            task_set=os.environ.get("DIVE_TASK_SET", "default"),
        )

    def validate(self) -> None:
        """Raise ValueError on a config that cannot run."""
        if self.backend not in ("fake", "ollama", "vllm", "tinker"):
            raise ValueError(f"unknown backend: {self.backend!r}")
        if self.members < 1:
            raise ValueError("members must be at least 1")
        if self.rounds < 1:
            raise ValueError("rounds must be at least 1")
        if self.timeout_s < 1:
            raise ValueError("timeout_s must be at least 1")
        if not self.model:
            raise ValueError("model must not be empty")
