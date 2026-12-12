"""Tests for config.py. Stdlib unittest only."""

import os
import unittest
from unittest.mock import patch

from config import RunConfig


class TestDefaults(unittest.TestCase):
    def test_defaults_are_cheap_and_local(self):
        cfg = RunConfig()
        self.assertEqual(cfg.backend, "fake")
        self.assertEqual(cfg.quantization, "q4_0")
        self.assertEqual(cfg.members, 3)
        self.assertEqual(cfg.rounds, 3)
        cfg.validate()

    def test_validate_rejects_bad_backend(self):
        with self.assertRaises(ValueError):
            RunConfig(backend="nope").validate()

    def test_validate_rejects_zero_members(self):
        with self.assertRaises(ValueError):
            RunConfig(members=0).validate()

    def test_validate_rejects_zero_rounds(self):
        with self.assertRaises(ValueError):
            RunConfig(rounds=0).validate()

    def test_validate_rejects_empty_model(self):
        with self.assertRaises(ValueError):
            RunConfig(model="").validate()


class TestFromEnv(unittest.TestCase):
    def test_env_overrides(self):
        env = {
            "DIVE_BACKEND": "ollama",
            "DIVE_MODEL": "qwen3:8b",
            "DIVE_QUANTIZATION": "q4_k_m",
            "DIVE_MEMBERS": "5",
            "DIVE_ROUNDS": "2",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = RunConfig.from_env()
        self.assertEqual(cfg.backend, "ollama")
        self.assertEqual(cfg.model, "qwen3:8b")
        self.assertEqual(cfg.quantization, "q4_k_m")
        self.assertEqual(cfg.members, 5)
        self.assertEqual(cfg.rounds, 2)
        cfg.validate()


if __name__ == "__main__":
    unittest.main()
