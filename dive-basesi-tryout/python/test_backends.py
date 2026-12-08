"""Tests for backends.py. Stdlib unittest only. No live servers are used."""

import os
import unittest
from unittest.mock import patch

from backends import (
    BackendError,
    FakeBackend,
    ModelBackend,
    OllamaBackend,
    TinkerBackend,
    VLLMBackend,
    make_backend,
)
from config import RunConfig


class TestFakeBackend(unittest.TestCase):
    def test_first_matching_rule_wins(self):
        backend = FakeBackend(
            rules=[("hello", "A"), ("hello world", "B")],
            default_response="?",
        )
        self.assertEqual(backend.generate("say hello world"), "A")

    def test_default_response_when_no_rule_matches(self):
        backend = FakeBackend(
            rules=[("zzz", "A")], default_response="dunno"
        )
        self.assertEqual(backend.generate("anything"), "dunno")

    def test_calls_are_recorded(self):
        backend = FakeBackend()
        backend.generate("p1")
        backend.generate("p2")
        self.assertEqual(backend.calls, ["p1", "p2"])


class TestActivationGap(unittest.TestCase):
    def test_base_backend_refuses(self):
        with self.assertRaises(NotImplementedError):
            ModelBackend().activation_gap("with", "without")

    def test_fake_backend_refuses(self):
        with self.assertRaises(NotImplementedError):
            FakeBackend().activation_gap("with", "without")


class TestHttpBackendsWithoutServer(unittest.TestCase):
    def test_ollama_unreachable_raises_backend_error(self):
        # Port 1 on loopback refuses connections; nothing can listen there.
        backend = OllamaBackend(model="x", base_url="http://127.0.0.1:1")
        with self.assertRaises(BackendError):
            backend.generate("hi", timeout_s=5)

    def test_vllm_unreachable_raises_backend_error(self):
        backend = VLLMBackend(model="x", base_url="http://127.0.0.1:1/v1")
        with self.assertRaises(BackendError):
            backend.generate("hi", timeout_s=5)

    def test_tinker_needs_a_key(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                TinkerBackend(model="x")


class TestMakeBackend(unittest.TestCase):
    def test_fake(self):
        self.assertIsInstance(make_backend(RunConfig(backend="fake")), FakeBackend)

    def test_unknown(self):
        with self.assertRaises(ValueError):
            make_backend(RunConfig(backend="nope"))


if __name__ == "__main__":
    unittest.main()
