import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

from merge_adapters import merge_peft_dirs
from train_adapter import collect_rollouts, compare_adapters, main, train_lora, training_rows
from train_tinker import benchmark_rollout_batching, collect_batched, train_steps

TRAIN = [{"id": "train", "prompt": "two plus two", "reference": "four", "wrong": "three"}]
HELDOUT = [{"id": "heldout", "prompt": "one plus one", "reference": "two", "wrong": "three"}]


def fixture_rows():
    answers = iter(["three", "four", "three", "three"])
    return collect_rollouts(TRAIN, lambda _: next(answers))


class TestTrajectories(unittest.TestCase):
    def test_tinker_batch_benchmark_controls_answers_and_alternates_order(self):
        sample = MagicMock(side_effect=lambda prompt, n: ["Friday"] * n)
        with patch("train_tinker.time.monotonic", side_effect=[0, 99, 100, 199, 200, 201, 202, 206]):
            report = benchmark_rollout_batching(sample, 1)
        self.assertEqual(report["individual"], {"seconds": [4], "p50_sec": 4, "p95_sec": 4, "p99_sec": 4})
        self.assertEqual(report["batched"], {"seconds": [1], "p50_sec": 1, "p95_sec": 1, "p99_sec": 1})
        self.assertEqual([call.args[1] for call in sample.call_args_list], [1, 1, 1, 1, 4, 4, 1, 1, 1, 1])
        with self.assertRaisesRegex(ValueError, "requires four exact answers"):
            benchmark_rollout_batching(lambda prompt, n: ["Monday"] * n, 1)

    def test_tinker_batched_collection_matches_local_qualification(self):
        rows = collect_batched(TRAIN, lambda prompt, n: ["three", "four", "three", "three"],
                               attempts=4, system_prompt="")
        self.assertEqual(rows, fixture_rows())
        self.assertEqual(training_rows(rows, TRAIN, HELDOUT), [rows[1]])
        with self.assertRaisesRegex(ValueError, "Expected 4 samples"):
            collect_batched(TRAIN, lambda prompt, n: ["four"], attempts=4, system_prompt="")

    def test_tinker_step_pipelines_both_requests_and_masks_prompt_loss(self):
        tinker, client = MagicMock(), MagicMock()
        weights = SimpleNamespace(tolist=lambda: [0, 1, 1])
        batch = [SimpleNamespace(loss_fn_inputs={"weights": weights})]
        outputs = [{"logprobs": SimpleNamespace(tolist=lambda: [-100, -2, -4])}]
        client.forward_backward.return_value.result.return_value.loss_fn_outputs = outputs
        with contextlib.redirect_stdout(io.StringIO()), patch("train_tinker.time.monotonic", side_effect=[2, 5]):
            self.assertEqual(train_steps(tinker, client, batch, steps=1, lr=0.001), ([3], [3]))
        self.assertEqual(client.mock_calls[:4], [
            call.forward_backward(batch, "cross_entropy"), call.optim_step(tinker.AdamParams.return_value),
            call.forward_backward().result(timeout=180), call.optim_step().result(timeout=180),
        ])

    def test_mixed_attempts_filter_and_verifier_tampering(self):
        rows = fixture_rows()
        self.assertEqual(training_rows(rows, TRAIN, HELDOUT), [rows[1]])
        with self.assertRaisesRegex(ValueError, "disjoint"):
            training_rows(rows, TRAIN, TRAIN)
        with self.assertRaisesRegex(ValueError, "trajectory"):
            training_rows([{**rows[0], "reward": 1}, *rows[1:]], TRAIN, HELDOUT)
        with self.assertRaisesRegex(ValueError, "verifier"):
            collect_rollouts([{**TRAIN[0], "wrong": "four"}], lambda _: "four")

    def test_compare_rejects_regression_against_existing(self):
        report = compare_adapters(HELDOUT, {
            "base": lambda _: "three", "existing": lambda _: "two", "candidate": lambda _: "three",
        })
        self.assertFalse(report["eligible_for_review"])
        self.assertTrue(report["results"]["existing"][0]["passed"])

    def test_compare_base_and_candidate_on_heldout(self):
        variants = {"base": lambda _: "three", "candidate": lambda _: "two"}
        report = compare_adapters(HELDOUT, variants)
        self.assertTrue(report["eligible_for_review"])
        self.assertEqual(report["scores"], {"base": {"passed": 0, "total": 1}, "candidate": {"passed": 1, "total": 1}})
        report = compare_adapters(HELDOUT, {"base": variants["candidate"], "candidate": variants["base"]})
        self.assertFalse(report["eligible_for_review"])
        self.assertEqual(report["regressions"], ["heldout"])

    def test_text_harness_settings_are_part_of_trajectory_validation(self):
        settings = {"system_prompt": "Reply with one word."}
        answers = iter(["three", "four", "three", "three"])
        rows = collect_rollouts(TRAIN, lambda _: next(answers), **settings)
        self.assertEqual(rows[0]["prompt"], "Reply with one word.\n\ntwo plus two")
        self.assertEqual(training_rows(rows, TRAIN, HELDOUT, **settings), [rows[1]])
        with self.assertRaisesRegex(ValueError, "trajectory"):
            training_rows(rows, TRAIN, HELDOUT)


class TestCpuPeft(unittest.TestCase):
    def test_train_save_reload_and_merge(self):
        try:
            import torch
            from peft import PeftModel
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
            from tokenizers.pre_tokenizers import Whitespace
            from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
        except ImportError as exc:
            self.skipTest(f"Optional training dependencies unavailable: {exc}")

        torch.manual_seed(42)
        config = GPT2Config(vocab_size=8, n_layer=1, n_head=1, n_embd=8, n_positions=16, eos_token_id=1)
        base = GPT2LMHeadModel(config)
        vocab = {token: index for index, token in enumerate(("<unk>", "<eos>", "two", "plus", "four", "three", "one"))}
        raw = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="<unk>", eos_token="<eos>")
        rows = training_rows(fixture_rows(), TRAIN, HELDOUT)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base.save_pretrained(root / "base")
            tokenizer.save_pretrained(root / "base")
            for name, rank in (("first", 2), ("second", 3)):
                metadata = train_lora(
                    GPT2LMHeadModel.from_pretrained(root / "base"), tokenizer, rows, root / name,
                    target_modules=["c_attn"], base_revision="fixture-v1", harness="text-fixture",
                    steps=2, rank=rank, lr=0.02, base_model=root / "base", heldout_tasks=HELDOUT,
                )
                self.assertEqual(len(metadata["losses"]), 2)
                self.assertEqual(len(metadata["step_seconds"]), 2)
                self.assertTrue(all(seconds > 0 for seconds in metadata["step_seconds"]))
                self.assertEqual(metadata["device"], "cpu")
                self.assertEqual(metadata["base_revision"], "fixture-v1")
                self.assertTrue((root / name / "tokenizer.json").is_file())
            merged = merge_peft_dirs([root / "first", root / "second"], root / "merged")

            def load(path):
                return PeftModel.from_pretrained(GPT2LMHeadModel.from_pretrained(root / "base"), path).eval()

            a, b, combined = [load(path) for path in (root / "first", root / "second", merged)]
            ids = tokenizer("two plus two", return_tensors="pt").input_ids
            with torch.inference_mode():
                self.assertEqual(a(input_ids=ids).logits.shape, (1, 3, 8))
            delta = lambda model: model.base_model.model.transformer.h[0].attn.c_attn.get_delta_weight("default")
            self.assertGreater(delta(a).abs().sum().item(), 0)
            torch.testing.assert_close(delta(combined), (delta(a) + delta(b)) * 0.5)

            heldout = root / "heldout.json"
            heldout.write_text(json.dumps(HELDOUT))
            report_path = root / "evaluation.json"
            with patch("sys.argv", [
                "train_adapter.py", "compare", "--base", str(root / "base"), "--tasks", str(heldout),
                "--candidate", str(root / "first"), "--max-new-tokens", "1", "--output", str(report_path),
            ]), contextlib.redirect_stdout(io.StringIO()):
                status = main()
            report = json.loads(report_path.read_text())
            self.assertEqual(set(report["scores"]), {"base", "candidate"})
            self.assertEqual(report["results"]["candidate"][0]["task_id"], "heldout")
            self.assertEqual(status, 0 if report["eligible_for_review"] else 1)


if __name__ == "__main__":
    unittest.main()
