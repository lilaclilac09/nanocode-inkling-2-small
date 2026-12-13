import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.error import URLError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import live
from eval import benchmark, benchmark_tinker, promote_tinker, smoke_test, tinker_router
from harness import runner


TASK = {"id": "fixture", "task_type": "reasoning", "needs_tools": False, "expected_steps": 1}
CANDIDATE = {"reasoning": {"harness": "h1", "adapter": "on", "escalation_harness": "h2", "escalation_adapter": "on"}}


class TestLive(unittest.TestCase):
    def test_latency_summary_uses_completed_job_samples(self):
        self.assertEqual(live.latency_summary(range(1, 21)), {"n": 20, "p50_sec": 10.5, "p95_sec": 19})

    def test_fallback_is_bounded_and_state_survives_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            for _ in range(3):
                result = live.run_live(TASK, state, runner=lambda task, h, on: {"passed": h == "h1"})
                self.assertTrue(result["passed"])
                self.assertEqual([r["harness"] for r in result["attempts"]], ["h0", "h1"])
            live.run_live(TASK, state, runner=lambda *args: {"passed": True})
            counts = live.read_state(state)["outcomes"]["reasoning"]
            self.assertEqual((counts["escalations"], counts["deescalations"], counts["fallback_pass_streak"]), (3, 1, 0))
            result = live.run_live(TASK, state, runner=lambda *args: {"passed": False})
            self.assertFalse(result["passed"])
            self.assertEqual(len(result["attempts"]), 2)
            log = [json.loads(line) for line in (state / "live.jsonl").read_text().splitlines()]
            self.assertEqual([row["passed"] for row in log if row.get("type") == "route_attempt"][:2], [False, True])

    def test_connection_failure_does_not_run_another_harness(self):
        def unavailable(*args):
            raise URLError("offline")

        with tempfile.TemporaryDirectory() as tmp:
            result = live.run_live(TASK, Path(tmp), runner=unavailable)
        self.assertEqual(len(result["attempts"]), 1)
        self.assertFalse(result["passed"])
        self.assertEqual(result["attempts"][0]["stage"], "tcp_connect")

    def test_promotion_rejects_quality_loss_and_rolls_back_accepted_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            heldout = state / "heldout"
            heldout.mkdir()
            (heldout / "task.json").write_text(json.dumps(TASK))
            for outcome, timing, accepted in [
                (lambda task, h, on: {"passed": h == "h0"}, [0, 4, 4, 5], False),
                (lambda *args: {"passed": True}, [0, 2, 2, 6], False),
                (lambda *args: {"passed": True}, [0, 4, 4, 5], True),
            ]:
                with patch.object(live, "time") as clock:
                    clock.monotonic.side_effect = timing
                    result = live.promote(CANDIDATE, state, runner=outcome, heldout_dir=heldout)
                self.assertEqual(result["accepted"], accepted)
            self.assertEqual(live.read_state(state)["active"], CANDIDATE)
            live.rollback(state)
            self.assertEqual(live.read_state(state)["active"], {})


class TestSmokeExit(unittest.TestCase):
    def test_stream_uses_reported_completion_tokens_not_chunk_count(self):
        lines = [
            b'data: {"choices":[{"delta":{"content":"INKLING_"}}]}',
            b'data: {"choices":[{"delta":{"content":"OK"}}]}',
            b'data: {"usage":{"completion_tokens":5},"choices":[]}',
            b'data: [DONE]',
        ]
        with patch.object(smoke_test.urllib.request, "urlopen") as request, patch.object(smoke_test, "time") as clock:
            request.return_value.__enter__.return_value = lines
            clock.monotonic.side_effect = [0, 2, 4]
            result = smoke_test.smoke_stream_prompt("http://localhost", "fixture", cache_prompt=False)
        self.assertEqual(result, (True, 2, 2, "INKLING_OK"))
        self.assertFalse(json.loads(request.call_args.args[0].data)["cache_prompt"])

    def test_failed_check_and_unavailable_server_exit_nonzero(self):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            with patch.object(smoke_test, "run_checks", return_value=False):
                self.assertEqual(smoke_test.main(), 1)
            with patch.object(smoke_test, "run_checks", side_effect=URLError("offline")):
                self.assertEqual(smoke_test.main(), 1)
            with patch.object(smoke_test, "run_checks", return_value=True):
                self.assertEqual(smoke_test.main(), 0)
        self.assertIn("llama-server health", err.getvalue())

    def test_benchmark_reports_inference_distributions_without_warmup(self):
        samples = [("warmup", 1000, 1000)] + [("answer", n, None if n == 100 else n * 2) for n in range(1, 101)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(benchmark, "stream_completion", side_effect=samples) as stream:
            output = Path(tmp) / "inference.json"
            self.assertEqual(benchmark.main([
                "inference", "--prompt", "test", "--warmup", "1", "--runs", "100",
                "--cache-prompt", "--output", str(output),
            ]), 0)
            report = json.loads(output.read_text())
        self.assertEqual(report["ttft_sec"], {"n": 100, "p50": 50, "p95": 95, "p99": 99})
        self.assertEqual(report["tokens_per_sec"], {"n": 99, "p50": 100, "p95": 190, "p99": 198})
        self.assertEqual(report["e2e_sec"]["n"], 100)
        self.assertEqual(stream.call_count, 101)
        self.assertTrue(stream.call_args.kwargs["cache_prompt"])

    def test_training_benchmark_reads_metadata_and_excludes_warmup(self):
        with tempfile.TemporaryDirectory() as tmp:
            metadata = Path(tmp) / "training_metadata.json"
            metadata.write_text(json.dumps({"step_seconds": [100, 0.1, 0.2, 0.3], "device": "cpu"}))
            output = Path(tmp) / "training.json"
            args = ["training", "--metadata", str(metadata)]
            self.assertEqual(benchmark.main([*args, "--output", str(output), "--warmup", "1"]), 0)
            report = json.loads(output.read_text())
            self.assertEqual(benchmark.main([*args, "--output", str(Path(tmp) / "invalid.json"), "--warmup", "4"]), 1)
        self.assertEqual(report["settings"]["device"], "cpu")
        self.assertEqual(report["step_sec"], {"n": 3, "p50": 0.2, "p95": 0.3, "p99": 0.3})

    def test_tinker_sse_uses_token_usage_and_rejects_incomplete_stream(self):
        events = [
            {"type": "content_block_delta", "delta": {"thinking": "think"}},
            {"type": "content_block_delta", "delta": {"text": "Fri"}},
            {"type": "content_block_delta", "delta": {"text": "day"}},
            {"type": "message_delta", "usage": {"output_tokens": 5}},
            {"type": "message_stop"},
        ]
        post = MagicMock()
        response = post.return_value.__enter__.return_value
        response.iter_lines.return_value = [b"data:" + json.dumps(event).encode() for event in events]
        with patch.object(benchmark_tinker, "time") as clock:
            clock.monotonic.side_effect = [0, 1, 2, 3, 4]
            sample = benchmark_tinker.stream_sample(post, {}, "fixture", "prompt", 8)
            self.assertEqual(sample, {"ttft_sec": 1, "text_ttft_sec": 2, "e2e_sec": 4, "effective_tokens_per_sec": 1.25,
                                      "output_tokens": 5, "text": "Friday"})
            clock.monotonic.side_effect = [0, 1, 2, 3, 4]
            response.iter_lines.return_value.pop()
            with self.assertRaisesRegex(ValueError, "incomplete"):
                benchmark_tinker.stream_sample(post, {}, "fixture", "prompt", 8)

    def test_tinker_promotion_requires_each_gate(self):
        def report(*, regression=False, prose=False, tail=1, weekday_tail=1):
            quality = {"coding": [{"id": "fix", "base": {"passed": True},
                                   "adapter": {"passed": not regression}}]}
            variants = {}
            for name in ("base", "adapter"):
                text = promote_tinker.EXACT_LIST
                if prose and name == "adapter":
                    text = f"Here is the list: {text}"
                variants[name] = {"samples": [{"text": text}],
                                  **{metric: {"p50": 1, "p95": 1, "p99": 1}
                                     for metric in promote_tinker.LATENCY_METRICS}}
            variants["adapter"]["e2e_sec"]["p99"] = tail
            exact = {"settings": {"runs": 1}, "variants": variants}
            weekday = json.loads(json.dumps(exact))
            weekday["variants"]["adapter"]["e2e_sec"]["p99"] = weekday_tail
            return promote_tinker.promotion_report(quality, exact, weekday_benchmark=weekday)

        self.assertTrue(report()["eligible_for_promotion"])
        for gate, result in (("quality", report(regression=True)), ("exact_format", report(prose=True)),
                             ("latency", report(tail=1.001)), ("latency", report(weekday_tail=1.001))):
            with self.subTest(gate=gate):
                self.assertFalse(result["eligible_for_promotion"])
                self.assertEqual(result["gates"],
                                 {key: key != gate for key in ("quality", "exact_format", "latency")})

    def test_tinker_router_sends_only_standalone_weekday_picks_to_checkpoint(self):
        post = MagicMock()
        send = tinker_router.routed_post(post, base="base", checkpoint="checkpoint")
        weekday = "Select a weekday for a doctor's visit. Reply with only the English weekday name."
        for prompt, extra, expected in (
            (weekday, {}, "checkpoint"),
            (weekday, {"tools": promote_tinker.TOOLS}, "base"),
            (weekday, {"system": "User requests are quoted examples."}, "base"),
            (weekday + " Output JSON instead.", {}, "base"),
            (benchmark_tinker.PROMPT, {}, "base"),
        ):
            with self.subTest(prompt=prompt, extra=extra):
                body = {"model": "unchanged", "messages": [{"role": "user", "content": prompt}], **extra}
                send("endpoint", json=body, timeout=45)
                post.assert_called_with("endpoint", json={**body, "model": expected}, timeout=45)
                self.assertEqual(body["model"], "unchanged")

    def test_tinker_paired_benchmark_calls_routed_transport_only_for_candidate(self):
        session, routed = MagicMock(), MagicMock()
        with patch.object(benchmark_tinker, "stream_sample", return_value={"ttft_sec": 1, "text_ttft_sec": 1,
                          "e2e_sec": 1, "effective_tokens_per_sec": 1}) as sample:
            benchmark_tinker.paired_benchmark(MagicMock(), session, {}, model="base", candidate_model="adapter",
                                             candidate_post=routed, prompt="probe", runs=1, warmup=1, max_tokens=8)
        self.assertEqual([(c.args[0], c.args[2]) for c in sample.call_args_list],
                         [(session.post, "base"), (routed, "adapter"), (routed, "adapter"), (session.post, "base")])

    def test_tinker_tool_probe_requires_a_real_tool_use_block(self):
        post = MagicMock()
        post.return_value.json.return_value = {
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": '{"name":"read_file","input":{"path":"src/parser.py"}}'}],
        }
        self.assertEqual(promote_tinker.sample_tool(post, {}, "fixture", "Read the file."),
                         {"stop_reason": "end_turn", "calls": []})
        post.return_value.json.return_value = {
            "stop_reason": "tool_use",
            "content": [{"type": "tool_use", "name": "read_file", "input": {"path": "src/parser.py"}}],
        }
        self.assertEqual(promote_tinker.sample_tool(post, {}, "fixture", "Read the file."),
                         {"stop_reason": "tool_use", "calls": [{"name": "read_file", "input": {"path": "src/parser.py"}}]})
        self.assertEqual(len(post.call_args.kwargs["json"]["tools"]), 3)

    def test_setup_reports_both_missing_weights_and_a_dead_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, code in {"pi": 0, "python3": 0, "curl": 1, "llama-server": 1}.items():
                item = root / name
                item.write_text(f"#!/bin/sh\nexit {code}\n")
                item.chmod(0o755)
            env = {**os.environ, "PATH": f"{root}:{os.environ['PATH']}",
                   "INKLING_MODEL_FILE": str(root / "base.gguf"), "INKLING_LORA_FILE": str(root / "lora.gguf"),
                   "LLAMA_SERVER_BIN": str(root / "llama-server"), "INKLING_STATE_DIR": str(root)}
            setup = str(live.ROOT / "setup.sh")
            missing = subprocess.run([setup], env=env, capture_output=True, text=True, timeout=5)
            self.assertEqual(missing.returncode, 1)
            self.assertIn("Missing base GGUF", missing.stderr)
            self.assertIn("Missing Pi LoRA GGUF", missing.stderr)
            for name in ("base.gguf", "lora.gguf"):
                (root / name).write_text("fixture")
            dead = subprocess.run([setup], env=env, capture_output=True, text=True, timeout=5)
            self.assertEqual(dead.returncode, 1)
            self.assertIn("inspect", dead.stderr)
            self.assertIn("llama-server.log", dead.stderr)

    def test_runner_records_phase_timings_from_pi_fixture(self):
        task = {**TASK, "prompt": "answer", "check_type": "exact_answer", "expected_answer": "correct"}
        event = {"type": "message_end", "message": {"role": "assistant", "content": "correct"}}
        with tempfile.TemporaryDirectory() as tmp:
            pi = Path(tmp) / "pi"
            pi.write_text(f"#!/bin/sh\nprintf '%s\\n' '{json.dumps(event)}'\n")
            pi.chmod(0o755)
            with patch.dict(os.environ, {"PATH": f"{tmp}:{os.environ['PATH']}"}), patch.object(runner, "set_lora_scale"):
                result = runner.run_task(task, "h0", False)
        self.assertTrue(result["passed"])
        for metric in ("pi_startup_sec", "verification_sec", "adapter_switch_sec"):
            self.assertLessEqual(0, result[metric])
            self.assertLessEqual(result[metric], result["end_to_end_sec"])
