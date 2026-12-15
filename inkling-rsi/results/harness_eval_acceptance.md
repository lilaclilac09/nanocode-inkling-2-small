# Harness Evaluation Acceptance Report

- **Verdict:** PASS
- **Fixed model:** `Inkling 2 Mini` (rev `fcd43a4241eb`) + adapter `inkling-2-mini-pi` (rev `4e7750385d9c`), fingerprint `d131a9eecef42d73`
- **Harness under test:** `nanocodex_inkling` (fingerprint `bd7c1e37a0d7eb5c`)

## 1. Visible vs Sealed Hidden (Score, Overfitting Gap, Cost, Failures)

| Metric | Visible (Dev) | Hidden (Sealed Acceptance) | Gap / Delta |
|---|---:|---:|---:|
| Score | 90.0% (9/10) | 66.7% (4/6) | +23.3 pp (overfitting gap) |
| Failures counted | 1 | 2 | +1 |
| Total cost (USD) | $0.001910 | $0.001532 | $-0.000378 |
| Cost / solve (USD) | $0.000212 | $0.000383 | — |
| Total tokens | 4255 | 3275 | -980 |
| Max state-drift rho | 0.2400 | 0.2400 | +0.0000 |
| Drift alarms (rho >= 1) | 0 | 0 | +0 |

- Hidden feedback blocked from RSI loop: `True`
- Visible failures by category: `{"sensor_behaviour": 1}`
- Hidden failures by category: `{"sensor_behaviour": 2}`

## 2. Ordered Benchmarks

| Order | Benchmark | Trials | Score | Failures | Cost/trial (USD) | Protocol check |
|---:|---|---:|---:|---:|---:|---|
| 1 | Terminal-Bench 2.1 + DeepSWE v1.1 subset | 15 (3/task) | 80.0% | 3 | $0.000294 | 95% CI overlap -> `tie` |
| 2 | SWE-bench Pro public split | 9 (3/task) | 66.7% | 3 | $0.000350 | SWE-bench Verified blocked=`True` |
| 3 | Flex-RSI (dev / val / test one-shot) | 5 / 3 / 3 | 80.0% / 66.7% / 66.7% | 1 / 1 / 1 | $0.001470 / $0.001050 / $0.000482 | test 2nd run blocked=`True` |

## 3. Editor-vs-Editor (Paper 2) & Frozen-Improver Test

- **Editor-vs-Editor (5 shared targets):** initial mean gain `+0.0000`, evolved mean gain `+0.4400`, advantage 95% CI `[+0.1680, +0.7120]`, wins/losses/ties `5/0/0`, verdict=`rsi_proven` (`rsi_proven=True`).
- **Tokens per edit:** initial `1200.0` vs evolved `850.0` (`-350.0` tokens/edit).
- **Frozen-Improver (same H0, 2 rounds):** baseline gain `+0.0000` vs frozen evolved gain `+0.6000` (advantage `+0.6000` > noise floor `0.05` -> `improver_improved=True`).

## 4. RRSI Acceptance Gates & Offline RSI

- **Leakage screen:** `rejected_before_eval=True` (`['benchmark_keyword:\\bterminal[-_ ]?bench\\b', 'hardcoded_task_id:t05', 'hardcoded_task_file:parse_kv.py']`).
- **Noise floor & cost rule:** bloated candidate (`tokens_delta=+2700`, `cost/trial_delta=$+0.000054`) -> `noise_floor_passed=False`, `cost_rule_passed=False`, `rolled_back=True`.
- **Historical floor & pruning:** regression rejected=`True`, pruned unhelpful components=`2`.
- **No-op before/after rollback:** `decision=rolled_back`, `sha256=c9309d273530b8c2` == `c9309d273530b8c2`.
- **Offline RSI (1 change, human approval):** `max_turns` score `0.8` -> `1.0`, `status=pending_human_approval`, production file untouched=`True`.

## 5. Sensors (compile, behaviour, style) & State-Drift `rho`

| Target sensor | Order verified | Task passed | Target sensor passed | Numbers | Fix |
|---|---|---|---|---|---|
| `compile` | `compile,behaviour,style` | `False` | `False` | `{"files_checked": 2, "python_files": 2, "json_files": 0, "syntax_errors": 1}` | Fix syntax error in calc.py:1 (expected ':' (calc.py, line 1)) and re-run compile check. |
| `behaviour` | `compile,behaviour,style` | `False` | `False` | `{"exit_code": 1, "tests_run": 1, "tests_failed": 1, "duration_sec": 0.055}` | Run `python3 -m unittest test_calc.py` in workspace, inspect failing assertion (FAILED (failures=1)), and repair implementation. |
| `style` | `compile,behaviour,style` | `False` | `False` | `{"files_checked": 2, "violations": 3, "max_line_len": 116, "line_len_limit": 100, "by_rule": {"W291": 1, "E501": 1, "F401": 1}}` | Resolve 3 style violation(s) starting at calc.py:2 (W291: trailing whitespace). |

- **State-drift `rho` (read_tolerance=0.25):** clean `max_rho=0.4` (`passed=True`), injected drift `max_rho=1.2` (`alarm=True`, output sensors all passed=`True`, `trusted=False`, `passed=False`).
