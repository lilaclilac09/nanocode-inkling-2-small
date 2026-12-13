"""Evaluate a hosted Inkling 2 Small checkpoint without deploying it."""

import argparse
import json
import os
import time
from pathlib import Path

if __package__:
    from .benchmark_tinker import MESSAGES_URL, MODEL, PROMPT, paired_benchmark, stream_sample
    from .benchmark import percentiles
    from .tinker_router import routed_post, select_model
else:
    from benchmark_tinker import MESSAGES_URL, MODEL, PROMPT, paired_benchmark, stream_sample
    from benchmark import percentiles
    from tinker_router import routed_post, select_model

WEEKDAY_TASKS = (Path(__file__).resolve().parents[2] / "harness-adapter-tools/python/weekday_heldout.json")
EXACT_LIST = ", ".join(str(n) for n in range(1, 17))
CODING = (
    ("python-bounds", "Fix the off-by-one in this Python loop to visit indices 0 through n-1: "
     "`for i in range(n + 1):`. Return only the corrected loop header.", "for i in range(n):"),
    ("javascript-sort", "In JavaScript, let xs = [2, 10, 1]; xs.sort(); "
     "Return only JSON.stringify(xs), no code fences.", "[1,10,2]"),
    ("sql-nulls", "A SQL table t has one column x with rows NULL, 2, NULL, 2, 5. "
     "What does SELECT COUNT(DISTINCT x) FROM t return? Return only the integer.", "2"),
)
TOOL_TASKS = (
    ("inspect-file", "Read the contents of src/parser.py. Use the appropriate tool.",
     "read_file", {"path": "src/parser.py"}),
    ("find-symbol", "Find occurrences of the text parse_config. Use the appropriate tool.",
     "search_text", {"query": "parse_config"}),
    ("list-tests", "List entries directly inside the directory tests. Use the appropriate tool.",
     "list_directory", {"path": "tests"}),
)
TOOLS = [
    {"name": name, "description": description, "input_schema": {
        "type": "object", "properties": {arg: {"type": "string"}}, "required": [arg],
        "additionalProperties": False,
    }}
    for name, description, arg in (
        ("read_file", "Read the contents of one file by path.", "path"),
        ("search_text", "Find occurrences of a text query in the workspace.", "query"),
        ("list_directory", "List entries directly inside a directory by path.", "path"),
    )
]
LATENCY_METRICS = ("ttft_sec", "text_ttft_sec", "e2e_sec")


def sample_tool(post, headers, model, prompt):
    response = post(MESSAGES_URL, headers=headers, timeout=45, json={
        "model": model, "max_tokens": 256, "temperature": 0,
        "output_config": {"effort": "low"}, "messages": [{"role": "user", "content": prompt}],
        "tools": TOOLS,
    })
    response.raise_for_status()
    message = response.json()
    calls = [{"name": block["name"], "input": block["input"]}
             for block in message["content"] if block["type"] == "tool_use"]
    return {"stop_reason": message["stop_reason"], "calls": calls}


def evaluate_quality(post, headers, candidate, *, candidate_post=None):
    models = {"base": MODEL, "adapter": candidate}
    results = {"weekday": [], "coding": [], "tools": []}
    weekday = json.loads(WEEKDAY_TASKS.read_text(encoding="utf-8"))
    for category, tasks in (
        ("weekday", [(t["id"], t["prompt"], t["reference"]) for t in weekday]),
        ("coding", CODING),
        ("tools", [(task_id, prompt, {"stop_reason": "tool_use", "calls": [{"name": name, "input": args}]})
                   for task_id, prompt, name, args in TOOL_TASKS]),
    ):
        for index, (task_id, prompt, expected) in enumerate(tasks):
            row = {"id": task_id}
            for variant in (models if index % 2 == 0 else reversed(models)):
                model = models[variant]
                send = candidate_post if variant == "adapter" and candidate_post is not None else post
                observed = (sample_tool(send, headers, model, prompt) if category == "tools"
                            else stream_sample(send, headers, model, prompt, 256)["text"])
                row[variant] = {"passed": observed == expected, "observed": observed}
            results[category].append(row)
    return results


def slower_metrics(benchmark):
    variants = benchmark["variants"]
    return [f"{metric}.{p}" for metric in LATENCY_METRICS for p in ("p50", "p95", "p99")
            if variants["adapter"][metric][p] > variants["base"][metric][p]]


def promotion_report(quality, benchmark, *, weekday_benchmark=None):
    scores = {category: {variant: sum(row[variant]["passed"] for row in rows)
                         for variant in ("base", "adapter")} for category, rows in quality.items()}
    regressions = [row["id"] for rows in quality.values() for row in rows
                   if row["base"]["passed"] and not row["adapter"]["passed"]]
    variants = benchmark["variants"]
    exact = {name: sum(row["text"] == EXACT_LIST for row in variants[name]["samples"])
             for name in ("base", "adapter")}
    slower = slower_metrics(benchmark)
    if weekday_benchmark is not None:
        slower += [f"weekday.{metric}" for metric in slower_metrics(weekday_benchmark)]
    gates = {
        "quality": not regressions and all(score["adapter"] > 0 for score in scores.values()),
        "exact_format": exact["adapter"] == benchmark["settings"]["runs"],
        "latency": not slower,
    }
    return {"eligible_for_promotion": all(gates.values()), "gates": gates, "quality_scores": scores,
            "quality_regressions": regressions, "exact_list_passes": exact,
            "slower_percentiles": slower, "quality": quality, "benchmark": benchmark}


def routing_report(checkpoint):
    weekday = json.loads(WEEKDAY_TASKS.read_text(encoding="utf-8"))
    cases = ([(t["prompt"], False, True) for t in weekday]
             + [(prompt, False, False) for _, prompt, _ in CODING]
             + [(prompt, True, False) for _, prompt, _, _ in TOOL_TASKS]
             + [(PROMPT, False, False),
                ("Pick a weekday for training. Reply with only the English weekday name.", False, True),
                ("Select a weekday for a doctor's visit. Reply with only the English weekday name.", False, True),
                ("Choose a weekday for a meeting. Give the date in JSON.", False, False),
                ("What weekday was 2024-01-01?", False, False),
                (weekday[0]["prompt"], True, False)])
    def select(prompt, tools):
        return select_model(prompt, base=MODEL, checkpoint=checkpoint, tools=tools) == checkpoint

    mismatches = [prompt for prompt, tools, expected in cases if select(prompt, tools) != expected]
    timings_us = []
    for _ in range(1000):
        for prompt, tools, _ in cases:
            start = time.perf_counter_ns()
            select(prompt, tools)
            timings_us.append((time.perf_counter_ns() - start) / 1000)
    return {"correct": len(cases) - len(mismatches), "total": len(cases),
            "mismatches": mismatches, "classifier_us": percentiles(timings_us)}


def main():
    import requests

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-model", required=True, help="Tinker sampler checkpoint")
    parser.add_argument("--route-by-task", action="store_true", help="compare the task router rather than the bare adapter")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--runs", type=int, default=30, help="measured pairs; at least 30")
    args = parser.parse_args()
    key = os.getenv("TINKER_API_KEY")
    if not key or not args.candidate_model.startswith("tinker://") or args.runs < 30 or args.output.exists():
        parser.error("Set TINKER_API_KEY, use a sampler checkpoint, at least 30 pairs and a new output path")
    headers = {"anthropic-version": "2023-06-01", "x-api-key": key}
    weekday_benchmark = None
    with requests.Session() as session:
        candidate_post = (routed_post(session.post, base=MODEL, checkpoint=args.candidate_model)
                          if args.route_by_task else None)
        quality = evaluate_quality(session.post, headers, args.candidate_model, candidate_post=candidate_post)
        settings = dict(model=MODEL, candidate_model=args.candidate_model, candidate_post=candidate_post,
                        runs=args.runs, warmup=2, max_tokens=256)
        benchmark = paired_benchmark(requests.post, session, headers, prompt=PROMPT, **settings)
        if args.route_by_task:
            weekday = json.loads(WEEKDAY_TASKS.read_text(encoding="utf-8"))
            weekday_benchmark = paired_benchmark(requests.post, session, headers, prompt=weekday[0]["prompt"], **settings)
    report = promotion_report(quality, benchmark, weekday_benchmark=weekday_benchmark)
    if args.route_by_task:
        report.update(routing=routing_report(args.candidate_model), weekday_benchmark=weekday_benchmark)
    with args.output.open("x", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)
    print(json.dumps({key: value for key, value in report.items() if key not in
                      ("quality", "benchmark", "weekday_benchmark")}))
    return 0 if report["eligible_for_promotion"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
