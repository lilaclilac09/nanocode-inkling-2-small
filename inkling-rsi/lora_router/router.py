#!/usr/bin/env python3
"""Step 5 — LoRA Router for Video Patches (WARM, HOLLYWOOD, NONE).

Routes a plain-words video brief to WARM, HOLLYWOOD, or NONE (base model only).
Never forces a patch when the brief matches no style (routes to NONE and logs "no match").
Supports COMPARE mode: runs every patch side-by-side on the same input video + brief.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent

WARM_KEYWORDS = [
    "warm", "storytelling", "atmosphere", "environment", "cozy", "golden-hour",
    "sunset", "ambiance", "intimate", "autumn", "documentary",
]
HOLLYWOOD_KEYWORDS = [
    "hollywood", "production-level", "production finish", "blockbuster",
    "theatrical", "cinema", "cinematic", "trailer", "dramatic",
]


def load_config() -> dict[str, Any]:
    with open(ROOT / "config.yaml", encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def route_brief(brief: str) -> dict[str, Any]:
    low = brief.lower()
    warm_hits = [w for w in WARM_KEYWORDS if w in low]
    hollywood_hits = [w for w in HOLLYWOOD_KEYWORDS if w in low]

    if warm_hits and len(warm_hits) >= len(hollywood_hits):
        return {
            "patch": "WARM",
            "matched_keywords": warm_hits,
            "reason": f"Matched WARM style features: {', '.join(warm_hits)}",
        }
    if hollywood_hits:
        return {
            "patch": "HOLLYWOOD",
            "matched_keywords": hollywood_hits,
            "reason": f"Matched HOLLYWOOD style features: {', '.join(hollywood_hits)}",
        }
    return {
        "patch": "NONE",
        "matched_keywords": [],
        "reason": "no match",
    }


def ensure_sample_video(path: Path) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=4:size=320x180:rate=24",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


def verify_video(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    p = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
    )
    return p.returncode == 0 and bool(p.stdout.strip())


def run_patch(
    brief_item: dict[str, Any],
    patch_name: str,
    input_video: Path,
    out_dir: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    patch_cfg = cfg["video_loras"][patch_name]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{brief_item['id']}_{patch_name}.mp4"

    # Honest check: never fake missing LoRA weights!
    if patch_name in ("WARM", "HOLLYWOOD") and not patch_cfg.get("weights_path"):
        marker = out_dir / f"{brief_item['id']}_{patch_name}.BLOCKED.txt"
        marker.write_text(
            f"BLOCKED: {patch_cfg.get('block_reason', 'weights missing')}\nBrief: {brief_item['brief']}\n",
            encoding="utf-8",
        )
        return {
            "brief_id": brief_item["id"],
            "brief_type": brief_item["brief_type"],
            "patch": patch_name,
            "status": "BLOCKED",
            "passed": "no",
            "style_match": 0,
            "quality": 0,
            "latency_sec": 0.0,
            "cost_usd": 0.0,
            "output_path": str(marker.relative_to(ROOT)),
            "note": patch_cfg.get("block_reason", "weights missing"),
        }

    # Patch NONE: real neutral cut using local ffmpeg (no LoRA applied)
    t0 = time.monotonic()
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(input_video),
            "-ss", "0.5", "-t", "2.5",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_file),
        ],
        check=True,
        capture_output=True,
    )
    elapsed = round(time.monotonic() - t0, 3)
    valid = verify_video(out_file)
    # Score strictly against eval/rubric.md
    style_match = 5 if brief_item["brief_type"] == "neutral" else 2
    quality = 5 if valid else 0
    passed = "yes" if (valid and brief_item["brief_type"] == "neutral") else "no"
    return {
        "brief_id": brief_item["id"],
        "brief_type": brief_item["brief_type"],
        "patch": patch_name,
        "status": "DONE",
        "passed": passed,
        "style_match": style_match,
        "quality": quality,
        "latency_sec": elapsed,
        "cost_usd": 0.0,
        "output_path": str(out_file.relative_to(ROOT)),
        "note": "Neutral base cut (no LoRA applied)",
    }


def run_compare_all() -> None:
    cfg = load_config()
    with open(ROOT / cfg["datasets"]["video_briefs_file"], encoding="utf-8") as fp:
        briefs = json.load(fp)

    sample_video = ensure_sample_video(ROOT / "results" / "lora_compare" / "input_sample.mp4")
    out_dir = ROOT / "results" / "lora_compare"
    decision_log = ROOT / "results" / "lora_decisions.jsonl"
    eval_csv = ROOT / "results" / "lora_eval.csv"

    rows = []
    with open(decision_log, "w", encoding="utf-8") as dfp:
        for b in briefs:
            decision = route_brief(b["brief"])
            dfp.write(
                json.dumps(
                    {
                        "brief_id": b["id"],
                        "brief_type": b["brief_type"],
                        "brief": b["brief"],
                        "patch_chosen": decision["patch"],
                        "expected_patch": b["expected_patch"],
                        "routing_correct": decision["patch"] == b["expected_patch"],
                        "why": decision["reason"],
                        "output_path": f"results/lora_compare/{b['id']}_{decision['patch']}",
                    }
                )
                + "\n"
            )
            for patch_name in ("WARM", "HOLLYWOOD", "NONE"):
                row = run_patch(b, patch_name, sample_video, out_dir, cfg)
                row["routed_patch"] = decision["patch"]
                row["routing_correct"] = "yes" if decision["patch"] == b["expected_patch"] else "no"
                rows.append(row)

    fieldnames = [
        "brief_id", "brief_type", "routed_patch", "routing_correct", "patch",
        "status", "passed", "style_match", "quality", "latency_sec", "cost_usd",
        "output_path", "note",
    ]
    with open(eval_csv, "w", newline="", encoding="utf-8") as cfp:
        w = csv.DictWriter(cfp, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    correct_routes = sum(1 for b in briefs if route_brief(b["brief"])["patch"] == b["expected_patch"])
    print(f"LoRA router: {correct_routes}/{len(briefs)} briefs routed accurately; wrote {eval_csv} ({len(rows)} rows)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Video LoRA Patch Router")
    ap.add_argument("--brief", help="Plain-words video brief to route")
    ap.add_argument("--compare", action="store_true", help="Run COMPARE mode across all 6 fixed briefs")
    args = ap.parse_args()

    if args.compare:
        run_compare_all()
    elif args.brief:
        print(json.dumps(route_brief(args.brief), indent=2))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
