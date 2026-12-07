#!/usr/bin/env python3
"""Step 8 — Local MCP Indexing Server (SQLite, zero external APIs).

Exposes EXACTLY 5 MCP tools (no more):
  1. index_repo(path)
  2. index_results()
  3. index_infra()
  4. search_index(query)
  5. get_leaderboard()
"""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "mcp_index" / "data" / "index.db"


def get_db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS docs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL,
            path TEXT NOT NULL,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            meta TEXT NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_docs_cat ON docs(category)")
    conn.commit()
    return conn


def index_repo(path: str = ".") -> dict[str, Any]:
    """Index code, README, configs, harness definitions, and LoRA metadata."""
    base = (ROOT / path).resolve() if not Path(path).is_absolute() else Path(path).resolve()
    conn = get_db()
    conn.execute("DELETE FROM docs WHERE category = 'repo'")
    count = 0
    exts = {".py", ".yaml", ".yml", ".md", ".json", ".sh"}
    for p in sorted(base.rglob("*")):
        if not p.is_file():
            continue
        if any(part in p.parts for part in (".git", "__pycache__", "data", "results")):
            continue
        if p.suffix.lower() not in exts:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace")[:20000]
        except OSError:
            continue
        rel = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
        conn.execute(
            "INSERT INTO docs(category, path, title, content, meta) VALUES (?, ?, ?, ?, ?)",
            ("repo", rel, p.name, text, json.dumps({"size": p.stat().st_size})),
        )
        count += 1
    conn.commit()
    conn.close()
    return {"indexed_repo_files": count, "db": str(DB_PATH)}


def index_results() -> dict[str, Any]:
    """Index every CSV and MD in results/ so any run is searchable by task, model, harness, adapter, patch, pass/fail, cost."""
    res_dir = ROOT / "results"
    conn = get_db()
    conn.execute("DELETE FROM docs WHERE category = 'results'")
    count = 0
    for p in sorted(res_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".csv", ".md", ".jsonl"):
            continue
        rel = str(p.relative_to(ROOT))
        if p.suffix.lower() == ".csv":
            with open(p, encoding="utf-8", newline="") as fp:
                reader = csv.DictReader(fp)
                for i, row in enumerate(reader, 1):
                    summary = " ".join(f"{k}={v}" for k, v in row.items())
                    conn.execute(
                        "INSERT INTO docs(category, path, title, content, meta) VALUES (?, ?, ?, ?, ?)",
                        ("results", f"{rel}#row{i}", f"{p.name} row {i}", summary, json.dumps(row)),
                    )
                    count += 1
        else:
            text = p.read_text(encoding="utf-8", errors="replace")[:30000]
            conn.execute(
                "INSERT INTO docs(category, path, title, content, meta) VALUES (?, ?, ?, ?, ?)",
                ("results", rel, p.name, text, json.dumps({"type": p.suffix})),
            )
            count += 1
    conn.commit()
    conn.close()
    return {"indexed_result_entries": count, "db": str(DB_PATH)}


def index_infra() -> dict[str, Any]:
    """Index inference configs, serving commands, latency profiles, and infra notes."""
    conn = get_db()
    conn.execute("DELETE FROM docs WHERE category = 'infra'")
    targets = [
        ROOT / "config.yaml",
        ROOT / "DECISIONS.md",
        ROOT / "PRIVACY.md",
        ROOT / "setup.sh",
        ROOT / "results" / "inference_smoke.md",
        ROOT / "results" / "latency.md",
    ]
    count = 0
    for p in targets:
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8", errors="replace")[:30000]
        rel = str(p.relative_to(ROOT))
        conn.execute(
            "INSERT INTO docs(category, path, title, content, meta) VALUES (?, ?, ?, ?, ?)",
            ("infra", rel, p.name, text, json.dumps({"kind": "infra"})),
        )
        count += 1
    conn.commit()
    conn.close()
    return {"indexed_infra_files": count, "db": str(DB_PATH)}


def search_index(query: str, limit: int = 8) -> list[dict[str, Any]]:
    """Return ranked hits with file path + one-line reason."""
    tokens = [t.lower().strip(".,?!") for t in query.split() if len(t.strip(".,?!")) >= 2]
    stop = {"which", "what", "the", "for", "and", "with", "from", "that", "this", "are", "was", "did"}
    terms = [t for t in tokens if t not in stop] or tokens
    # Map common task number phrasing ("task 7" -> "t07")
    expanded = list(terms)
    for idx, t in enumerate(terms):
        if t.isdigit() and idx > 0 and terms[idx - 1] == "task":
            expanded.append(f"t{int(t):02d}")

    conn = get_db()
    rows = conn.execute("SELECT category, path, title, content FROM docs").fetchall()
    conn.close()

    scored = []
    for cat, path, title, content in rows:
        hay = f"{path} {title} {content}".lower()
        hits = [t for t in expanded if t in hay]
        if not hits:
            continue
        score = len(hits) * 10 + sum(min(hay.count(t), 5) for t in hits)
        if cat == "results":
            score += 25
        if "passed=true" in hay or "passed=yes" in hay:
            score += 5
        if any(t.startswith("t0") or t.startswith("t1") or t.startswith("t2") for t in expanded) and any(
            f"task_id={t}" in hay for t in expanded
        ):
            score += 40
        if "leaderboard" in path.lower() and ("fastest" in query.lower() or "won" in query.lower() or "best" in query.lower()):
            score += 20
        # Extract first matching line as one-line reason
        reason_line = ""
        for ln in content.splitlines():
            low = ln.lower()
            if any(t in low for t in hits):
                reason_line = ln.strip()[:140]
                break
        scored.append(
            {
                "score": score,
                "category": cat,
                "path": path,
                "reason": reason_line or f"matched terms: {', '.join(hits)}",
            }
        )
    scored.sort(key=lambda x: -x["score"])
    return scored[:limit]


def get_leaderboard() -> str:
    """Return the current leaderboard from Step 7."""
    lb = ROOT / "results" / "leaderboard.md"
    if not lb.exists():
        return "Leaderboard not generated yet. Run `python3 eval/build_leaderboard.py`."
    return lb.read_text(encoding="utf-8")


def run_mcp_server() -> None:
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("inkling-rsi-index")
    mcp.tool()(index_repo)
    mcp.tool()(index_results)
    mcp.tool()(index_infra)
    mcp.tool()(search_index)
    mcp.tool()(get_leaderboard)
    mcp.run(transport="stdio")


if __name__ == "__main__":
    run_mcp_server()
