#!/usr/bin/env python3
"""Helper CLI for orchestrating North Code agent swarms in the Canada-India AI Hackathon."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

NORTH_CODE_BIN = "/Users/tejas/.local/bin/north-code"
DEFAULT_PROJECT = str(Path(__file__).resolve().parents[4])
PROVIDER = "opencode"

MODEL_ALIASES: dict[str, str] = {
    "glm-fast": "control-plane/modelvault/glm-5-3-fast",
    "default": "control-plane/modelvault/glm-5-3-fast",
    "glm-flash": "control-plane/modelvault/glm-5-3-flash",
    "deepseek": "control-plane/modelvault/deepseek-v4-1-flash-1017",
    "kimi": "control-plane/modelvault/kimi-k3-b200-pd-1p1d",
}


def resolve_model(model: str) -> str:
    if model in MODEL_ALIASES:
        return MODEL_ALIASES[model]
    if model.startswith("control-plane/"):
        return model
    if model.startswith("modelvault/"):
        return f"control-plane/{model}"
    return model


def run_single_task(task: dict[str, Any], project: str) -> dict[str, Any]:
    name = task.get("name") or task.get("title") or "worker"
    model_slug = resolve_model(task.get("model", "glm-fast"))
    mode = task.get("mode", "auto-accept-edits")
    prompt = task["prompt"]

    cmd = [
        NORTH_CODE_BIN,
        "thread",
        "start",
        "--title",
        task.get("title", name),
        "--provider",
        PROVIDER,
        "--model",
        model_slug,
        "--mode",
        mode,
        "--wait",
        "--json",
    ]
    if task.get("worktree"):
        cmd.extend(["--worktree", str(task["worktree"])])
    if task.get("branch"):
        cmd.extend(["--branch", str(task["branch"])])
    if task.get("output_schema"):
        cmd.extend(["--output-schema", str(task["output_schema"])])
    if task.get("variant"):
        cmd.extend(["--variant", str(task["variant"])])

    cmd.extend([project, prompt])

    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = round(time.monotonic() - t0, 2)

    parsed: dict[str, Any] = {}
    if proc.stdout.strip():
        try:
            parsed = json.loads(proc.stdout.strip())
        except json.JSONDecodeError:
            parsed = {"raw_stdout": proc.stdout.strip()}

    return {
        "name": name,
        "model": model_slug,
        "branch": task.get("branch"),
        "exit_code": proc.returncode,
        "elapsed_sec": elapsed,
        "threadId": parsed.get("threadId"),
        "status": parsed.get("status", "error" if proc.returncode != 0 else "unknown"),
        "reply": parsed.get("reply"),
        "output": parsed.get("output"),
        "error": parsed.get("error") or (proc.stderr.strip() if proc.returncode != 0 else None),
    }


def cmd_run(args: argparse.Namespace) -> int:
    prompt = Path(args.prompt_file).read_text() if args.prompt_file else args.prompt
    if not prompt:
        print("Error: provide --prompt or --prompt-file", file=sys.stderr)
        return 2
    task = {
        "name": args.title,
        "title": args.title,
        "model": args.model,
        "mode": args.mode,
        "worktree": args.worktree,
        "branch": args.branch,
        "output_schema": args.output_schema,
        "variant": args.variant,
        "prompt": prompt,
    }
    result = run_single_task(task, args.project)
    print(json.dumps(result, indent=2))
    return 0 if result["exit_code"] == 0 else 1


def cmd_fanout(args: argparse.Namespace) -> int:
    manifest = json.loads(Path(args.manifest).read_text())
    if not isinstance(manifest, list) or not manifest:
        print("Error: manifest must be a non-empty JSON list of tasks", file=sys.stderr)
        return 2

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        future_map = {
            pool.submit(run_single_task, task, args.project): task.get("name", f"task-{i}")
            for i, task in enumerate(manifest)
        }
        for fut in concurrent.futures.as_completed(future_map):
            res = fut.result()
            results.append(res)
            status_icon = "OK" if res["exit_code"] == 0 else "FAIL"
            print(
                f"[{status_icon}] {res['name']} ({res['model'].split('/')[-1]}) "
                f"in {res['elapsed_sec']}s | thread={res.get('threadId')}",
                flush=True,
            )

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"\nSaved full swarm results to {args.out}")
    else:
        print(json.dumps(results, indent=2))

    return 0 if all(r["exit_code"] == 0 for r in results) else 1


def cmd_send(args: argparse.Namespace) -> int:
    cmd = [
        NORTH_CODE_BIN,
        "thread",
        "send",
        "--wait",
        "--json",
        args.thread_id,
        args.message,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout.strip())
    if proc.stderr:
        print(proc.stderr.strip(), file=sys.stderr)
    return proc.returncode


def cmd_diff(args: argparse.Namespace) -> int:
    cmd = [NORTH_CODE_BIN, "thread", "diff", args.thread_id]
    return subprocess.call(cmd)


def cmd_status(args: argparse.Namespace) -> int:
    cmd = [NORTH_CODE_BIN, "thread", "list", "--project", args.project, "--json"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stderr.strip(), file=sys.stderr)
        return proc.returncode
    threads = json.loads(proc.stdout)
    compact = [
        {
            "threadId": t.get("threadId"),
            "title": t.get("title"),
            "status": t.get("status"),
            "model": t.get("model"),
            "updatedAt": t.get("updatedAt"),
        }
        for t in threads[: args.limit]
    ]
    print(json.dumps(compact, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Orchestrate North Code unlimited-budget agent swarms.")
    p.add_argument("--project", default=DEFAULT_PROJECT, help="North Code project path or ID")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run a single North Code worker task")
    p_run.add_argument("--model", default="glm-fast", help="Alias (glm-fast, glm-flash, deepseek, kimi) or full slug")
    p_run.add_argument("--title", default="Swarm Worker", help="Thread title")
    p_run.add_argument("--mode", default="auto-accept-edits", choices=["approval-required", "auto-accept-edits", "auto", "full-access"])
    p_run.add_argument("--worktree", help="Git ref to create a worktree from (e.g., HEAD)")
    p_run.add_argument("--branch", help="Branch name for the new worktree")
    p_run.add_argument("--output-schema", help="Path to JSON Schema file for structured output")
    p_run.add_argument("--variant", help="Optional model reasoning variant")
    p_run.add_argument("--prompt", help="Task prompt string")
    p_run.add_argument("--prompt-file", help="Path to file containing task prompt")
    p_run.set_defaults(func=cmd_run)

    p_fan = sub.add_parser("fanout", help="Run multiple North Code workers concurrently from a JSON manifest")
    p_fan.add_argument("--manifest", required=True, help="Path to JSON array of worker task specs")
    p_fan.add_argument("--out", help="Optional path to save full JSON results")
    p_fan.add_argument("--max-workers", type=int, default=4, help="Max concurrent workers")
    p_fan.set_defaults(func=cmd_fanout)

    p_send = sub.add_parser("send", help="Send a follow-up message to an existing worker thread")
    p_send.add_argument("thread_id", help="North Code threadId")
    p_send.add_argument("message", help="Follow-up instruction")
    p_send.set_defaults(func=cmd_send)

    p_diff = sub.add_parser("diff", help="Print unified diff produced by a worker thread")
    p_diff.add_argument("thread_id", help="North Code threadId")
    p_diff.set_defaults(func=cmd_diff)

    p_stat = sub.add_parser("status", help="List recent threads for this project")
    p_stat.add_argument("--limit", type=int, default=15, help="Number of threads to show")
    p_stat.set_defaults(func=cmd_status)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
