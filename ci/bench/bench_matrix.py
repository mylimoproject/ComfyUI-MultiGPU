#!/usr/bin/env python3
"""Benchmark Matrix — a read-only ComfyUI client for the MultiGPU comparison.

The harness lives outside the service checkout. It records the service revision,
the active flags, the GPU names, each prompt's history and the ``MGPU_STATE``
telemetry window. It never writes models, never installs anything, and fails
closed when a required metric or a revision is missing.

Usage:
  python bench_matrix.py --workflow wf.json --runs 3 --timeout-s 900 \
    --service-dir ~/ComfyUI --expect-rev 37a73fe \
    --log ~/comfyui.log --out report.json
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
try:
    from telemetry import parse_service_log, parse_state_lines
except Exception:  # the harness is usable from a standalone copy
    parse_state_lines = None
    parse_service_log = None


def http_json(method, url, payload=None, timeout=30):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read()
        return response.status, (json.loads(body) if body else None)


def resolve_rev(service_dir, rev):
    """Normalize a short or full revision to the full SHA at the service checkout."""
    out = subprocess.check_output(["git", "-C", str(service_dir), "rev-parse", "--verify", rev], text=True)
    return out.strip()


def parse_history(entry):
    """Extract completion, cache and service-side timing from one /history entry."""
    status = entry.get("status", {}) if isinstance(entry, dict) else {}
    messages = status.get("messages", []) or []
    cached_nodes = []
    start = None
    end = None
    for message in messages:
        if not isinstance(message, (list, tuple)) or len(message) < 2:
            continue
        name, payload = message[0], message[1]
        if name == "execution_cached":
            cached_nodes = payload.get("nodes", []) or []
        elif name in ("execution_start", "execution_success"):
            stamp = payload.get("timestamp")
            if name == "execution_start":
                start = stamp
            else:
                end = stamp
    duration = (end - start) / 1000.0 if start is not None and end is not None else None
    return {
        "completed": status.get("status_str") == "success",
        "cached_nodes": cached_nodes,
        "cached": bool(cached_nodes),
        "duration_s": duration,
    }


def summarize(runs):
    """Median of non-cached, non-hang durations; counts are explicit, never zeros of convenience."""
    timed = [r["duration_s"] for r in runs if r.get("duration_s") is not None and not r.get("cached") and not r.get("hang")]
    return {
        "runs": len(runs),
        "timed": len(timed),
        "cached": sum(1 for r in runs if r.get("cached")),
        "hangs": sum(1 for r in runs if r.get("hang")),
        "median_duration_s": statistics.median(timed) if timed else None,
    }


def telemetry_delta(log_path, before):
    if not log_path:
        return {"status": "unavailable", "reason": "no log given"}
    path = Path(log_path)
    if not path.is_file():
        return {"status": "unavailable", "reason": "log not found", "log_path": str(path)}
    text = path.read_text(encoding="utf-8", errors="replace")
    states = parse_state_lines(text) if parse_state_lines else []
    return {
        "status": "ok" if states else "stale_or_legacy",
        "new_state_events": len(states) - before,
        "latest": states[-1] if states else None,
    }


def preflight(args):
    status, stats = http_json("GET", f"{args.base_url}/system_stats")
    service = {
        "base_url": args.base_url,
        "system_stats_status": status,
        "comfyui": stats.get("system", {}) if isinstance(stats, dict) else {},
        "devices": stats.get("devices", []) if isinstance(stats, dict) else [],
    }
    if args.service_dir:
        try:
            actual = resolve_rev(args.service_dir, "HEAD")
            service["rev"] = actual
            if args.expect_rev:
                expected = resolve_rev(args.service_dir, args.expect_rev)
                service["expected_rev"] = expected
                if actual != expected:
                    raise SystemExit(f"revision mismatch: expected {expected}, found {actual}")
        except SystemExit:
            raise
        except Exception as exc:
            service["rev_error"] = str(exc)
            if args.expect_rev:
                raise SystemExit(f"cannot verify the service revision: {exc}")
    elif args.expect_rev:
        raise SystemExit("--expect-rev requires --service-dir")
    return service


def run_one(args, workflow):
    started = time.monotonic()
    status, response = http_json("POST", f"{args.base_url}/prompt", {"prompt": workflow, "client_id": args.client_id})
    if status not in (200, 201) or not isinstance(response, dict) or "prompt_id" not in response:
        raise RuntimeError(f"prompt submit failed: status={status} body={response!r}")
    prompt_id = response["prompt_id"]
    deadline = started + args.timeout_s
    last = None
    while time.monotonic() < deadline:
        try:
            _, history = http_json("GET", f"{args.base_url}/history/{prompt_id}")
            last = history.get(prompt_id) if isinstance(history, dict) else None
            if last is not None:
                parsed = parse_history(last)
                parsed["prompt_id"] = prompt_id
                parsed["wall_s"] = round(time.monotonic() - started, 3)
                return parsed
        except urllib.error.HTTPError:
            pass
        time.sleep(0.5)
    try:
        http_json("POST", f"{args.base_url}/interrupt", {})
    except Exception:
        pass
    return {"prompt_id": prompt_id, "hang": True, "cached": False, "duration_s": None, "wall_s": round(time.monotonic() - started, 3)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run one ComfyUI workflow N times and record timing and telemetry")
    parser.add_argument("--base-url", default="http://127.0.0.1:8188")
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--timeout-s", type=int, required=True)
    parser.add_argument("--service-dir")
    parser.add_argument("--expect-rev")
    parser.add_argument("--log")
    parser.add_argument("--out", default="bench-report.json")
    parser.add_argument("--client-id", default="mgpu-bench")
    parser.add_argument("--require-telemetry", action="store_true")
    args = parser.parse_args(argv)

    workflow = json.loads(Path(args.workflow).read_text(encoding="utf-8"))
    before_states = 0
    if args.log and Path(args.log).is_file():
        before_states = len(parse_state_lines(Path(args.log).read_text(encoding="utf-8", errors="replace")))

    report = {"preflight": preflight(args), "runs": []}
    for _ in range(args.runs):
        report["runs"].append(run_one(args, workflow))
    report["telemetry"] = telemetry_delta(args.log, before_states)
    report["summary"] = summarize(report["runs"])
    report["proven"] = report["summary"]["hangs"] == 0 and report["summary"]["timed"] > 0
    if args.require_telemetry and report["telemetry"]["status"] != "ok":
        report["proven"] = False
        report["telemetry_failure"] = "required telemetry missing or stale"
    Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], sort_keys=True))
    if not report["proven"]:
        return 3 if report["summary"]["hangs"] else 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
