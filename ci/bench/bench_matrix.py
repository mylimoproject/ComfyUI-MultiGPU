#!/usr/bin/env python3
"""Benchmark Matrix — a read-only ComfyUI client for the MultiGPU comparison.

The harness lives outside the service checkout. It records the service revision
from the live /multigpu/status route (or an explicitly allowed disk lookup for
the uninstrumented baseline), the active flags, the GPU names, each prompt's
history and the MGPU_STATE telemetry window. It never writes models, installs
anything, or changes the service.

Usage:
  python bench_matrix.py --workflow wf.json --runs 3 --timeout-s 900 \
    --service-dir ~/ComfyUI --expect-rev 37a73fe --allow-disk-rev \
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
    from telemetry import parse_state_lines
except Exception:  # the harness is usable from a standalone copy
    parse_state_lines = None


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
    """Extract completion, interruption, cache and service-side timing from one /history entry."""
    status = entry.get("status", {}) if isinstance(entry, dict) else {}
    messages = status.get("messages", []) or []
    status_str = status.get("status_str")
    cached_nodes = []
    interrupted = status_str in ("error", "interrupted")
    success_event = False
    start = None
    end = None
    for message in messages:
        if not isinstance(message, (list, tuple)) or len(message) < 2:
            continue
        name, payload = message[0], message[1]
        if name == "execution_cached":
            cached_nodes = payload.get("nodes", []) or []
        elif name == "execution_interrupted":
            interrupted = True
        elif name == "execution_success":
            success_event = True
            if payload.get("timestamp") is not None:
                end = payload.get("timestamp")
        elif name == "execution_start":
            start = payload.get("timestamp")
    duration = (end - start) / 1000.0 if start is not None and end is not None else None
    completed = status_str == "success" and success_event and not interrupted
    return {
        "completed": completed,
        "interrupted": interrupted,
        "success_event": success_event,
        "status_str": status_str,
        "cached_nodes": cached_nodes,
        "cached": bool(cached_nodes),
        "duration_s": duration,
    }


def required_node_cached(parsed, node):
    """True when the workflow's required sampler node was served from cache."""
    return bool(node) and node in parsed.get("cached_nodes", [])


def summarize(runs):
    """Median of completed, uncached runs; every exclusion is counted, never hidden."""
    timed = [
        r["duration_s"]
        for r in runs
        if r.get("duration_s") is not None
        and r.get("completed")
        and not r.get("cached")
        and not r.get("hang")
        and not r.get("failed")
        and not r.get("interrupted")
    ]
    return {
        "runs": len(runs),
        "timed": len(timed),
        "cached": sum(1 for r in runs if r.get("cached")),
        "failed": sum(
            1
            for r in runs
            if r.get("failed") or r.get("interrupted") or (not r.get("completed") and not r.get("hang"))
        ),
        "hangs": sum(1 for r in runs if r.get("hang")),
        "median_duration_s": statistics.median(timed) if timed else None,
    }


def telemetry_delta(log_path, before):
    if not log_path:
        return {"status": "unavailable", "reason": "no log given", "latest_load": None}
    path = Path(log_path)
    if not path.is_file():
        return {"status": "unavailable", "reason": "log not found", "log_path": str(path), "latest_load": None}
    text = path.read_text(encoding="utf-8", errors="replace")
    states = parse_state_lines(text) if parse_state_lines else []
    loads = [s for s in states if s.get("event") == "distorch_load"]
    return {
        "status": "ok" if states else "stale_or_legacy",
        "new_state_events": len(states) - before,
        "latest": states[-1] if states else None,
        "latest_load": loads[-1] if loads else None,
    }


def service_code_rev(args):
    """Return (revision, source, dirty) from the running service, never a silent disk default."""
    if args.comfy_url:
        try:
            _, status = http_json("GET", f"{args.comfy_url.rstrip('/')}/multigpu/status", timeout=5)
            code = status.get("code", {}) if isinstance(status, dict) else {}
            return code.get("rev"), "status_route", code.get("dirty")
        except Exception:
            pass
    if args.service_dir and args.allow_disk_rev:
        try:
            rev = resolve_rev(args.service_dir, "HEAD")
            dirty = bool(
                subprocess.check_output(
                    ["git", "-C", str(args.service_dir), "status", "--porcelain"], text=True
                ).strip()
            )
            return rev, "disk", dirty
        except Exception:
            return None, "unavailable", None
    return None, "unavailable", None


def preflight(args):
    status, stats = http_json("GET", f"{args.base_url}/system_stats")
    service = {
        "base_url": args.base_url,
        "system_stats_status": status,
        "comfyui": stats.get("system", {}) if isinstance(stats, dict) else {},
        "devices": stats.get("devices", []) if isinstance(stats, dict) else [],
    }
    actual, source, dirty = service_code_rev(args)
    service["code_rev"] = actual
    service["code_source"] = source
    service["code_dirty"] = dirty
    if args.expect_rev:
        if actual is None:
            raise SystemExit(
                "service code identity unavailable: start a v3 service with /multigpu/status "
                "or pass --allow-disk-rev for an independently restarted baseline receipt"
            )
        if dirty:
            raise SystemExit("service code is dirty; restart from a clean checkout before accepting a run")
        expected = resolve_rev(args.service_dir, args.expect_rev) if args.service_dir else args.expect_rev
        if actual != expected:
            raise SystemExit(f"revision mismatch: expected {expected}, found {actual} ({source})")
        service["expected_rev"] = expected
    return service


def run_one(args, workflow):
    started = time.monotonic()
    status, response = http_json("POST", f"{args.base_url}/prompt", {"prompt": workflow, "client_id": args.client_id})
    if status not in (200, 201) or not isinstance(response, dict) or "prompt_id" not in response:
        raise RuntimeError(f"prompt submit failed: status={status} body={response!r}")
    prompt_id = response["prompt_id"]
    deadline = started + args.timeout_s
    while time.monotonic() < deadline:
        try:
            _, history = http_json("GET", f"{args.base_url}/history/{prompt_id}")
            last = history.get(prompt_id) if isinstance(history, dict) else None
            if last is not None:
                parsed = parse_history(last)
                parsed["prompt_id"] = prompt_id
                parsed["wall_s"] = round(time.monotonic() - started, 3)
                if parsed["duration_s"] is None:
                    parsed["duration_s"] = parsed["wall_s"]
                    parsed["timing_source"] = "wall"
                else:
                    parsed["timing_source"] = "service"
                if not parsed["completed"]:
                    parsed["failed"] = True
                    parsed["error"] = parsed.get("status_str") or "not_completed"
                if required_node_cached(parsed, args.required_node):
                    parsed["cached_sampler"] = True
                    parsed["failed"] = True
                    parsed["completed"] = False
                return parsed
        except urllib.error.HTTPError:
            pass
        time.sleep(0.5)
    try:
        http_json("POST", f"{args.base_url}/interrupt", {})
    except Exception:
        pass
    return {
        "prompt_id": prompt_id,
        "hang": True,
        "cached": False,
        "completed": False,
        "failed": False,
        "duration_s": None,
        "wall_s": round(time.monotonic() - started, 3),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run one ComfyUI workflow N times and record timing and telemetry")
    parser.add_argument("--base-url", default="http://127.0.0.1:8188")
    parser.add_argument("--comfy-url", help="URL for the live /multigpu/status route (defaults to --base-url)")
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--timeout-s", type=int, required=True)
    parser.add_argument("--service-dir")
    parser.add_argument("--expect-rev")
    parser.add_argument("--allow-disk-rev", action="store_true", help="baseline only: trust the restarted checkout HEAD")
    parser.add_argument("--required-node", help="sampler node id that must not be served from cache")
    parser.add_argument("--log")
    parser.add_argument("--out", default="bench-report.json")
    parser.add_argument("--client-id", default="mgpu-bench")
    parser.add_argument("--require-telemetry", action="store_true")
    parser.add_argument("--require-residency", action="store_true")
    parser.add_argument("--donor-device", help="e.g. cuda:1 or cpu; requires positive resident bytes there")
    args = parser.parse_args(argv)
    if args.comfy_url is None:
        args.comfy_url = args.base_url

    workflow = json.loads(Path(args.workflow).read_text(encoding="utf-8"))
    before_states = 0
    if args.log and Path(args.log).is_file():
        before_states = len(parse_state_lines(Path(args.log).read_text(encoding="utf-8", errors="replace")))

    report = {"preflight": preflight(args), "runs": []}
    for _ in range(args.runs):
        report["runs"].append(run_one(args, workflow))
    report["telemetry"] = telemetry_delta(args.log, before_states)
    report["summary"] = summarize(report["runs"])
    report["proven"] = (
        report["summary"]["hangs"] == 0
        and report["summary"]["failed"] == 0
        and report["summary"]["timed"] > 0
    )
    if args.require_telemetry and report["telemetry"]["status"] != "ok":
        report["proven"] = False
        report["telemetry_failure"] = "required telemetry missing or stale"
    if args.require_residency:
        latest = report["telemetry"].get("latest_load")
        resident = latest.get("resident", {}) if isinstance(latest, dict) else {}
        keys = [args.donor_device] if args.donor_device else [k for k in resident if k != "cuda:0"]
        if not latest or not any(resident.get(k, 0) > 0 for k in keys):
            report["proven"] = False
            report["residency_failure"] = f"no positive resident bytes for {keys or 'a donor device'} in the latest load"
    Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], sort_keys=True))
    if not report["proven"]:
        return 3 if report["summary"]["hangs"] else 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
