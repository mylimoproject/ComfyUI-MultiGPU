#!/usr/bin/env python3
"""Report MultiGPU, CUDA and ComfyUI state without changing anything.

Standalone values come from this process (torch, device list, P2P matrix,
package versions). Service values come from the running ComfyUI log written by
the fork's ``MGPU_STATE`` telemetry; a different process cannot see the
service's allocator or process-local counters, so those are reported as
``unavailable``/``stale_or_legacy`` instead of a misleading default.
"""

import argparse
import importlib.metadata
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from p2p_registry import p2p_registry  # noqa: E402
from telemetry import parse_service_log  # noqa: E402


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def allocator_backend():
    try:
        return torch.cuda.get_allocator_backend()
    except Exception:
        return "unknown"


def standalone_report():
    available = bool(torch.cuda.is_available())
    count = torch.cuda.device_count() if available else 0
    devices = []
    for index in range(count):
        props = torch.cuda.get_device_properties(index)
        devices.append({"index": index, "name": props.name, "total_mib": round(props.total_memory / (1024 * 1024))})
    matrix = [[p2p_registry.can_access_peer(i, j) for j in range(count)] for i in range(count)]
    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": available,
        "devices": devices,
        "p2p": matrix,
        "allocator": allocator_backend(),
        "comfy_kitchen": package_version("comfy-kitchen"),
        "comfy_aimdo": package_version("comfy-aimdo"),
    }


def service_report(path):
    if path is None:
        return {"status": "unavailable", "reason": "no --log and no COMFYUI_LOG/comfyui.log", "log_path": None}
    log_path = Path(path)
    if not log_path.is_file():
        return {"status": "unavailable", "reason": "log not found", "log_path": str(log_path)}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    report = parse_service_log(text)
    report["log_path"] = str(log_path)
    return report


def service_from_url(base_url):
    """Read the live /multigpu/status route; never initialize or change the service."""
    url = base_url.rstrip("/") + "/multigpu/status"
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            body = json.loads(response.read())
        body["status"] = "ok"
        body["source"] = "status_route"
        body["url"] = url
        return body
    except Exception as exc:
        return {"status": "unavailable", "reason": str(exc), "source": "status_route", "url": url}


def default_log_path():
    return os.environ.get("COMFYUI_LOG") or ("comfyui.log" if Path("comfyui.log").is_file() else None)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Report MultiGPU / CUDA / ComfyUI state (read-only)")
    parser.add_argument("--log", help="ComfyUI log path (default: COMFYUI_LOG or ./comfyui.log)")
    parser.add_argument("--comfy-url", help="read the live /multigpu/status route instead of parsing a log")
    parser.add_argument("--json", action="store_true", help="print JSON")
    args = parser.parse_args(argv)

    service = service_from_url(args.comfy_url) if args.comfy_url else service_report(args.log or default_log_path())
    report = {"standalone": standalone_report(), "service": service}
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    standalone = report["standalone"]
    print("MultiGPU doctor")
    print(f"  torch: {standalone['torch']}  CUDA: {standalone['cuda']}  available: {standalone['cuda_available']}")
    for device in standalone["devices"]:
        print(f"  cuda:{device['index']}: {device['name']}  {device['total_mib']} MiB")
    print(f"  standalone allocator: {standalone['allocator']}  (the service may differ)")
    print(f"  p2p matrix: {standalone['p2p']}")
    print(f"  comfy_kitchen: {standalone['comfy_kitchen']}  comfy_aimdo: {standalone['comfy_aimdo']}")
    service = report["service"]
    print(f"  service: {service.get('status')}  log: {service.get('log_path')}")
    for key in ("allocator", "dynamic_vram", "aimdo", "dlpack_mode", "noop_count"):
        if key in service:
            print(f"    {key}: {service[key]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
