"""Structured MultiGPU telemetry.

The fork already supports a JSON log (``MGPU_JSON_LOG_PATH``); a dedicated
``MGPU_STATE`` line is also written to the normal ComfyUI log so that
``tools/mgpu_doctor.py`` can read the *running service's* allocator, aimdo
readiness, DLPack mode and DisTorch2 counters. A standalone probe cannot see a
different process's allocator or process-local counters; those values are
reported separately with an explicit ``unavailable``/``standalone`` label.
"""

import json
import re

STATE_PREFIX = "MGPU_STATE "


def emit(logger, event, **fields):
    """Write one machine-readable state line to the MultiGPU logger."""
    payload = {"event": event}
    payload.update(fields)
    logger.info(STATE_PREFIX + json.dumps(payload, sort_keys=True, default=str))


def parse_state_lines(text):
    """Return every decoded ``MGPU_STATE`` payload in ``text``, in order."""
    states = []
    for line in text.splitlines():
        marker = line.find(STATE_PREFIX)
        if marker < 0:
            continue
        try:
            payload = json.loads(line[marker + len(STATE_PREFIX):])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            states.append(payload)
    return states


def parse_service_log(text):
    """Summarize the running service from its ComfyUI log.

    ``status`` is ``ok`` when a ``MGPU_STATE`` startup event is present,
    ``stale_or_legacy`` when the log is from an older build (no structured
    state), and ``unavailable`` when there is no log at all. Counters that the
    log does not contain stay ``None`` rather than a misleading zero.
    """
    if text is None:
        return {"status": "unavailable", "state_events": 0, "log_lines": 0}
    states = parse_state_lines(text)
    service = {
        "status": "ok" if any(s.get("event") == "startup" for s in states) else "stale_or_legacy",
        "state_events": len(states),
        "log_lines": len(text.splitlines()),
    }
    startups = [s for s in states if s.get("event") == "startup"]
    startup = startups[-1] if startups else None
    if startup:
        for key in ("allocator", "dynamic_vram", "aimdo", "dlpack_mode", "pid", "distorch", "code"):
            service[key] = startup.get(key)
    loads = [s for s in states if s.get("event") == "distorch_load"]
    if loads:
        last = loads[-1]
        service["distorch_last"] = last
        service["last_load"] = last
        service["noop_count"] = last.get("noop_count")
    match = re.search(r"Device: (cuda:\d+).*?: (\w+)\s*$", text, re.MULTILINE)
    if match:
        service.setdefault("allocator", match.group(2))
    match = re.search(r"\[MultiGPU\] DLPack mode: ([\w-]+)", text)
    if match:
        service.setdefault("dlpack_mode", match.group(1))
    if "Applied comfy_kitchen CUDA DLPack device guard patch (P2P-aware)" in text:
        service.setdefault("dlpack_mode", "legacy-p2p-aware")
        service["status"] = "stale_or_legacy"
    return service
