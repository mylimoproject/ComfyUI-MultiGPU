from telemetry import parse_service_log, parse_state_lines


def test_parse_state_lines_reads_prefixed_json():
    text = (
        "[INFO] Device: cuda:0 NVIDIA GeForce RTX 5060 Ti : cudaMallocAsync\n"
        'MGPU_STATE {"event": "startup", "allocator": "cudaMallocAsync", "aimdo": "all_ready", '
        '"dlpack_mode": "device-aligned", "distorch": {"patched": true}, "code": {"rev": "abc123", "dirty": false}}\n'
        'MGPU_STATE {"event": "distorch_load", "bytes": 1024, "allocation": "#cuda:1;8.0;cuda:0", "resident": {"cuda:0": 512, "cuda:1": 1024}, "noop_count": 0}\n'
    )
    states = parse_state_lines(text)
    assert [s["event"] for s in states] == ["startup", "distorch_load"]
    service = parse_service_log(text)
    assert service["status"] == "ok"
    assert service["allocator"] == "cudaMallocAsync"
    assert service["aimdo"] == "all_ready"
    assert service["dlpack_mode"] == "device-aligned"
    assert service["code"]["rev"] == "abc123"
    assert service["distorch_last"]["bytes"] == 1024
    assert service["distorch_last"]["resident"]["cuda:1"] == 1024
    assert service["noop_count"] == 0


def test_legacy_log_is_stale_not_ok():
    text = "[MultiGPU] Applied comfy_kitchen CUDA DLPack device guard patch (P2P-aware)\n"
    service = parse_service_log(text)
    assert service["status"] == "stale_or_legacy"
    assert service["dlpack_mode"] == "legacy-p2p-aware"
    assert "noop_count" not in service


def test_missing_log_is_unavailable_and_counters_are_none():
    service = parse_service_log(None)
    assert service["status"] == "unavailable"
    assert service["state_events"] == 0
    assert "noop_count" not in service


def test_parse_service_log_uses_the_last_startup_in_an_appended_log():
    text = (
        'MGPU_STATE {"event": "startup", "pid": 111, "allocator": "native"}\n'
        'MGPU_STATE {"event": "startup", "pid": 222, "allocator": "cudaMallocAsync"}\n'
    )
    service = parse_service_log(text)
    assert service["pid"] == 222
    assert service["allocator"] == "cudaMallocAsync"


def test_text_fallback_reads_allocator_and_dlpack_mode():
    text = (
        "[INFO] Device: cuda:1 NVIDIA GeForce RTX 5060 Ti : cudaMallocAsync\n"
        "[MultiGPU] DLPack mode: device-aligned\n"
    )
    service = parse_service_log(text)
    assert service["status"] == "stale_or_legacy"
    assert service["allocator"] == "cudaMallocAsync"
    assert service["dlpack_mode"] == "device-aligned"
