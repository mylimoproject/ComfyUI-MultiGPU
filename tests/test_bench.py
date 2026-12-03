import subprocess

import pytest

from ci.bench.bench_matrix import (
    parse_history,
    required_node_cached,
    resolve_rev,
    set_seed,
    summarize,
    telemetry_delta,
    validate_required_node,
)


def _history(messages, status_str="success"):
    return {"status": {"status_str": status_str, "completed": True, "messages": messages}}


def test_parse_history_cached_and_service_duration():
    entry = _history([
        ["execution_start", {"timestamp": 1000}],
        ["execution_cached", {"nodes": ["1", "2"]}],
        ["execution_success", {"timestamp": 2500}],
    ])
    parsed = parse_history(entry)
    assert parsed["completed"] is True
    assert parsed["cached"] is True
    assert parsed["cached_nodes"] == ["1", "2"]
    assert parsed["duration_s"] == 1.5


def test_parse_history_without_timestamps_leaves_duration_for_the_wall_clock():
    entry = _history([["execution_start", {}], ["execution_success", {"prompt_id": "p1"}]])
    parsed = parse_history(entry)
    assert parsed["completed"] is True
    assert parsed["duration_s"] is None


def test_interrupted_history_with_valid_timing_is_not_completed():
    entry = _history(
        [
            ["execution_start", {"timestamp": 1000}],
            ["execution_interrupted", {}],
            ["execution_success", {"timestamp": 2500}],
        ],
        status_str="error",
    )
    parsed = parse_history(entry)
    assert parsed["completed"] is False
    assert parsed["interrupted"] is True
    assert parsed["success_event"] is True
    assert parsed["duration_s"] == 1.5
    assert summarize([parsed])["timed"] == 0
    assert summarize([parsed])["failed"] == 1


def test_required_node_cached_detects_the_sampler_cache_hit():
    parsed = {"cached_nodes": ["10", "20"]}
    assert required_node_cached(parsed, "10") is True
    assert required_node_cached(parsed, "30") is False
    assert required_node_cached(parsed, None) is False


def test_set_seed_deep_copies_and_changes_one_node():
    workflow = {"3": {"inputs": {"seed": 1, "other": [1]}}}
    out = set_seed(workflow, "3", 99)
    assert out["3"]["inputs"]["seed"] == 99
    assert workflow["3"]["inputs"]["seed"] == 1
    assert out["3"]["inputs"]["other"] is not workflow["3"]["inputs"]["other"]


def test_required_node_must_be_upstream_of_an_output():
    workflow = {
        "1": {"inputs": {}},
        "3": {"inputs": {"seed": 1, "model": ["1", 0]}},
        "9": {"inputs": {"samples": ["3", 0]}},
    }
    validate_required_node(workflow, "3", "9")
    with pytest.raises(SystemExit):
        validate_required_node(workflow, "3", "1")
    with pytest.raises(SystemExit):
        validate_required_node(workflow, "3", "8")
    with pytest.raises(SystemExit):
        validate_required_node(workflow, "2", "9")


def test_required_node_validation_fails_before_submission():
    with pytest.raises(SystemExit):
        validate_required_node({}, "3")
    with pytest.raises(SystemExit):
        validate_required_node({"3": {"inputs": {}}}, "3")
    validate_required_node({"3": {"inputs": {"noise_seed": 0}}}, "3")


def test_required_node_ignores_scalar_strings_that_collide_with_node_ids():
    workflow = {
        "12": {"inputs": {"noise_seed": 1}},
        "15": {"inputs": {"noise": ["12", 0]}},
        "19": {"inputs": {"images": ["15", 0]}},
        "20": {"inputs": {"video": ["19", 0], "filename_prefix": "99"}},
        "99": {"inputs": {"noise_seed": 2}},
    }
    validate_required_node(workflow, "12", "20")
    with pytest.raises(SystemExit):
        validate_required_node(workflow, "99", "20")


def test_shipped_graph_rejects_a_disconnected_seed_node_with_a_string_collision():
    from pathlib import Path
    import json

    root = Path(__file__).resolve().parents[1] / "ci" / "bench" / "workflows"
    workflow = json.loads((root / "ltx25_t2v_single.json").read_text(encoding="utf-8"))
    workflow["99"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": 42}}
    workflow["20"]["inputs"]["filename_prefix"] = "99"
    with pytest.raises(SystemExit):
        validate_required_node(workflow, "99", "20")
    validate_required_node(workflow, "12", "20")


def test_summarize_counts_warm_cache_when_the_sampler_executed():
    runs = [
        {"duration_s": 2.0, "cached": False, "hang": False, "completed": True},
        {"duration_s": 4.0, "cached": False, "hang": False, "completed": True},
        {"duration_s": 1.0, "cached": True, "cached_sampler": False, "hang": False, "completed": True},
        {"duration_s": None, "cached": False, "hang": True, "completed": False},
        {"duration_s": 0.5, "cached": False, "hang": False, "completed": False, "failed": True},
        {"duration_s": 7.0, "cached": True, "cached_sampler": True, "hang": False, "completed": False, "failed": True},
    ]
    summary = summarize(runs)
    assert summary == {
        "runs": 6,
        "timed": 3,
        "cached": 2,
        "failed": 2,
        "hangs": 1,
        "median_duration_s": 2.0,
    }


def test_completed_false_in_history_is_not_completed():
    entry = _history([["execution_start", {"timestamp": 1000}], ["execution_success", {"timestamp": 2000}]])
    entry["status"]["completed"] = False
    parsed = parse_history(entry)
    assert parsed["success_event"] is True
    assert parsed["completed"] is False


def test_resolve_rev_normalizes_a_short_sha(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.check_call(["git", "init", "-q"], cwd=repo)
    subprocess.check_call(["git", "config", "user.email", "bench@example.invalid"], cwd=repo)
    subprocess.check_call(["git", "config", "user.name", "bench"], cwd=repo)
    (repo / "a.txt").write_text("a")
    subprocess.check_call(["git", "add", "a.txt"], cwd=repo)
    subprocess.check_call(["git", "commit", "-qm", "one"], cwd=repo)
    full = resolve_rev(repo, "HEAD")
    short = resolve_rev(repo, full[:7])
    assert len(full) == 40
    assert short == full


def test_telemetry_delta_reads_the_latest_load_and_residency(tmp_path):
    log = tmp_path / "comfyui.log"
    log.write_text(
        "[INFO] Device: cuda:0 NVIDIA GeForce RTX 5060 Ti : cudaMallocAsync\n"
        'MGPU_STATE {"event": "startup", "pid": 123, "allocator": "cudaMallocAsync", "code": {"rev": "abc"}}\n'
        'MGPU_STATE {"event": "distorch_load", "pid": 123, "bytes": 1024, "resident": {"cuda:0": 512, "cuda:1": 1024}, "noop_count": 0}\n'
    )
    delta = telemetry_delta(log, 1, 123)
    assert delta["status"] == "ok"
    assert delta["new_state_events"] == 1
    assert delta["latest"]["event"] == "distorch_load"
    assert delta["latest_load"]["resident"]["cuda:1"] == 1024


def test_telemetry_delta_without_a_load_has_no_residency_claim(tmp_path):
    log = tmp_path / "comfyui.log"
    log.write_text('MGPU_STATE {"event": "startup", "pid": 123, "allocator": "cudaMallocAsync"}\n')
    delta = telemetry_delta(log, 0, 123)
    assert delta["status"] == "ok"
    assert delta["latest_load"] is None


def test_residency_from_a_previous_process_is_rejected(tmp_path):
    log = tmp_path / "comfyui.log"
    log.write_text(
        'MGPU_STATE {"event": "startup", "pid": 111}\n'
        'MGPU_STATE {"event": "distorch_load", "pid": 111, "resident": {"cuda:1": 1024}}\n'
        'MGPU_STATE {"event": "startup", "pid": 222}\n'
    )
    assert telemetry_delta(log, 0, 111)["status"] == "unavailable"
    assert telemetry_delta(log, 0, 111)["latest_load"] is None
    assert telemetry_delta(log, 0, 222)["status"] == "ok"
    assert telemetry_delta(log, 0, 222)["latest_load"] is None


def test_load_event_from_another_pid_is_rejected(tmp_path):
    log = tmp_path / "comfyui.log"
    log.write_text(
        'MGPU_STATE {"event": "startup", "pid": 111}\n'
        'MGPU_STATE {"event": "distorch_load", "pid": 999, "resident": {"cuda:1": 1024}}\n'
    )
    delta = telemetry_delta(log, 0, 111)
    assert delta["status"] == "ok"
    assert delta["latest_load"] is None


def test_shipped_ltx_workflows_are_valid_benchmark_contracts():
    from pathlib import Path
    import json

    root = Path(__file__).resolve().parents[1] / "ci" / "bench" / "workflows"
    expected_loader = {
        "ltx25_t2v_single.json": "UnetLoaderGGUF",
        "ltx25_t2v_distorch2.json": "UnetLoaderGGUFDisTorch2MultiGPU",
    }
    for name, loader in expected_loader.items():
        workflow = json.loads((root / name).read_text(encoding="utf-8"))
        validate_required_node(workflow, "12", "20")
        assert workflow["1"]["class_type"] == loader
        assert workflow["20"]["class_type"] == "SaveVideo"
        assert workflow["12"]["inputs"]["noise_seed"] is not None
