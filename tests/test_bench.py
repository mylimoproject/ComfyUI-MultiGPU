import subprocess

from ci.bench.bench_matrix import parse_history, resolve_rev, summarize, telemetry_delta


def _history(messages):
    return {"status": {"status_str": "success", "messages": messages}}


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


def test_summarize_excludes_cached_and_hangs():
    runs = [
        {"duration_s": 2.0, "cached": False, "hang": False},
        {"duration_s": 4.0, "cached": False, "hang": False},
        {"duration_s": 1.0, "cached": True, "hang": False},
        {"duration_s": None, "cached": False, "hang": True},
    ]
    summary = summarize(runs)
    assert summary == {"runs": 4, "timed": 2, "cached": 1, "hangs": 1, "median_duration_s": 3.0}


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


def test_telemetry_delta_reads_only_state_lines(tmp_path):
    log = tmp_path / "comfyui.log"
    log.write_text(
        "[INFO] Device: cuda:0 NVIDIA GeForce RTX 5060 Ti : cudaMallocAsync\n"
        'MGPU_STATE {"event": "startup", "allocator": "cudaMallocAsync"}\n'
        'MGPU_STATE {"event": "distorch_load", "bytes": 1024, "noop_count": 0}\n'
    )
    delta = telemetry_delta(log, 1)
    assert delta["status"] == "ok"
    assert delta["new_state_events"] == 1
    assert delta["latest"]["event"] == "distorch_load"


def test_telemetry_delta_missing_log_is_unavailable(tmp_path):
    delta = telemetry_delta(tmp_path / "missing.log", 0)
    assert delta["status"] == "unavailable"
    assert "new_state_events" not in delta
