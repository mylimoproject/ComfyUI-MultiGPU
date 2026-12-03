# Consensus review input — round-3 fix closure, round two

Date: 2026-12-02
Scope: verify that the five round-3 BLOCKING findings and the one remaining gap
found by the first closure review are closed at tag v3.0.2 (commit c5ad8a7).
This is a closure audit, not a plan review. Do not re-review the plan or add
scope.

The first closure review at commit 38168d3 marked items 1, 2, 4 and 5 CLOSED
and item 3 OPEN: `upstream_nodes` treated any scalar string equal to a node id
as an edge, so a `filename_prefix` value could fake a path from the output to a
disconnected seed node. That defect is item 6 below and is fixed in v3.0.2.

## Findings and evidence

### 1. Residency loop five-tuple unpack

`residency.py` defines `compute_resident(loading, unpack)`, which normalizes each
item through the adapter; `distorch_2.py` calls it with `unpack_load_item`.
Executed by `test_five_tuple_load_items_are_unpacked_and_summed_by_device` and
`test_legacy_four_tuple_load_items_still_work`. Deselected in the first review
only because the files were copied; both run in the full suite at v3.0.2.

### 2. Warm-cache timing

`ci/bench/bench_matrix.py` filters `summarize` on `cached_sampler`, not `cached`,
and sets `cached_sampler` only when the required node is cached. Executed by
`test_summarize_counts_warm_cache_when_the_sampler_executed` and
`test_required_node_cached_detects_the_sampler_cache_hit`. Tag `bench-harness-v3`
resolves to 619ee7f with the same harness code.

### 3. Completion flag and required-node proof

`completed` requires `status.get("completed") is True` alongside the success
event; `--output-node` is mandatory. The required-node traversal defect is item
6. Executed by `test_completed_false_in_history_is_not_completed`,
`test_required_node_must_be_upstream_of_an_output` and
`test_required_node_validation_fails_before_submission`.

### 4. Residency lifetime across a restart

Load events carry `pid` and `model`; `telemetry_delta` rejects a later startup
and any load from another PID. Executed by
`test_residency_from_a_previous_process_is_rejected` and
`test_load_event_from_another_pid_is_rejected`.

### 5. Executable benchmark graph

`ci/bench/workflows/ltx25_t2v_single.json` and
`ci/bench/workflows/ltx25_t2v_distorch2.json` are fixed graphs with one seed
node (12) feeding both samplers (15 and 26) and one output (20). Executed by
`test_shipped_ltx_workflows_are_valid_benchmark_contracts`. Both graphs ran on
the ROG at 768 by 1280 and 97 frames: the single-device graph took 90 seconds
and the DisTorch2 graph 100 seconds. The docs now state the true output size,
and the X10 s/it and peak-VRAM claims remain withdrawn.

### 6. Required-node string collision (found by the first closure review)

Fix: `upstream_nodes` now follows only a two-element `[node_id, output_index]`
pair where the first element is a string and the second an integer. A scalar
string that equals a node id is data and is ignored. Executed by
`test_required_node_ignores_scalar_strings_that_collide_with_node_ids` and
`test_shipped_graph_rejects_a_disconnected_seed_node_with_a_string_collision`;
the second injects node 99 into the shipped graph, sets the output's
`filename_prefix` to the string 99, and asserts that node 99 is rejected while
node 12 still validates.

## Verification evidence

- Full suite on jarvis-rog-x570 at tag v3.0.2: 50 passed via `tests/run_tests.py`.
- Bench module alone in the scratch layout: 17 passed, including both collision
  regressions.
- Continuous integration runs 47007759082, 47007758406 and 47007747021 were
  dispatched for commit c5ad8a7 with the lint, unit 3.10, unit 3.12 and ComfyUI
  import-smoke jobs.
- Tag v3.0.2 is an annotated tag whose commit is c5ad8a7; tag v3.0.1 resolves to
  38168d3 and tag v3.0.0 to 1b411f8. All are on the remote.
- The ROG custom node is on tag v3.0.2 and its suite passes there.

## Verdict format

Return exactly:

```
Decision: PASS | PASS-WITH-NOTES | BLOCK
Verdict: <two sentences at most>
Findings:
- [BLOCKING|NON-BLOCKING] <finding number> — CLOSED or OPEN — <evidence>
- ...
```

Rules: a BLOCKING finding must show one of the six items is still open or that a
fix creates a new failure. Do not re-litigate the plan, invent scope, or ask for
new metrics. Do not edit files, install, deploy, restart a service or run a
take.

## Source pin (bridge integrity — do not edit)

Bridge expected branch: v3-dev
Bridge expected HEAD: c5ad8a7e0fe0ec42f86df9c256474888b664ae00
Bridge expected fingerprint: 822ba347aebf5dd2590674b16161d7d42a3075daad9894749fa181188ddf125a
Bridge named sources SHA256: e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855