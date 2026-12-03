# Consensus review input — round-3 fix closure (not a plan round)

Date: 2026-12-02
Scope: verify that the five BLOCKING findings from the round-3 GPT verdict and
the two BLOCKING findings from the round-3 Gemini verdict are fixed in the
current fork at tag v3.0.1 (commit 38168d3). This is a closure audit, not a
fourth plan review: do not re-review the plan or add new scope.

## What to verify

For each finding below, answer CLOSED or OPEN and cite the code and test you
used. A finding is CLOSED only if the cited code implements the fix and a test
executes it.

### 1. Residency loop unpacked raw five-tuples (GPT B4, Gemini blocking 1)

Finding: the residency pass destructured every raw load-list item into four
values, which raises on the five-element items ComfyUI 0.41 returns.

Fix: `residency.py` defines `compute_resident(loading, unpack)`, which calls the
existing `unpack_load_item` adapter for each item; `distorch_2.py` (line 339)
calls `compute_resident(loading, unpack_load_item)` and no longer unpacks the
raw tuple. `tests/test_residency.py` executes both shapes:
`test_five_tuple_load_items_are_unpacked_and_summed_by_device` and
`test_legacy_four_tuple_load_items_still_work`.

### 2. Warm-cache runs excluded from timing (GPT B6, Gemini blocking 2)

Finding: `parse_history` set a broad `cached` flag and `summarize` dropped every
run with any cached upstream node, so a warm loader hid an executed sampler and
the harness could not reach its timed-run counts.

Fix: `ci/bench/bench_matrix.py` records `cached_sampler` when the required node
itself is in `execution_cached`, and `summarize` filters on
`cached_sampler`, not `cached`. `test_summarize_counts_warm_cache_when_the_sampler_executed`
covers the warm-loader case. The immutable harness tag `bench-harness-v3`
points at commit 619ee7f, which contains this code.

### 3. Completion flag and required-node proof (GPT B6)

Finding: `completed` was synthesized from the status string and success event
without reading the history `completed` field, and required-node validation
accepted any seed-bearing node, even one disconnected from every output.

Fix: the parser sets `completed` only when `status.get("completed") is True`
plus the success event; `--output-node` is mandatory and
`validate_required_node` walks the graph upstream from that output and refuses a
required node that does not feed it. Executable tests:
`test_completed_false_in_history_is_not_completed`,
`test_required_node_must_be_upstream_of_an_output`,
`test_required_node_validation_fails_before_submission`.

### 4. Residency lifetime across a restart (GPT B4)

Finding: the selected telemetry window continued through later startups, and
load events carried neither PID nor model identity, so a later process could
certify an earlier one.

Fix: every load event carries `pid` and `model`; `telemetry_delta` selects only
the window of the preflight PID and rejects a later startup or a load from
another PID. Executable tests:
`test_residency_from_a_previous_process_is_rejected` and
`test_load_event_from_another_pid_is_rejected`.

### 5. No executable benchmark graph in the repo (GPT B6)

Finding: R0 named a workflow file the repository did not contain, leaving the
required output-path assertion unverifiable.

Fix: release 3.0.1 ships two fixed LTX 2.5 T2V graphs,
`ci/bench/workflows/ltx25_t2v_single.json` (baseline, `UnetLoaderGGUF`) and
`ci/bench/workflows/ltx25_t2v_distorch2.json` (candidate, compute cuda:0,
donor cuda:1, 6 GB vvram). Both are 736 by 1280, 97 frames, with one
`RandomNoise` node (node 12) feeding both samplers and one `SaveVideo` output
(node 20). `tests/test_bench.py` loads both files in CI and calls
`validate_required_node` with node 12 and node 20. Both topologies were executed
on the ROG today.

The s/it and peak-VRAM claims of X10 remain explicitly withdrawn; the shipped
harness reports wall or service duration, completion and achieved residency, and
the docs state that replacement contract. This is the reconciliation the
finding requested, not a claim of a throughput speedup.

## Evidence from this closure run

- 48 tests passed on jarvis-rog-x570 at commit 38168d3, command
  `tests/run_tests.py`, output: 48 passed.
- Tag v3.0.1 is an annotated tag whose commit is 38168d3; tag v3.0.0's commit is
  1b411f8. Both tags are on the remote.
- Continuous integration run 47006516146 was dispatched for commit 38168d3 with
  the lint, unit 3.10, unit 3.12 and ComfyUI import-smoke jobs.
- The ROG's installed custom node is on tag v3.0.1, and the live engine reports
  the fork code revision.

## Verdict format

Return exactly:

```
Decision: PASS | PASS-WITH-NOTES | BLOCK
Verdict: <two sentences at most>
Findings:
- [BLOCKING|NON-BLOCKING] <finding number> — CLOSED or OPEN — <evidence>
- ...
```

Rules: a BLOCKING finding must show one of the five items is still open or that
a fix creates a new failure. Do not re-litigate the plan, invent scope, or ask
for new metrics. Do not edit files, install, deploy, restart a service or run a
take.

## Source pin (bridge integrity — do not edit)

Bridge expected branch: v3-dev
Bridge expected HEAD: 38168d39371f0ddd1be966691eb6c695d4426bfa
Bridge expected fingerprint: b64d0287addb1dc7ac0bba1549e34cc44697b332b643d09d02f2e46c92bce9b2
Bridge named sources SHA256: e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855