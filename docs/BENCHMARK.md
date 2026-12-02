# Benchmark plan (Jose-run)

The v3.0 release does not claim a throughput number. The benchmark is a controlled
comparison of the archived upstream (`37a73fe`) against v3.0 on the same host and
graph. Agents prepare the harness; a Jose-run GPU session executes it.

## Separation of concerns

- **Harness checkout:** an immutable `ci/bench/` working copy outside the service
  checkout. It must exist before the baseline run; it is not added by the
  candidate release.
- **Baseline service:** a ComfyUI checkout with MultiGPU at `37a73fe`.
- **Candidate service:** the same ComfyUI checkout with MultiGPU at the v3.0 tag.
- The harness sends workflows over the ComfyUI HTTP API and records each
  `prompt_id`, queue time and `/history` duration; it does not read model files.

## What to record per prompt

- `prompt_id`, workflow hash, seed, model filename and hash, GPU identities.
- The **running service's** code revision from `GET /multigpu/status`
  (`code.rev`, captured at startup), not a fresh disk lookup. `--expect-rev`
  is normalized with `git rev-parse --verify`; a short SHA is accepted. For the
  uninstrumented baseline at `37a73fe`, pass `--allow-disk-rev` only with a
  recorded restart receipt; otherwise the preflight fails closed.
- Service flags from `/system_stats` (`system.argv`), MultiGPU tag, torch/CUDA
  versions, and the active ComfyUI log path.
- From the service log: the latest `MGPU_STATE` startup and load events
  (`allocator`, `aimdo`, `dlpack_mode`, `distorch.bytes`, `distorch.resident`,
  `noop_count`). A client process cannot read these counters; the log is the
  handoff.
- Wall time and, where ComfyUI exposes it, a service-side duration. ComfyUI
  0.41's `execution_success` history payload carries only the `prompt_id`, so
  the harness labels `timing_source: wall` unless timestamps are present.
  Missing metrics are `null` with a reason, never zero.

## Rules

- A run counts only when `/history` reports `status_str: success`,
  `completed: true`, and an `execution_success` event. An error or
  `execution_interrupted` entry is a failure even when it carries timing or
  allocation data. `--required-node` and `--output-node` are mandatory; the
  sampler must be upstream of the output, and a sampler served from
  `execution_cached` fails the run. Cached upstream loaders are recorded but do
  not exclude an executed sampler from timing.
- `--runs N` must produce N timed rows; a warm-cache loader is allowed, a cached
  sampler is not. `proven` is false if `timed < N`.
- Each run has a hard timeout; a timeout is a failure, not a slow success.
- A cached queue submission is not a new generation. Each measured prompt must
  produce a new output with a new `prompt_id`; warm-cache runs are labelled.
- Residency evidence is the latest `distorch_load` event's `resident` map (bytes
  by device) **from the same pid** as the preflight status route. A later
  startup or a load from another pid invalidates the evidence; a warm cache is
  valid when its sampler executed and the same process logged the load.
  `--require-residency` and `--donor-device` enforce that without demanding a
  fresh loader event.
- Missing telemetry or a missing service revision fails the run closed.
- The baseline cannot use a harness path added by the candidate. If the baseline
  service lacks `MGPU_STATE`, record `service.status: stale_or_legacy` and use
  `/history` timing only; do not substitute zero counters.
- Do not change BIOS, power limits, PCIe generation or driver settings in this
  comparison.

## Graph inputs and X10

No model graph is shipped in `ci/bench/`. The operator supplies the baseline,
candidate and F4 graphs and records their SHA-256, sampler node id and output
node id in `docs/acceptance/rog-<date>.md`; the harness rejects a sampler that
does not feed the output. Model paths and node ids are environment-specific, so
a fabricated fixture is worse than no fixture.

The v3.0 harness reports total wall or service duration, completion/failure and
achieved residency. It does not report s/it or peak per-GPU VRAM, and v3.0 does
not claim a throughput speedup or the original X10 s/it/VRAM tolerance. Those
metrics need instrumentation that is not shipped; a later ROG benchmark may add
them.

## R0 restart receipt

The baseline service has no `/multigpu/status` route, so `--allow-disk-rev` is
allowed only for R0 and only with a receipt:

```bash
git -C "$SVC" reflog -1 --date=iso
ps -o pid=,lstart= -p "$(pgrep -f 'main.py')"
```

Record both in `docs/acceptance/rog-<date>.md`. The process start must be after
the reflog entry; otherwise the checkout may not be the running code and R0 is
invalid. Every candidate run must use `code_source: status_route`; a candidate
report with `code_source: disk` is not evidence.

## Suggested matrix

1. Wan 2.2 A14B FP8/GGUF, one 5 s take, DisTorch2 donor `cpu`.
2. LTX 2.5, one 5 s take, device `cuda:1` if the graph supports it.
3. MiniMax H3 GGUF, one 5 s take, static split across both cards.
4. Optional: two independent workers vs one DisTorch worker, same graph and
   seed, for throughput only.

Report the median of three runs per cell, the OOM/abort count, and the
`noop_count`. A faster baseline with a crash is not a pass.