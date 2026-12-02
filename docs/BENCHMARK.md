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
- Service revision (`git rev-parse HEAD`), MultiGPU tag, torch/CUDA versions,
  ComfyUI flags (`--disable-dynamic-vram`, `--disable-pinned-memory`,
  `--reserve-vram`), and the active ComfyUI log path.
- From the service log: the latest `MGPU_STATE` startup and load events
  (`allocator`, `aimdo`, `dlpack_mode`, `distorch.bytes`, `noop_count`). A client
  process cannot read these counters; the log is the handoff.
- Wall time and, where ComfyUI exposes it, per-step time. Missing metrics are
  `null` with a reason, never zero.

## Rules

- Each run has a hard timeout; a timeout is a failure, not a slow success.
- A cached queue submission is not a new generation. Each measured prompt must
  produce a new output with a new `prompt_id`; warm-cache runs are labelled.
- Missing telemetry or a missing service revision fails the run closed.
- The baseline cannot use a harness path added by the candidate. If the baseline
  service lacks `MGPU_STATE`, record `service.status: stale_or_legacy` and use
  `/history` timing only; do not substitute zero counters.
- Do not change BIOS, power limits, PCIe generation or driver settings in this
  comparison.

## Suggested matrix

1. Wan 2.2 A14B FP8/GGUF, one 5 s take, DisTorch2 donor `cpu`.
2. LTX 2.5, one 5 s take, device `cuda:1` if the graph supports it.
3. MiniMax H3 GGUF, one 5 s take, static split across both cards.
4. Optional: two independent workers vs one DisTorch worker, same graph and
   seed, for throughput only.

Report the median of three runs per cell, the OOM/abort count, and the
`noop_count`. A faster baseline with a crash is not a pass.