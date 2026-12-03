# Benchmark Matrix

A read-only ComfyUI client for the MultiGPU v3 comparison. The harness lives
outside the service checkout and records:

- the running service's code revision from `/multigpu/status` (`code.rev`,
  captured at startup) or, for the uninstrumented baseline only, an explicitly
  allowed restarted checkout HEAD;
- each prompt's `prompt_id`, `/history` success/interruption/completion,
  `execution_cached` nodes and service-side start/success timestamps;
- the `MGPU_STATE` telemetry window and the latest `distorch_load` event with
  its achieved per-device `resident` bytes.

It never installs, downloads, changes models or writes inside the service.
Missing telemetry is reported as `unavailable`/`stale_or_legacy`; it is never
substituted with a zero.

## Usage

```bash
python ci/bench/bench_matrix.py \
  --workflow /path/to/wf.json \
  --runs 3 \
  --timeout-s 900 \
  --service-dir ~/ComfyUI/custom_nodes/ComfyUI-MultiGPU \
  --expect-rev 37a73fe \
  --allow-disk-rev \
  --required-node <sampler node id> \
  --output-node <output node id> \
  --log ~/comfyui.log \
  --out baseline.json
```

Two LTX 2.5 graphs ship with the harness and need no path editing:

```bash
python ci/bench/bench_matrix.py \
  --workflow ci/bench/workflows/ltx25_t2v_single.json \
  --required-node 12 --output-node 20 \
  --runs 3 --timeout-s 900 --out baseline.json

python ci/bench/bench_matrix.py \
  --workflow ci/bench/workflows/ltx25_t2v_distorch2.json \
  --required-node 12 --output-node 20 \
  --require-residency --donor-device cuda:1 \
  --runs 3 --timeout-s 900 --out candidate.json
```

Both render 768×1280, 97 frames with audio. Node `12` is the single seed node
feeding both samplers and node `20` is the `SaveVideo` output;
`tests/test_bench.py` asserts that contract in CI.

`--expect-rev` is normalized with `git rev-parse --verify`; a short SHA is
accepted. `--required-node` is mandatory: it must name a sampler node with a
`seed` or `noise_seed` input, and `--output-node` must name an output reachable
downstream from it. The harness walks the graph and refuses a seed-bearing node
that does not feed the output. Each run submits a distinct seed. The candidate uses `/multigpu/status`; the baseline at `37a73fe` has
no route, so `--allow-disk-rev` is required and the report records
`code_source: disk`. Pair it with a recorded restart receipt.

The baseline service (upstream at `37a73fe`) does not contain this harness. Run
the harness from a separate `~/mgpu-bench` checkout (tag `bench-harness-v4`),
so the candidate path never supplies the baseline tool. `bench-harness-v4`
contains both shipped workflow graphs and the v3.0.2 required-node fix; the
older `bench-harness-v3` does not.

## Exit codes

- `0`: every run completed, at least one uncached timed run, no hang, no failed
  or interrupted run, and any required telemetry/residency is present.
- `3`: a hang or timeout (the harness sends `/interrupt`).
- `4`: no timed run, a failed/interrupted run, or required telemetry/residency
  missing.

A history entry counts only when `status_str` is `success`, `completed` is true,
and an `execution_success` event is present. `execution_cached` runs are counted
but excluded from the timing median; `--required-node <id>` rejects a cached
sampler. Residency is read from the latest load's `resident` map, so a warm
cache is valid when its sampler executed and donor bytes are positive.
`--require-residency --donor-device cuda:1` enforces that. A missing service
revision or a revision mismatch aborts before any prompt is submitted.