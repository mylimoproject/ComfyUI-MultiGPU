# Benchmark Matrix

A read-only ComfyUI client for the MultiGPU v3 comparison. The harness lives
outside the service checkout and records:

- the service revision (normalized from a short SHA), ComfyUI system stats and
  the visible device names;
- each prompt's `prompt_id`, `/history` completion, `execution_cached` nodes and
  service-side start/success timestamps;
- the `MGPU_STATE` telemetry window from the active ComfyUI log.

It never installs, downloads, changes models or writes inside the service.
Missing telemetry is reported as `unavailable`/`stale_or_legacy`; it is never
substituted with a zero.

## Usage

```bash
python ci/bench/bench_matrix.py \
  --workflow /path/to/wf.json \
  --runs 3 \
  --timeout-s 900 \
  --service-dir ~/ComfyUI \
  --expect-rev 37a73fe \
  --log ~/comfyui.log \
  --out baseline.json
```

The baseline service (upstream at `37a73fe`) does not contain this harness. Run
the harness from a separate `~/mgpu-bench` checkout (tag
`bench-harness-v1`), so the candidate path never supplies the baseline tool.

## Exit codes

- `0`: every run completed, at least one uncached timed run, no hang.
- `3`: a hang or timeout (the harness sends `/interrupt`).
- `4`: no timed run or required telemetry missing.

`execution_cached` runs are counted but excluded from the timing median; they
are not treated as new generations. A missing service revision or a revision
mismatch aborts before any prompt is submitted.