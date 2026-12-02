# ComfyUI 0.44.2 compatibility test — 2026-12-02

Test copy only. The live engine remains 0.41.0 on port 8188.

## Setup

- Tree: `~/ComfyUI-044-test`, git `v0.44.2`, 467 MB. A local clone of the live
  install; `models` is a **symlink** to `~/ComfyUI/models`, never a copy (an
  early `cp -a` duplicated 70 GB of weights onto `/` and was removed).
- Venv: `~/.venv/comfy044`, a copy of `~/.venv/wan2.2` plus the 0.44.2
  requirements. Only the copy moved: **comfy-aimdo 0.6.0**, **comfy-kitchen
  0.2.40**, torch stays 2.11.0+cu128. The live venv keeps aimdo 0.5.6 /
  kitchen 0.2.38.
- Custom nodes: the same three packs (`ComfyUI-GGUF`, `ComfyUI-MultiGPU` at
  v3.0.0 code `5538c8e`, `ComfyUI-WanVideoWrapper`).
- Port 8189, run both single-card (`CUDA_VISIBLE_DEVICES=1`) and dual-card.

## Results

Startup: clean. `MGPU_STATE` reports `allocator cudaMallocAsync`,
`dynamic_vram true`, `aimdo all_ready`, `dlpack_mode device-aligned`; the
read-only `/multigpu/status` route registers; GGUF and WanVideoWrapper load.
No import errors.

| Run | Time | Result |
|---|---|---|
| LTX 640×384×33, single card | 60.0 s | success |
| LTX 736×1280×97, single card | 90.0 s | success (0.41 baseline: 95.0 s) |
| LTX 640×384×33, DisTorch2 both cards | 65.0 s | success |
| LTX 640×384×33, repeat (same prompt) | 5.0 s | **cached**, not a result |

DisTorch2 on 0.44 emitted the same event as 0.41:

```
MGPU_STATE {"allocation": "#cuda:0;6.0;cuda:1", "bytes": 12279708672,
"event": "distorch_load", "model": "LTXAV", "noop_count": 0, "pid": 173361,
"resident": {"cuda:0": 5910944768, "cuda:1": 6066774016}}
```

`patched: true`, `dynamic_loads: 3`, `noop_count: 0`, zero tracebacks and zero
`cudaError` lines across the log. The 5% production-size difference is inside
the noise band in `docs/PERF-BASELINE.md`; 0.44 is **not proven faster**.

Node availability: all `MiniMaxH3*` core nodes present (plus `MiniMaxH3ContextWindows`,
`MiniMaxH3FunControlNetApply`, `MiniMaxH3LatentUpscaleWithModel`, `PH3ImageConditioning`), 25
`LTXV*` nodes, 1255 nodes total (0.41: 1201).

## Not tested

- An H3 take on 0.44 (nodes exist; no measured graph).
- The 8767 LTX wrapper against 8189.
- A soak or a second consecutive take under memory pressure.

## Recommendation

0.44.2 is a viable upgrade: the fork's patches, DLPack mode and residency
telemetry behave identically, and the H3/LTX node surface is a superset.

Promotion path (one command in each direction, live venv untouched):

```
# switch: stop the 0.41 process and start the 0.44 tree on 8188
cd ~/ComfyUI-044-test && setsid nohup ~/.venv/comfy044/bin/python3 main.py \
  --listen 0.0.0.0 --port 8188 --disable-pinned-memory > ~/comfyui.log 2>&1 &
# rollback: kill it and relaunch ~/ComfyUI with ~/.venv/wan2.2 as before
```

Do it only after an H3 take and a wrapper pass on 0.44.

## Benchmarking caveat

ComfyUI returns cached outputs for an identical graph and seed (5.0 s here).
Vary the seed between runs or the timing is meaningless.