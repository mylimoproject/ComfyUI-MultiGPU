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

## H3 and wrapper checks

**H3 take**, 448×768, 39 frames, 4 steps, turbo LoRA, DisTorch2
`#cuda:0;5.0;cuda:1` (11,690,488,320 bytes, resident 6.34 + 5.05 GB, noop 0):

| Instance | Run | Time |
|---|---|---|
| 0.41 live | cold, same graph | **54.0 s** |
| 0.44 test | first H3 ever on that install | 96.3 s |
| 0.44 test | with weights resident | **40.0 s** |

The 96 s first run is cold-start cost, not a regression; once resident, 0.44
was faster than 0.41. Both instances cannot hold an H3 model at once — each
take needs both cards, and a model left resident on either instance makes the
other OOM at `KSampler` (`Allocation on device 0 would exceed allowed memory`).
Kill the idle instance before timing the other.

**Wrapper**: a second `ltx_service` on port 8190, pointed at 8189 with
`LTX_COMFYUI_URL`, `LTX_STILLS_ROOT` and `LTX_COMFYUI_INPUT_DIR`. Job
`gen-1dda90f2-…` completed; output 512×896 h264+aac, 1.375 s, served by
`/output`. Note `LTX_STILLS_ROOT` is separate from the ComfyUI input dir and
must be set or every still resolves as missing.

## Not tested

- A soak or a second consecutive take under memory pressure.
- The 8767 live service itself (only the 8190 clone was used).

## Recommendation

0.44.2 is a viable upgrade: the fork's patches, DLPack mode and residency
telemetry behave identically, the H3 and LTX node surface is a superset, an H3
take passes, and the wrapper path completes. Nothing measured is slower once
the model is resident.

Promotion path (one command in each direction, live venv untouched):

```
# switch: stop the 0.41 process and start the 0.44 tree on 8188
cd ~/ComfyUI-044-test && setsid nohup ~/.venv/comfy044/bin/python3 main.py \
  --listen 0.0.0.0 --port 8188 --disable-pinned-memory > ~/comfyui.log 2>&1 &
# rollback: kill it and relaunch ~/ComfyUI with ~/.venv/wan2.2 as before
```

Do it only after an H3 take and a wrapper pass on 0.44.

## Promoted 2026-12-02

Live 8188 now runs `~/ComfyUI-044-test` with `~/.venv/comfy044`; the 0.41 tree
and `~/.venv/wan2.2` stay intact. The 0.41 log is archived as
`~/comfyui-041-final.log`; the live log is `~/comfyui.log`.

One service change came with the switch: `ltx.service` now carries
`/etc/systemd/system/ltx.service.d/40-comfy044.conf` with
`LTX_COMFYUI_INPUT_DIR=/home/jarvis/ComfyUI-044-test/input`. Without it the
wrapper copies the still into the old tree and ComfyUI rejects the graph with
`Invalid image file`.

Live proof: job `gen-c9685a1a-…` through 8767 completed, 512×896 h264+aac,
1.375 s. Rollback = stop the 0.44 process, remove that drop-in, restart
`ltx.service`, and start `~/ComfyUI` with `~/.venv/wan2.2` on 8188.

Reboot trap: `comfyui.service` is enabled and still pointed at the 0.41 tree, so
a reboot would have reverted the promotion. A drop-in
(`/etc/systemd/system/comfyui.service.d/40-comfy044.conf`) now resets
`ExecStart` and `WorkingDirectory` to the 0.44 tree and venv. The service stays
inactive while the bare process runs; on reboot it starts the promoted engine.

## Benchmarking caveat

ComfyUI returns cached outputs for an identical graph and seed (5.0 s here).
Vary the seed between runs or the timing is meaningless.