# ROG acceptance — ComfyUI-MultiGPU v3

Jose-run. Agents do not install, restart ComfyUI or run a take on the ROG.

## Prerequisites

- The v3-dev branch (or the v3.0.0 tag after it is cut).
- ComfyUI 0.41.x, torch 2.11+cu128, two RTX 5060 Ti cards.
- The active ComfyUI log path.

## Steps

1. Install the fork under `ComfyUI/custom_nodes/ComfyUI-MultiGPU` and restart
   ComfyUI. Keep the current flags (`--disable-pinned-memory`) for the first
   comparison.
2. Run the doctor, from the log or the live read-only route:

   ```bash
   python tools/mgpu_doctor.py --log <comfyui.log> --json
   # or, while ComfyUI is running:
   python tools/mgpu_doctor.py --comfy-url http://127.0.0.1:8188 --json
   ```

3. Check the startup state in the log and the doctor output:
   - `allocator: cudaMallocAsync`
   - `dynamic_vram: true`
   - `aimdo: all_ready`
   - `dlpack_mode: device-aligned`
   - `distorch.patched` is **not** a startup value. It starts `false` and flips
     to `true` when the first DisTorch2 loader's `INPUT_TYPES` installs the
     `partially_load` patch; read it from `/multigpu/status` after step 4.
   - `noop_count: 0` is the invariant. `dynamic_loads` may be nonzero once
     DynamicVRAM re-stages the model between sampling passes (measured 3 on a
     two-stage LTX GGUF run at `5538c8e`).
   - `dynamic_bypass` is a capability flag (the class overrides the base
     method), not a failure by itself.
4. Run one short LTX 2.5 graph, submitted natively with
   `UnetLoaderGGUFDisTorch2MultiGPU`. (Wan 2.2 is retired as a local engine —
   Jose, 2026-12-02 — so it is no longer an acceptance item; the historical Wan
   check is in the 2026-12-02 record.) The 8765/8767 wrappers use their own
   single-device loaders, so they are a no-abort smoke only and never produce a
   DisTorch2 load event. Running Wan natively would need a safetensors T5 or
   `--disable-dynamic-vram`/`--mmap-torch-files`: `CLIPLoader` on the `.pth`
   umt5 encoder stages only ~235 MB under DynamicVRAM ("Model SD1ClipModel
   prepared for dynamic VRAM loading. 235MB Staged") and fails at `CLIPTextEncode`
   with `NotImplementedError: Cannot copy out of meta tensor`. For the graph:
   - no `cudaErrorIllegalAddress` and no process abort;
   - the DisTorch2 load reports `bytes > 0`, `noop_count: 0`, and a `resident`
     map with positive bytes on the donor device; a warm-cache generation may
     reuse the latest load event, provided its sampler actually executed;
   - the doctor's `service` section matches the log.
5. Optional throughput comparison: two workers pinned with
   `CUDA_VISIBLE_DEVICES=0` and `CUDA_VISIBLE_DEVICES=1`, same graph and seed.
   Record it as throughput, not as pooled capacity.

## Pass criteria

- The startup state matches the four values above, and `distorch.patched` reads
  `true` after the first DisTorch2 graph.
- The acceptance graph completes without the upstream abort. A wrapper-only run
  satisfies this bullet but not the DisTorch2 resident bullet below.
- No `noop_count` increment on a real DisTorch2 load, and the latest load's
  `resident` shows positive donor bytes (or the run is explicitly a warm-cache
  generation with a cached loader and an executed sampler).
- The doctor reports `service.status: ok` with the same allocator/aimdo values
  as the log.

If a value is `unavailable` or `stale_or_legacy`, attach the log; do not treat a
missing counter as zero. Do not tag or publish v3.0.0 until this pass is recorded
in `docs/acceptance/rog-<date>.md`.