# Dual RTX 5060 Ti 16 GB setup

Measured on the target host (2026-12-02, read-only probes):

- 2 × NVIDIA GeForce RTX 5060 Ti, 16311 MiB each.
- Ryzen 9 5950X, 60 GiB RAM, 38 GiB swap.
- PCIe Gen4 x8 per card (max x16; idle at Gen1), no NVLink, `nvidia-smi topo -m`
  reports `PHB`. Consumer GeForce driver P2P is unavailable.
- Driver 595.99.02, torch 2.11.0+cu128, ComfyUI 0.41.0, comfy-aimdo 0.5.6,
  comfy_kitchen 0.2.38, DynamicVRAM enabled, `cudaMallocAsync` allocator.
- One ComfyUI process on port 8188 with `--disable-pinned-memory`.

## What v3.0 changes for this host

- Removes the CPU-staging DLPack branch that aborts with
  `cudaErrorIllegalAddress` on this exact dual-5060-Ti class (upstream #213).
- Makes the P2P probe non-fatal and cross-platform; no P2P is a normal answer.
- Counts parametrized modules correctly and keeps `folder_paths` lists live.
- Emits `MGPU_STATE` telemetry and ships `tools/mgpu_doctor.py`.

## Install (Jose-owned)

```bash
# in the ComfyUI custom_nodes directory
git clone git@github.com:mylimoproject/ComfyUI-MultiGPU.git
cd ComfyUI-MultiGPU
git checkout v3.0.0        # or main after the release
python tools/mgpu_doctor.py --log /path/to/comfyui.log
```

Restart ComfyUI, then check the log for:

```
[MultiGPU] DLPack mode: device-aligned
[MultiGPU] Applied comfy_kitchen CUDA DLPack device guard patch (device-aligned)
MGPU_STATE {"event": "startup", "allocator": "cudaMallocAsync", ...}
```

`tools/mgpu_doctor.py` reports the service's allocator and aimdo readiness from
the log, and labels the standalone probe separately. A missing log is
`unavailable`, not a zero counter.

## Capacity vs throughput

DisTorch2 buys **capacity** (it moves static weights to a donor), not parallel
sampling. On x8/x8 consumer boards, per-step cross-device traffic can be slower
than a single-card run. For throughput, run two workers pinned with
`CUDA_VISIBLE_DEVICES=0` and `CUDA_VISIBLE_DEVICES=1`; the measured ROG already
has one worker owning both cards, which is why an LTX job could not use the idle
card while a Wan job held GPU 0.

## Acceptance (Jose-run, no agent GPU take)

1. Single Wan 2.2 and LTX graph on the v3.0 build; no `cudaErrorIllegalAddress`.
2. `MGPU_STATE` startup shows `allocator: cudaMallocAsync`, `aimdo: all_ready`,
   `dlpack_mode: device-aligned`, `distorch.patched: true`.
3. A DisTorch2 safetensor load shows non-zero `bytes` and `noop_count: 0`.
4. Optional: two-worker throughput comparison with the same graph and seed.

If step 3 shows `noop_count > 0`, start ComfyUI with `--disable-dynamic-vram`
and repeat; attach the log to the issue.