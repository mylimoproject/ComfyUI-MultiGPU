# DynamicVRAM and DisTorch2

ComfyUI's DynamicVRAM (`comfy-aimdo`) owns model loading in recent builds. In
`ModelPatcherDynamic`, `partially_load` is overridden and calls its own `load`;
the DisTorch2 patch on the base `ModelPatcher.partially_load` is therefore not
guaranteed to run. Upstream #191 reports a load that prints the allocation
banner but leaves the donor empty.

## Measured 0.41 + aimdo 0.5.6 state

The target host's startup log (2026-12-02) shows:

- `comfy-aimdo 0.5.6`, DynamicVRAM enabled, both GPUs initialized at startup.
- `[MultiGPU] comfy_aimdo already initialized for CUDA devices [0, 1]`.
- DisTorch2 allocations complete (`Final Allocation String`,
  `Total memory: 11148.92MB`).

So on this combination the base patch runs and the no-op does not occur. That is
an observation, not a guarantee for older aimdo builds or other model families.

## What v3.0 does

- Adds `DISTORCH_STATUS` with `patched`, `dynamic_bypass`, `dynamic_loads`,
  `noop_count`, `last_loaded_bytes`, `last_allocation`, `last_resident`.
- `last_resident` records achieved bytes by device for the modules in the load
  list, and the `distorch_load` event carries the same map as `resident`. This
  is the achieved-placement evidence; it does not require newly moved bytes, so
  a warm cache can show positive donor residency without a fresh loader event.
- `dynamic_bypass` is a capability flag: `ModelPatcherDynamic` defines its own
  `partially_load`, so the base patch cannot be assumed to run. It is not a
  failure by itself.
- It wraps the dynamic class's `partially_load` with a counter: `dynamic_loads`
  records how many safetensor loads actually took the DynamicVRAM path. On a
  GGUF-only run this stays 0; on a safetensors run it can be nonzero while
  `noop_count` stays 0.
- After patching `ModelPatcher.partially_load`, it checks whether
  `ModelPatcherDynamic.partially_load` is a different function. If so, it sets
  `dynamic_bypass` and logs a one-time warning with the `--disable-dynamic-vram`
  remedy. A bypass is not silently treated as success.
- A load that requested an allocation but moved zero bytes increments
  `noop_count` and logs an error. A load with already-resident donor weights is
  counted (`mem_counter` includes cached modules), so warm caches do not produce
  a false no-op.
- The startup and per-load states are written as `MGPU_STATE` lines and read by
  `tools/mgpu_doctor.py`.

## Remedy

If donor memory stays at 0:

```bash
python main.py --disable-dynamic-vram ...
```

Then repeat the load. Do not delete or recreate the model cache to force a
result; attach the `MGPU_STATE` line and the doctor report to the issue.

## PR #195

The upstream PR adds a `prestartup_script.py` that initializes every visible
device through `comfy_aimdo.control` before ComfyUI's own init. It is not adopted
in v3.0 because the measured 0.41+aimdo 0.5.6 host already initializes both
devices, and the PR's `ENABLE_LOGGING` expression is inverted (`AIMDO_DEBUG`
unset disables logging). The detection above is the safer base; the prestartup
idea can be revisited for older builds in v3.1.