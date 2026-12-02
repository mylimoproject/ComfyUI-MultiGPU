# Upstream and fork provenance

- Upstream: `pollockjj/ComfyUI-MultiGPU`, archived 2026-09-30 at commit
  `37a73fe` ("docs: announce September 30 archive and fork coordination").
- Fork: `mylimoproject/ComfyUI-MultiGPU`, branch `v3-dev`, based on `37a73fe`.
- License: GPL-3.0 (the upstream LICENSE); derivative works stay GPL-3.0.

## Adopted or reimplemented upstream work

| Source | Change | v3.0 status |
|---|---|---|
| PR #216 / #210 / #187 / #218 | Cross-platform, non-fatal CUDA runtime lookup | Adopted and expanded (`p2p_registry.py`) |
| #211 / #213 / #218 | CPU staging causes `cudaErrorIllegalAddress` on P2P-less pairs | Removed; device-aligned DLPack (`dlpack_guard.py`) |
| PR #198 / #196 | Parametrized-module VRAM accounting | Adopted (`vram_math.py`) |
| PR #182 | Shallow `INPUT_TYPES` copy to keep `folder_paths` lists live | Adopted (`input_types.py` and wrappers) |
| #191 / #186 | DynamicVRAM bypasses DisTorch2 | Detection, warning and `MGPU_STATE` telemetry; no unsafe override |
| PR #195 | Prestartup aimdo initialization | Not adopted; the measured 0.41 + aimdo 0.5.6 setup initializes both devices, and the PR's logging flag is inverted |
| PR #164 / #165 / #159 | LTX v2 adapters and the WanVideo slider | Deferred to v3.1; see `CHANGELOG.md` |
| PR #200 / #188 | Florence2 loader fixes | Backlog; not on the video path |

The upstream issue and PR dispositions are in `docs/ISSUE-TRIAGE.md`.