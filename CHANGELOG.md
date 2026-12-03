# Changelog

## 3.0.4 — 2026-12-02

Docs-only. Records the supervised relaunch that finishes the v3.0.2 deployment
receipt: the ROG service now runs under `comfyui.service` (inference.slice, log
drop-in) at the same revision, and a fresh 109.8 s take on that PID proved donor
residency with `noop_count: 0`.

## 3.0.3 — 2026-12-02

Docs-only release; the runtime code is unchanged from 3.0.2.

### Added

- `docs/acceptance/rog-2026-12-02.md` now carries a **deployment receipt for
  tag v3.0.2** on ComfyUI 0.44.2: the running process's own startup revision
  (`c5ad8a7`), a cold 109.5 s and a warm 95.0 s execution of the shipped
  DisTorch2 benchmark graph, positive donor residency on `cuda:1`, and
  `noop_count: 0`. This supersedes the record's earlier pre-release revision
  `5538c8e` and closes the review caveat about it.

### Changed

- Baseline harness instructions point at `bench-harness-v4`, which contains
  the shipped graphs and the v3.0.2 required-node fix.
- `pyproject.toml` version now tracks the release tags (was pinned at 3.0.0).

## 3.0.2 — 2026-12-02

### Fixed

- Required-node validation follows only real `[node_id, output_index]` links. A
  scalar input whose value equals a node id (for example a `filename_prefix`
  string) no longer fakes an edge from an output to a disconnected seed node.
  Regression tests cover a synthetic graph and the shipped LTX single-device
  graph. Closes the remaining round-3 required-node finding.

## 3.0.1 — 2026-12-02

Closes the round-3 harness gap: the benchmark now ships executable graphs.

### Added

- `ci/bench/workflows/ltx25_t2v_single.json` (baseline, `UnetLoaderGGUF`) and
  `ci/bench/workflows/ltx25_t2v_distorch2.json` (candidate, compute `cuda:0`,
  donor `cuda:1`, 6 GB vvram): fixed 768×1280, 97-frame LTX 2.5 T2V graphs with
  one `RandomNoise` node feeding both samplers. Required node `12`, output node
  `20`. Both were executed on the ROG.
- `tests/test_bench.py::test_shipped_ltx_workflows_are_valid_benchmark_contracts`
  validates both files against the harness contract in CI.

### Changed

- `docs/BENCHMARK.md` and `ci/bench/README.md` name the shipped graphs and the
  exact commands; the Wan 2.2 matrix row is replaced (Wan retired).

## 3.0.0 — 2026-12-02

Maintained fork of `pollockjj/ComfyUI-MultiGPU` (upstream archived 2026-09-30).
This release targets 2 × RTX 5060 Ti 16 GB, no P2P, ComfyUI 0.41.x, torch
2.11+cu128. Scope is Linux and NVIDIA; Windows-only, AMD/ROCm and other
non-NVIDIA reports are out of scope (Jose, 2026-12-02) and are triaged for
completeness only.

Local engines on the target box are LTX 2.5 and MiniMax H3. Wan 2.2 is retired
as a local engine (Jose, 2026-12-02) and is no longer part of the acceptance
path.

### Fixed

- **DLPack export no longer stages through CPU.** The old
  `_wrap_for_dlpack` patch moved cross-device tensors through host memory when
  P2P was unavailable. On consumer GeForce pairs that path aborts with
  `cudaErrorIllegalAddress` in `CUDAMallocAsyncAllocator::free_impl`
  (upstream #211, #213, #218, including dual 5060 Ti). The export now runs under
  the tensor's own CUDA device and lets comfy_kitchen handle the transfer.
  `MULTIGPU_DLPACK_CPU_STAGING=1` restores the old path for debugging only.
- **P2P probe is cross-platform and non-fatal.** The CUDA runtime is located
  through `ctypes.util.find_library`, the torch wheel's `lib` directory, then
  platform names (`cudart64_*.dll`, `libcudart.so*`, `libcudart*.dylib`). A
  missing runtime or driver error degrades to "no P2P" instead of aborting the
  import. `MULTIGPU_DISABLE_P2P=1` forces the answer to False.
- **Parametrized modules count correctly.** `weight_norm` / `parametrize`
  modules store `original0`/`original1` inside a `ParametrizationList`; the VRAM
  estimator now sums those parameters instead of reading a synthesized tensor
  or raising `AttributeError` (upstream #196, PR #198).
- **`INPUT_TYPES` uses a shallow copy.** `copy.deepcopy` broke the identity of
  `folder_paths` filename lists, hiding newly downloaded models until restart
  (upstream #182, PR #182).
- **DisTorch2 no-op detection.** A load that requests an allocation but moves
  zero bytes now increments `noop_count`, logs an error with the remedy, and is
  visible in the `MGPU_STATE` telemetry. A load warmed by already-resident donor
  weights is counted and is not an error. The code also warns when
  `ModelPatcherDynamic` overrides `partially_load` (`dynamic_bypass`) and counts
  actual dynamic-path loads (`dynamic_loads`) (upstream #191).

### Added

- `MGPU_STATE` structured telemetry: startup (allocator, DynamicVRAM, aimdo
  readiness, DLPack mode, DisTorch2 status, startup code revision) and per-load
  events (bytes moved, requested allocation, achieved `resident` bytes by device,
  no-op count). The read-only `/multigpu/status` route exposes the same state;
  `dynamic_bypass` is a capability flag and `dynamic_loads` counts actual
  DynamicVRAM loads.
- `tools/mgpu_doctor.py`: read-only report of standalone torch/CUDA/P2P values
  and the running service's state from its log or `/multigpu/status`. Missing or
  stale service telemetry is reported as `unavailable`/`stale_or_legacy`, never
  as zero.
- `ci/bench/bench_matrix.py` (tag `bench-harness-v4`, first cut as `bench-harness-v3`): read-only benchmark client
  that binds a run to the service's startup code revision, requires a successful
  completed history, rejects cached-sampler runs, records the latest achieved
  residency, and fails closed on a hang or missing metric.
- `tests/` unit suite (47 tests) covering the P2P fallback, device-aligned
  DLPack, parametrized VRAM math, shallow input copies, telemetry parsing,
  DisTorch status/no-op surfaces, benchmark history/cache and residency.
- CI: ruff, Python 3.10/3.12 unit tests, and a CPU ComfyUI 0.41 import smoke.
- `docs/DUAL-5060TI.md`, `docs/DYNAMIC_VRAM.md`, `docs/ISSUE-TRIAGE.md`,
  `docs/BENCHMARK.md`, and the 2026-12-02 ROG acceptance record
  (`docs/acceptance/rog-2026-12-02.md`): LTX 2.5 DisTorch2 pass and Wan 2.2
  wrapper smoke pass; the native Wan check is blocked by `.pth` T5 staging.

### Deferred to v3.1

- LTX v2 (`io.ComfyNode`) device-selection adapters. ComfyUI 0.41 already gives
  `LTXAVTextEncoderLoader` a `device` input, and PR #164's fourth node is a new
  composite over the legacy checkpoint loader. A correct adapter needs live
  verification on the target ComfyUI build; it is not a v3.0 stability claim.
  `#159` (a `virtual_vram_gb` slider on `WanVideoModelLoaderMultiGPU`) stays in
  the backlog for the same release.