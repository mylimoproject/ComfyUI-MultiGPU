# Upstream issue and PR triage

Upstream `pollockjj/ComfyUI-MultiGPU` was archived on 2026-09-30. This fork is
the maintenance home. The table covers all **38 open issues** and **7 open pull
requests** as of 2026-12-02. "Fixed" means the v3.0 code or tests in this fork
address the reported failure; "guarded" means the fork detects the condition and
fails with a remedy instead of silently doing the wrong thing; "v3.1" is the
separate LTX/feature release.

## Issues

| # | Title (short) | Disposition | Rationale |
|---|---|---|---|
| 155 | DisTorch2 offloading to the same GPU unload issue | Docs | Use a different donor; same-device offload is a no-op by definition. |
| 157 | Sam3 MultiGPU loader request | Backlog | New third-party node, not a stability fix. |
| 159 | `virtual_vram_gb` slider on WanVideoModelLoaderMultiGPU | v3.1 | WanVideoWrapper-specific UI; #164/#159 share the v3.1 gate. |
| 163 | Wan2.2 partially mangled | Docs | Workflow/prompt/format issue; not reproduced by the reported stack. |
| 165 | LTX 2 support? | v3.1 | ComfyUI 0.41 core has LTX nodes; adapters are gated on live verification. |
| 173 | Save/load conditioning node | Backlog | Feature request. |
| 179 | Device switching node | Backlog | Feature request; `DeviceSelectorMultiGPU` covers the basic case. |
| 184 | Windows fatal stack overflow | Windows backlog | Cannot reproduce on Linux; needs a Windows host. |
| 185 | Two CLIP loaders garbled after a few runs | Docs | Old ComfyUI (0.18.1); upgrade to 0.41 before triage. |
| 186 | New ComfyUI DynamicVRAM | Guarded v3.0 | v3 emits aimdo/DisTorch state and warns when DynamicVRAM bypasses DisTorch2. |
| 187 | `libcudart.so` not found | Fixed v3.0 | Cross-platform runtime lookup with a non-fatal fallback. |
| 188 | Florence2 `model_paths` AttributeError | Backlog | Third-party Florence2 node; not on the video path. |
| 189 | CLIP on cuda:1 gives a blank video | Docs | Keep CLIP on the compute/CPU device; don't split the text encoder to a donor. |
| 190 | Multi-generational GPUs | Docs | Mixed-generation P2P/offload is best-effort; use one worker per card. |
| 191 | DisTorch2 not offloading to donor | Guarded v3.0 | No-op detector plus a DynamicVRAM bypass warning; the measured 0.41+aimdo setup works. |
| 192 | PuLID Flux.2 loader | Backlog | New model support. |
| 193 | LoRAs with MultiGPU | Docs | Use high-precision LoRAs or keep the model on one device; known limitation. |
| 194 | PuLID Flux issues | Backlog | Third-party node issue. |
| 196 | Audio VAE crash | Fixed v3.0 | Parametrized-module storage accounting (weight_norm). |
| 201 | Can't load model | Investigate | Needs the failing log/model; no reproduction in the available evidence. |
| 202 | aimdo device 1 not initialized | Guarded v3.0 | v3 reports aimdo readiness; the measured 0.41+aimdo 0.5.6 initializes both. |
| 203 | async/await errors with recent ComfyUI | Investigate | No reproduction detail; the 0.41 CPU import smoke and ROG run are the checks. |
| 204 | KSampler device chooser | v3.1 | UI feature; the sampler follows the patched device today. |
| 205 | gemma4 GGUF support | Backlog | Upstream GGUF loader feature. |
| 207 | Permission to reuse a loader | Docs | The fork is GPL-3.0; reuse and modification are permitted under its terms, and derivative works stay GPL-3.0. |
| 208 | int8 support? | Investigate | Same path as #220; DLPack device alignment is the v3 fix. |
| 209 | int8 models with DisTorch2 | Investigate | Same as #208. |
| 210 | P2P registry hardcodes `libcudart.so` (Windows) | Fixed v3.0 | Cross-platform candidate list and graceful failure. |
| 211 | Illegal memory access on dual 5090 | Fixed v3.0 | CPU staging removed; device-aligned DLPack export. |
| 212 | GPU disappears with MiniMax H3 | Investigate | Needs a full log; the measured H3 take runs on the 0.41 setup. |
| 213 | Process abort on consumer dual-GPU | Fixed v3.0 | Same root cause as #211; dual 5060 Ti reports confirm. |
| 214 | Does not work on Windows | Windows backlog | Needs a Windows host; #210/#218 fix the runtime lookup. |
| 215 | More frames with MultiGPU | Docs | Frame count is a model/workflow limit, not a DisTorch switch. |
| 218 | `FileNotFoundError` during NVFP4/H3 | Fixed v3.0 | Runtime lookup plus the DLPack fix. |
| 219 | Silent death with WanAnimate int8 | Investigate | int8 path; needs a reproducible graph and log. |
| 220 | int8 on non-default compute device (Windows) | Guarded v3.0 | DLPack device alignment and the cross-platform runtime lookup address the reported path. |
| 222 | llama.cpp text encoder on non-primary GPU | Guarded v3.0 | Device-aligned DLPack plus comfy_kitchen ≥ 0.2.35; verify on the target encoder. |
| 223 | Archive/fork coordination | Closed | Meta thread; this fork is the maintenance home. |

## Pull requests

| # | Title (short) | Disposition | Rationale |
|---|---|---|---|
| 141 | Windows crash fix | Superseded | #216/v3.0 covers the runtime lookup; keep the Windows test backlog. |
| 164 | LTX v2 multi-GPU nodes | v3.1 | Old-style adapters conflict with ComfyUI 0.41 `io.ComfyNode`; port after live schema checks. |
| 182 | Shallow input copy | Adopted | Preserves `folder_paths` list identity; tests added. |
| 195 | DynamicVRAM prestartup init | Not adopted | The measured 0.41+aimdo 0.5.6 initializes both devices; the PR's logging flag is inverted. v3 detects the condition instead. |
| 198 | Parametrized VRAM math | Adopted | `weight_norm` storage accounting; tests added. |
| 200 | Florence2 loader fix | Backlog | Not on the video path; re-evaluate with #188. |
| 216 | Cross-platform P2P probe | Adopted and expanded | `find_library` + torch lib dir + platform names; non-fatal. |

## Not done by v3.0

LTX v2 adapters, the KSampler chooser, the WanVideo slider and Windows runtime
verification remain open. They do not block the stability claims in
`CHANGELOG.md`; the v3.1 gate requires a live ComfyUI 0.41 schema check and a
Jose-run acceptance.