# Performance baseline — LTX 2.5 on the ROG

Measured 2026-12-02 on `jarvis-rog-x570` (2 × RTX 5060 Ti 16 GB, no P2P),
ComfyUI 0.41.0, torch 2.11.0+cu128, v3.0.0.

## Same graph, one variable: the loader

Prompt, seed (20261202), size (768×1280 output, 736×1280 after the wrapper's
center crop; stage-1 384×640), 97 frames, 8+3 distilled sigmas, dual CFG 1.0,
and the LTX spatial upsampler are identical.

| Loader | Time | Result |
|---|---|---|
| `UnetLoaderGGUF` (single device) | 95.0 s | success |
| `UnetLoaderGGUFDisTorch2MultiGPU` (compute cuda:0, donor cuda:1, 6 GB vvram) | 100.1 s | success |

A second pair on the live 0.44.2 engine used the shipped T2V graphs at the same
stage-1 size and fresh seeds: single 90.0 s, DisTorch2 100.0 s.

DisTorch2 costs about **5%** at this size. Weights split, compute does not:
that is the expected shape on a no-P2P pair. The split buys **capacity**
(Q4/Q5, longer clips, higher resolution), not throughput.

## Implications

- At Q3 and 736×1280, one card is faster. Use the single-device loader for
  speed when the graph fits.
- ComfyUI **0.44.2** on the test copy ran the same single-device graph in
  90.0 s — inside the noise band, not a proven speedup. Compatibility details
  are in `docs/COMFYUI-044-TEST.md`.
- The split is the way to hold a larger quantization or a longer clip; the
  acceptance run proved a 12.28 GB model across both cards with positive donor
  residency.
- Per-take latency is unchanged by the fork at this size; the fork's value is
  that the larger configurations run at all.

## Candidate optimizations, ranked by expected effect

1. **Two pinned workers** — one ComfyUI per card
   (`CUDA_VISIBLE_DEVICES=0` / `=1`), two LTX takes in parallel. At Q3 each take
   fits one card (measured 14.5 GB peak), so this is the only route to ~2×
   throughput. Cost: a second ComfyUI process (RAM), a second port, and wrapper
   routing.
2. **Q4 via DisTorch2** — quality step; expect a small latency cost on top of
   the 5% measured here, and much less headroom pressure.
3. **H3 tuning** — 423 s per 5 s take is the real cost centre for H3 shots.
   Sweep steps/split/resolution before buying anything.
4. **ComfyUI 0.44.x** — new templates and engine fixes, but a compatibility
   step for every custom node on the box; measure in a copy, never in place.
5. **Wrapper adoption** — point `ltx_service` at the DisTorch2 loader only
   after (2) or (4) shows a win; today it would cost 5% for no gain.

## Method note

Warm-cache variance between back-to-back runs is a few seconds; treat differences
under ~5% as noise and repeat before changing a conclusion.

ComfyUI caches identical prompts: the same graph and seed returned in 5.0 s
instead of 90 s. Vary the seed between measured runs.