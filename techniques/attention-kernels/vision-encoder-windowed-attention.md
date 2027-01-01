---
id: vision-encoder-windowed-attention
name: Windowed attention for hybrid vision encoders
category: attention-kernels
secondary_categories:
  - model-specific
  - prefill-batching
summary: >-
  Compute local attention one window at a time and split global attention into
  blocks of queries. For a 2000×2000 image, Muse Glimmer needed 1.1 GB of score
  storage instead of 17 GB and no longer needed a 1 GB mask.
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - windowed attention
  - blockwise global attention
  - FP32 reference
  - no full score matrix
models:
  - Muse Glimmer 1.5 30B (image encoder, gfx1151)
model_features:
  - 50-layer ViT, 37 local-window layers of at most 1,024 patches and 13 global layers
  - 1,536 hidden width, 16 heads, head_dim 96
  - 8960 intermediate width
  - 16,384 patches in the 2000x2000 image test
bottleneck: memory capacity
related:
  - metal4-nax-single-cb-bf16-vit-vision-encoder
  - native-vision-tower-mrope
  - vision-encoder-fp16-matrix-unit-encode
  - vision-tower-host-streaming
  - hybrid-custom-attention-dispatch
projects:
  - project: hipengine
    status: default
    date: 2026-12-26
    result: >-
      gfx1151 Muse Glimmer 1.5 image encoder: 37 of 50 ViT layers attend only within local
      windows of at most 1,024 patches; the other 13 are global. Compute each window instead
      of masking all patches, and score global layers in blocks of 1,024 queries. A 2000x2000
      image needs 1.1 GB of scores instead of 17 GB and no 1 GB mask; 1000x700 encode 6.4 s
      versus 7.3 s before, 2000x2000 39 s. Relative error to an FP32 CPU reference was
      5.3e-05 on the Muse Glimmer 1.5 projector at 448x448.
lineage:
  origin: >-
    hipEngine implemented windowed and blocked attention for Muse Glimmer's image encoder.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/runtime/muse_glimmer_vision.py
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1100/vision/muse_glimmer_vision.hip
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/commit/be54045dfd
---

## What it does

Muse Glimmer's vision transformer has 16 heads of width 96. In 37 of its 50 layers,
a patch sees only its own window of up to 1,024 patches. Computing each window
separately skips the products that a full attention mask would discard. The other
13 layers need every key, but only one block of queries needs score storage at a time.

## How it works

- **Pack windows contiguously.** Build a patch permutation, its inverse and cumulative
  window lengths. Preserve each patch's original spatial coordinates. Each local layer
  scores and normalizes just the range between adjacent offsets, including partial edge
  windows. This only preserves semantics when the model already uses local attention.
- **Blocked global layers.** For each of the 13 global layers, multiply up to 1,024 queries
  by all keys. The runtime allocates a device buffer shaped `[heads, min(n, 1024), n]`
  for `n` patches. It applies softmax there, multiplies by the values, then reuses the
  buffer for the next query block.

Unlike [fused two-pass attention](<../model-specific/vision-encoder-fp16-matrix-unit-encode.md>),
this approach stores scores for one block. For `n` patches, `h` heads and query block
size `b`, the FP32 workspace is `4 × h × min(n, b) × n` bytes instead of `4 × h × n²`.
The [2000×2000 test](https://github.com/shisa-ai/hipEngine/commit/be54045dfd) used
16,384 patches and blocks of 1,024 queries.

## Results

Measured on a Radeon 8060S (`gfx1151`) with Muse Glimmer 1.5.

| Measurement | Before | After |
|---|---:|---:|
| 2000x2000 score storage | 17 GB + 1 GB mask | 1.1 GB, no mask |
| 1000x700 image encode | 7.3 s | 6.4 s |
| 2000x2000 image encode | not reported | 39 s |
| Relative error to FP32 CPU reference (448x448) | 5.3e-05 | 5.3e-05 |

## Tradeoffs and pitfalls

- Global attention still computes every query-key pair. Smaller blocks reduce peak
  workspace but require more launches.
- hipEngine waits at each layer boundary so a cancellation can stop the encode and the
  watchdog can see progress. The host cannot queue subsequent layers during that wait.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/runtime/muse_glimmer_vision.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1100/vision/muse_glimmer_vision.hip>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/KERNELS.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/commit/be54045dfd>)

## Related techniques

- [Single-CB Metal 4.1 NAX 50-layer BF16 ViT vision encoder with 128x128 dynamic_extent GEMMs and single-call head_dim=96 FlashAttention](<../model-specific/metal4-nax-single-cb-bf16-vit-vision-encoder.md>)
- [Native vision tower with bit-exact preprocessing and 3-D M-RoPE positions](<../model-specific/native-vision-tower-mrope.md>)
- [FP16 matrix-unit vision encoder with fused two-pass attention](<../model-specific/vision-encoder-fp16-matrix-unit-encode.md>)
- [Vision tower weights in pinned host RAM, streamed to the GPU block by block](<../offload-memory/vision-tower-host-streaming.md>)
- [Hybrid dispatch: custom attention kernel only where it wins, FA3 elsewhere](<./hybrid-custom-attention-dispatch.md>)

<!-- END GENERATED REFERENCES -->
