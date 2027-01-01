---
id: vision-encoder-fp16-matrix-unit-encode
name: FP16 matrix-unit vision encoder with fused two-pass attention
category: model-specific
secondary_categories:
  - attention-kernels
  - gemm-gemv
summary: >-
  Use FP16 matrix units for image projections and estimate each query's peak score
  before computing attention. Retry a workgroup if the estimate is too low. On
  gfx1151, NemoChonk Flash encoded a 560×448 image in 0.78 s instead of 3.05 s.
hardware:
  - Radeon Pro W7900 (gfx1100)
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - FP16 WMMA with FP32 accumulation
  - fused attention without stored scores
  - sampled softmax-origin sweep
  - group repeat on FP16 headroom
  - 65-80 and 113-128 channel heads
models:
  - Hy4.1 Flash INT4 (gfx1151)
  - NemoChonk Nano 95B-A7B
  - Gemma 4 26B-A4B
  - NemoChonk Flash 422B-A24B ternary GGUF (gfx1151)
model_features:
  - vision tower dense projections and attention
  - image inputs at 560x448 and 896x896
  - 128-channel heads
bottleneck: compute
related:
  - native-vision-tower-mrope
  - metal4-nax-single-cb-bf16-vit-vision-encoder
  - vision-tower-host-streaming
  - vision-encoder-windowed-attention
  - hy4-single-plane-int8-activation-panel
projects:
  - project: hipengine
    status: default
    date: 2026-12-29
    result: >-
      gfx1151 NemoChonk Flash 422B vision tower: FP16 matrix-unit dense projections and fused
      attention. Image encode 560x448 3.05 -> 0.78 s, 896x896 12.0 -> 2.66 s; dense products
      alone 1.07 / 5.2 s. Splitting BF16 activations took 1.66 s at 560x448. Median row
      differs 0.2% from FP32 (outliers up to 64%); changing pixels by 0.01% moves the FP32 encoder's outlier rows
      as much. Attention error equals FP16 operand rounding.
  - project: hipengine
    status: default
    date: 2026-12-31
    result: >-
      Nano on gfx1151, 1,540×1,540 image: packed operands and fused feed-forward
      steps reduced encode time from 12.9 to 3.0 s. Packing 95 MB took 1.2 ms instead
      of 92 ms after changing which input rows neighboring threads read.
lineage:
  origin: >-
    hipEngine adapted its Hy4.1 vision attention kernel to NemoChonk's 128-channel heads.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/kernels/hip_gfx1151/vision/hy4_vision.hip
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-31-nemochonk-vision-packed-erxS7QMm33G8.md
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-31-gemma4-vision-packed-XrnaAaD5JTRQ.md
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-31-gfx1100-vision-9VXCeGYq9LqS.md
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1151/vision/hy4_vision.hip
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/model-cards/MODEL-HY4.1-FLASH.md
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/model-cards/MODEL-NEMOCHONK-FLASH.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-29-nemochonk-vision-wmma-WHfhfl1ofg5y.md
    - https://github.com/shisa-ai/hipEngine/commit/548022531b
    - https://github.com/shisa-ai/hipEngine/commit/1cb27b12ae
---

## What it does

NemoChonk Flash's image encoder replaced FP32 matrix products with FP16 matrix-unit
operations. Its attention kernel keeps score tiles in registers. To avoid rescaling
the running output for every new maximum, it first estimates the largest score for
each query from a sample of keys.

## How it works

- **FP16 matrix-unit dense projections.** The kernel takes stored BF16 weights and FP32
  activations as FP16 operands for WMMA with FP32 accumulation.
- **Pack across channels, not just tokens.** In destination order, neighboring threads
  read different FP32 rows, 8 KiB apart at 2,048 channels. The [key packer](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/kernels/hip_gfx1151/vision/hy4_vision.hip) gives
  eight neighboring threads 16 channels each from the same row. A workgroup covers
  32 tokens × 128 channels. Pack weights once at load and have the gated activation
  write the down projection's packed operand directly.
- **Estimate the peak.** The [attention kernel](https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1151/vision/hy4_vision.hip)
  assigns one head and 128 queries to a workgroup. It samples every eighth block of
  32 keys, retaining the largest score for each query.
- **Accumulate and check.** Scan all keys, subtract the estimate before exponentiating
  and track the actual peak. Score and value products accumulate in FP32, but the
  unnormalized exponential enters the value product as FP16. An underestimate can
  make that operand overflow.
- **Retry the group.** If any valid query's peak exceeds its estimate by more than 8,
  discard the group's output and repeat the full pass with the measured peaks.
  The implementation covers head widths 65–80 and 113–128.

## Results

The [tower comparison](https://github.com/shisa-ai/hipEngine/commit/548022531b) alternated old and new
NemoChonk Flash encoders on a Radeon 8060S (`gfx1151`, balanced power profile). It excludes text generation.

| Measurement | Before | After |
|---|---:|---:|
| Image encode, 560x448 | 3.05 s | 0.78 s |
| Image encode, 896x896 | 12.0 s | 2.66 s |
| Dense optimization only, before fusing attention, 560x448 / 896x896 | — | 1.07 / 5.2 s |
| Split BF16 activations, 560x448 | — | 1.66 s |

The attention error matched the error from rounding its operands to FP16. Across the
full encoder, the median row differed from FP32 by 0.2%, with outliers up to 64%. Changing
pixels by 0.01% moved those same rows by comparable amounts in FP32. The effect on NemoChonk
Flash's answers was not reported. Hy4.1 vision tower bring-up on the same path passed manual
image checks.

On [Nano at 1,540×1,540](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-31-nemochonk-vision-packed-erxS7QMm33G8.md), packing took 5.5 s of a 12.9 s encode, versus 1.5 s for
attention itself. The new layout cut a 95 MB pack from 92 to 1.2 ms. With faster
dense products and fused elementwise operations, the whole encode took 3.0 s.

## Tradeoffs and pitfalls

- **Preserve the model's score scale.** [Gemma 4](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-31-gemma4-vision-packed-XrnaAaD5JTRQ.md) uses unscaled scores. Multiply
  queries by `sqrt(head_dim)` before a kernel that divides by that factor. The packed
  path also ran on [W7900](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-31-gfx1100-vision-9VXCeGYq9LqS.md), where the gated feed-forward kernel uses GELU for Gemma.

- **Check the feed-forward path separately.** In a
  [seven-image Nano test](https://github.com/shisa-ai/hipEngine/commit/1cb27b12ae), gated
  activations reached 69,172 on one photo, above the FP16 maximum of 65,504. Retrying
  attention cannot repair a non-finite projection. Dividing the gated input by 64 before
  conversion and multiplying the product by 64 restored finite features (median row
  difference 0.17% from FP32 on that image).
- **Split BF16 activations** brought results closer to FP32 at the cost of a longer
  encode. The experiment reports no downstream accuracy comparison for that variant.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/kernels/hip_gfx1151/vision/hy4_vision.hip>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-31-nemochonk-vision-packed-erxS7QMm33G8.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-31-gemma4-vision-packed-XrnaAaD5JTRQ.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-31-gfx1100-vision-9VXCeGYq9LqS.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1151/vision/hy4_vision.hip>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/KERNELS.md>), [Citation 8](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/model-cards/MODEL-HY4.1-FLASH.md>), [Citation 9](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/model-cards/MODEL-NEMOCHONK-FLASH.md>), [Citation 10](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-29-nemochonk-vision-wmma-WHfhfl1ofg5y.md>), [Citation 11](<https://github.com/shisa-ai/hipEngine/commit/548022531b>), [Citation 12](<https://github.com/shisa-ai/hipEngine/commit/1cb27b12ae>)

## Related techniques

- [Native vision tower with bit-exact preprocessing and 3-D M-RoPE positions](<./native-vision-tower-mrope.md>)
- [Single-CB Metal 4.1 NAX 50-layer BF16 ViT vision encoder with 128x128 dynamic_extent GEMMs and single-call head_dim=96 FlashAttention](<./metal4-nax-single-cb-bf16-vit-vision-encoder.md>)
- [Vision tower weights in pinned host RAM, streamed to the GPU block by block](<../offload-memory/vision-tower-host-streaming.md>)
- [Windowed attention for hybrid vision encoders](<../attention-kernels/vision-encoder-windowed-attention.md>)
- [Hy4 single-plane int8 activation quantization and shared 16-column Q8 panel layout for WMMA prefill and decode](<../quant-weights/hy4-single-plane-int8-activation-panel.md>)

<!-- END GENERATED REFERENCES -->
