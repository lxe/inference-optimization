---
id: q8-panel-fp16-wmma-prefill
name: Q8_0 panels for FP16 WMMA prefill and short prompt tails
category: quant-weights
secondary_categories:
  - gemm-gemv
  - prefill-batching
summary: >-
  Unpack 16-column Q8_0 panels into local memory for FP16 matrix products. When
  the last prompt rows leave most of a 128-row tile empty, use a single wave per
  workgroup. On gfx1151, processing nine new Hy4.1 tokens after a cached prefix
  took 158 ms instead of 182 ms.
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - FP16 WMMA with FP32 accumulation
  - 16-column Q8_0 panels
  - local-memory panels
  - 128x128 dense workgroup tiles
  - one-wave few-row kernel
models:
  - Hy4.1 Flash INT4 (gfx1151)
model_features:
  - Q8_0 dense projections
  - one power-of-two activation scale per row
  - prefill from 32 rows
  - router FP32 converted to FP16 above 32 rows
bottleneck: compute
related:
  - hy4-single-plane-int8-activation-panel
  - gfx1151-dense-prefill-wmma-schedules
  - fused-dequant-tiled-prefill-gemm
  - t16-output-tile-gguf-replacement-layout
  - small-m-w4a16-cta-stage-schedules
  - taller-tiles-amortize-activation-reads
projects:
  - project: hipengine
    status: default
    date: 2026-12-26
    result: >-
      gfx1151 Hy4.1: changing conversion order, tile scheduling and register use in
      dense Q8_0 prefill raised throughput from 949 to 1,009 tok/s at 4,096 tokens.
      With a separate one-wave kernel, adding 1, 9 or 128 tokens after a 2,048-token
      prefix took 95, 158 or 393 ms instead of 120, 182 or 424 (median of five).
  - project: hipengine
    status: default
    date: 2026-12-27
    result: >-
      Converting router weights once per chunk cut the 4,096-row product from 0.82 to
      0.44 ms excluding conversion. Including that cost, whole prefill rose from 1,160
      to 1,166 tok/s. Separately, sharing attention projections between the last full
      piece and the tail raised 700-token prefill from 577 to 774 tok/s but slowed
      a one-token prefix extension.
lineage:
  origin: >-
    hipEngine reused the 16-column decode layout for Hy4.1 dense prefill on gfx1151.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-short-tails-Y6Y7PT.md
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1151/hy4_dense_fp16.hip
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/model-cards/MODEL-HY4.1-FLASH.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-dense-occupancy-I4hsU4uxukIt.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-router-halves-jmOzpyTZ1naX.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-few-rows-ZjZQKxCIsMQV.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-joined-tails-kgjgBwlE2Sp5.md
    - https://github.com/shisa-ai/hipEngine/commit/3ee6424620
---

## What it does

Each Q8_0 block stores 32 signed bytes and an FP16 scale. Hy4.1 keeps the weights
packed in device memory. During prefill, a workgroup converts the weights to FP16
once for up to 128 input rows. Short prompts and the last few rows of longer prompts
use smaller workgroups to spread the output columns across more waves.

## How it works

- **16-column Q8_0 panels.** The panel layout keeps 16 output columns contiguous for each
  K block, with their FP16 scales. The [unpacker](https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1151/hy4_dense_fp16.hip)
  flips the sign bit of each signed code `q`, giving a byte `b = q + 128`. A byte
  permute pairs `b` with high byte `0x64`, forming the exact FP16 value `1024 + b`.
  Subtract 1152 to recover `q`, then apply the block scale.
- **Packed FP16 activations.** Stage each row of each head with a power-of-two scale
  chosen to keep the largest magnitude below 512. Store the scale separately for use
  when writing the product.
- **Dense tile.** Each workgroup computes 128 rows × 128 columns. It stages unpacked
  weights in local memory and reads activations into registers. The test combined
  late code conversion, tile ordering and a 144-register limit (ten waves per SIMD).
- **Router conversion.** Above 32 rows, the router's FP32 weights are converted to FP16
  once per chunk. At 32 or fewer rows the kernel converts them as it reads them.
- **Few-row tail kernel.** A wave covers 16 columns and up to 32 rows. Dispatch uses this
  kernel for at most 32 rows or, for panel weights, at most 24 dense tiles across heads.
- **Joined projections.** For the last full piece and tail of the same prompt, read the
  attention projection weights once. Keep scoring separate by piece so resuming from
  a saved prefix uses the same keys and rounds the same way.

## Results

These Hy4.1 Flash INT4 tests on Radeon 8060S (`gfx1151`) used separate baselines.
The [router timings](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-router-halves-jmOzpyTZ1naX.md)
exclude the FP16 copy for the product alone and include it for whole prompts.

| Measurement | Before | After |
|---|---:|---:|
| Dense 512 × 3072 × 16384 | 1.59 ms | 1.24 ms |
| Dense 512 × 16384 × 3072 | 1.41 ms | 1.24 ms |
| Dense 4096 × 3072 × 1536 | 1.75 ms | 0.96 ms |
| Whole 4,096-token prefill | 949 tok/s | 1,009 tok/s |
| Router product without the FP16 copy, 4,096 / 1,024 / 512 rows | 0.82 / 0.41 / 0.40 ms | 0.44 / 0.16 / 0.15 ms |
| Whole 512 / 4,096 / 16,384 prefill with the router change | 803 / 1,160 / 1,119 tok/s | 819 / 1,166 / 1,126 tok/s |
| 3072x16384 at 1 / 128 / 512 rows | 0.66 / 1.33 / 1.31 ms | 0.31 / 0.48 / 2.03 ms |
| 16384x3072 at 32 / 64 rows | 0.42 / 0.41 ms | 0.37 / 0.60 ms |
| 1 / 9 / 128 new tokens after a 2,048-token prefix (median of five) | 120 / 182 / 424 ms | 95 / 158 / 393 ms |

[Joining the tail with the last full piece](https://github.com/shisa-ai/hipEngine/commit/3ee6424620)
left throughput unchanged at 512 and 4,096 tokens, where there was no tail. After
prefix reuse, a single new token took 126 ms instead of 57; nine or more took the
same time as before.

| Prompt tokens | Separate projections (tok/s) | Joined (tok/s) |
|---:|---:|---:|
| 513 | 655 | 685 |
| 520 | 597 | 690 |
| 700 | 577 | 774 |
| 1,025 | 815 | 832 |
| 2,049 | 905 | 913 |
| 4,105 | 910 | 941 |
| 4,600 | 899 | 951 |

A [later tail experiment](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-short-tails-Y6Y7PT.md)
combined a wider set of few-row projections with selective history packing and expert
planning changes. For 1 / 9 / 40 rows after a 2,048-token prefix, latency changed from
91.7 / 157 / 261 to 75.6 / 142 / 257 ms.

For comparison, the tuned model card reports 836 / 1,028 / 1,146 / 1,132 tok/s prefill on
repeated text at exactly 512 / 1,024 / 4,096 / 16,384 tokens. Those rates include attention
and expert changes.

## Tradeoffs and pitfalls

- **The crossover depends on shape.** The small kernel still helped at 128 rows for
  3072x16384, but it already lost at 64 rows for 16384x3072.
- **Panel layout is shared with decode.** Changing the 16-column panel layout affects both
  the WMMA prefill kernel and the integer dot-product decode path in
  [hy4-single-plane-int8-activation-panel](<./hy4-single-plane-int8-activation-panel.md>).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-short-tails-Y6Y7PT.md>), [Citation 2](<https://github.com/shisa-ai/hipEngine>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1151/hy4_dense_fp16.hip>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/KERNELS.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/model-cards/MODEL-HY4.1-FLASH.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-dense-occupancy-I4hsU4uxukIt.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-router-halves-jmOzpyTZ1naX.md>), [Citation 8](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-few-rows-ZjZQKxCIsMQV.md>), [Citation 9](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-joined-tails-kgjgBwlE2Sp5.md>), [Citation 10](<https://github.com/shisa-ai/hipEngine/commit/3ee6424620>)

## Related techniques

- [Hy4 single-plane int8 activation quantization and shared 16-column Q8 panel layout for WMMA prefill and decode](<./hy4-single-plane-int8-activation-panel.md>)
- [gfx1151 dense prefill WMMA schedules: 128/256-row Q5_K/Q6_K tiles and 256x64 NemoChonk tiles](<../gemm-gemv/gfx1151-dense-prefill-wmma-schedules.md>)
- [Tiled prefill GEMM that decodes quantized weights into shared-memory tiles](<../gemm-gemv/fused-dequant-tiled-prefill-gemm.md>)
- [T16 output-column tile-major GGUF replacement layout for decode GEMV and WMMA prefill](<./t16-output-tile-gguf-replacement-layout.md>)
- [Small-M W4A16 schedules: CTAs per SM, stage counts, stream-K off (Humming)](<../gemm-gemv/small-m-w4a16-cta-stage-schedules.md>)
- [Taller weight tiles / multi-tile waves to amortize activation reads in grouped expert GEMM](<../gemm-gemv/taller-tiles-amortize-activation-reads.md>)

<!-- END GENERATED REFERENCES -->
