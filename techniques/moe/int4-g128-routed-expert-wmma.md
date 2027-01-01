---
id: int4-g128-routed-expert-wmma
name: INT4 group-128 routed experts on FP16 matrix units with once-per-chunk row staging
category: moe
secondary_categories:
  - quant-weights
  - gemm-gemv
  - prefill-batching
summary: >-
  Pack each token's activations once before routing to INT4 experts. On gfx1151,
  Hy4.1's gate and up projections read those rows directly for up to 1,024 tokens.
  Larger chunks run faster when the kernel first gathers packed rows in expert order.
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - FP16 WMMA with FP32 accumulation
  - INT4 group-128 weights with BF16 scales and no zero point
  - 16-row expert tiles
  - one power-of-two activation scale per 256 values
  - shared-memory row staging
models:
  - Hy4.1 Flash INT4 (gfx1151)
model_features:
  - native symmetric INT4 group-128 routed experts (gate, up, down)
  - FP8/Q8_0 dense projections
  - latent KV cache
  - decode and prompt row counts
bottleneck: compute
related:
  - mxfp4-sorted-moe-tile64
  - gfx1151-moe-tile64-live-row-gating
  - gptq-hadamard-int4-g128-experts
  - int8-mma-small-batch-verify-gemm
  - hy4-single-plane-int8-activation-panel
  - w8a16-rowtile-trunk-and-lm-head
projects:
  - project: hipengine
    status: default
    date: 2026-12-26
    result: >-
      Hy4.1 on gfx1151, 2,048 tokens: loading weights one step ahead slowed gate/up
      from 12.2 to 15.3 ms. Scheduling row groups of the same expert on the same
      output columns together cut the down projection from 6.81 to 5.51 ms.
  - project: hipengine
    status: default
    date: 2026-12-27
    result: >-
      Hy4.1 on gfx1151: staging each token once raised 4,096-token prefill from
      1,162 to 1,174 tok/s. In a separate synthetic replay with uniform routing,
      gate/up took 18.6 ms and down took 9.0 ms at 4,096 tokens. Sharing unpacked
      weights through local memory slowed both products.
lineage:
  origin: >-
    Measured in shisa-ai/hipEngine's Hy4.1 Flash INT4 support on gfx1151. The checkpoint uses
    native symmetric INT4 group-128 experts; hipEngine added the FP16 matrix-unit kernel,
    row staging and power-of-two activation scaling for it.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-expert-load-ahead-Xexz6EGcXFmo.md
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1151/int4_g128_expert.hip
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/model-cards/MODEL-HY4.1-FLASH.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-expert-rows-m3iR7WN7XE1v.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-expert-panel-HEmz0v.md
---

## What it does

Hy4.1 stores routed experts as symmetric INT4 weights with one BF16 scale per 128
weights and no zero point. During prefill a token can visit multiple experts. Pack
its activations once, then reuse them for every route. The gate and up projections
write their combined output in the layout the down projection expects.

## How it works

- **Match activations to the nibbles.** The
  [packed matrix](https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1151/int4_g128_expert.hip)
  stores `q + 8`, even weights in the low nibble and odd weights in the high nibble. Arrange
  each 32-value input as evens then odds so one 16-byte load serves both halves. Prefill
  folds offset removal and the group scale into an FP16 fused multiply-add.
- **Choose the row order.** For chunks of up to 1,024 tokens, gate/up selects rows
  from the staged copy. Larger chunks gather packed rows into expert order first.
- **16-row expert tiles.** Gate/up and down reuse the same weights across 16 rows
  routed to one expert. Both use FP16 WMMA with FP32 accumulation.
- **Power-of-two activation scale.** Stage each 256-value block with its own scale to
  keep magnitudes below 512 in FP16. This spans two 128-weight scale groups.
- **Decode path.** At small row counts, decode quantizes a 32-input group to int8 once and
  uses the int8 dot-product path; a fused gate/up variant can apply SwiGLU directly.

## Why it fits the hardware and the model

The [Hy4.1 model card](https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/model-cards/MODEL-HY4.1-FLASH.md)
reports 76.6 GB for the packed experts alone and 88 GiB for the whole model before
request allocations.

A direct read avoids copying a row for every route, but it scatters the reads across
the staging buffer. At 4,096 tokens the extra gather into contiguous FP16 tiles cost
less than those scattered reads.

## Results

On a Radeon 8060S (`gfx1151`), the [panel comparison](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-expert-panel-HEmz0v.md)
replayed packed inputs with uniform routing and took the median of seven runs. Keeping
both operands in cache yielded 18.6 + 8.9 ms, close to the shipped kernel. The no-weight-load
probe spilled 96 registers in gate/up, so it did not cleanly isolate load cost.
hipEngine rejected shared panels because loads do not limit this kernel: sharing the
unpacked weights cannot repay the added local-memory traffic and barriers.

| Measurement | Result |
|---|---:|
| 4,096 uniform tokens, gate/up + down | 18.6 + 9.0 ms |
| Shared 128-column panels, 5 waves per SIMD | 24.9 + 13.2 ms |
| Shared 128-column panels, 6 waves per SIMD | 26.1 + 13.7 ms |
| Shared 128-column panels, 8 waves per SIMD | 31.1 + 16.7 ms |

In a separate random-routing test, reading staged rows instead of copying per route
cut one layer's staging and products from 11.63 to 11.44 ms at 1,024 tokens. It slowed
them from 16.39 to 16.51 ms at 2,048 and from 29.41 to 30.46 ms at 4,096. At 4,096,
copying from packed FP16 instead of FP32 cut staging alone from 1.73 to 1.33 ms.

## Tradeoffs and pitfalls

- An asymmetric checkpoint needs a decoder that accounts for its zero points.
- In a separate [2,048-token replay](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-expert-load-ahead-Xexz6EGcXFmo.md),
  loading weights ahead barely changed down (6.81 to 6.80 ms). Scheduling row groups
  of an expert on the same output columns together instead took 5.51 ms.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-expert-load-ahead-Xexz6EGcXFmo.md>), [Citation 2](<https://github.com/shisa-ai/hipEngine>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1151/int4_g128_expert.hip>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/KERNELS.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/model-cards/MODEL-HY4.1-FLASH.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-expert-rows-m3iR7WN7XE1v.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-expert-panel-HEmz0v.md>)

## Related techniques

- [Sorted MXFP4 MoE prefill with 64-row WMMA expert chunks](<./mxfp4-sorted-moe-tile64.md>)
- [LDS-staged 64-row selected-MoE prefill with live 16-row group gating, unroll-1 VGPR cut, and next-K prefetch](<./gfx1151-moe-tile64-live-row-gating.md>)
- [GPTQ + Hadamard-128 INT4 g128 experts (Marlin-style W4A16)](<../quant-weights/gptq-hadamard-int4-g128-experts.md>)
- [INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches](<../gemm-gemv/int8-mma-small-batch-verify-gemm.md>)
- [Hy4 single-plane int8 activation quantization and shared 16-column Q8 panel layout for WMMA prefill and decode](<../quant-weights/hy4-single-plane-int8-activation-panel.md>)
- [Per-channel W8A16 dense trunk and LM head with bitwise rowtile verification](<../quant-weights/w8a16-rowtile-trunk-and-lm-head.md>)

<!-- END GENERATED REFERENCES -->
