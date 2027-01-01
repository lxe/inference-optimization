---
id: one-pass-prefill-attention-selected-history
name: One-pass FP16 prefill attention with local-memory queries and selected history
category: attention-kernels
secondary_categories:
  - prefill-batching
  - model-specific
summary: >-
  Fuse attention scores, softmax and the weighted value sum without storing a score
  matrix. When each token selects different keys, group heads of one token instead
  of queries of one head. On gfx1151 this kernel took 2.69 ms for 512 Hy4.1 queries
  at 16K depth after changes to query staging and softmax, down from 3.73 ms.
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - wave32
  - FP16 WMMA with FP32 accumulation
  - local memory query staging
  - 192-register budget
  - lane-split softmax
  - no stored score matrix
  - 512-row attention pieces
models:
  - Hy4.1 Flash INT4 (gfx1151)
  - Hy4 family (gfx1151)
model_features:
  - sliding-window, shared-history and per-token selected-history attention
  - latent key/value width 512 and key width 576
  - 4-token history groups
  - 511 selected history groups past 2,048 positions
  - separate compact score/value path from position 6,144
bottleneck: compute
related:
  - hy4-positive-group-sparse-history
  - sparse-attention-tensor-core-prefill
  - gfx1151-wmma-flash-prefill-16q2kv-d256
  - fixed-fragment-index-scratch-free-attention
  - hybrid-custom-attention-dispatch
  - attention-prologue-load-hoisting
  - gfx11-wmma-qsa-sparse-dense-prefill
projects:
  - project: hipengine
    status: default
    date: 2026-12-26
    result: >-
      Hy4.1 on gfx1151: staging queries in local memory, using 16 waves and splitting
      softmax across lanes cut 512-row sliding attention from 2.03 to 1.50 ms and shared
      attention from 2.60 to 2.25 ms. Prefill rose from 1,018 to 1,050 tok/s at 4,096
      tokens. Loading operands in only half the lanes produced NaNs.
  - project: hipengine
    status: default
    date: 2026-12-26
    result: >-
      In a separate global attention path, reading selected rows directly from position
      6,144 changed prefill from 405.8 to 407.5 tok/s at 4,105 tokens and from 318.6 to
      360.9 at 16,393. A cold 193,297-token prompt ran at 276 tok/s. Starting at
      position 2,048 slowed short prompts.
  - project: hipengine
    status: default
    date: 2026-12-27
    result: >-
      Hy4.1 on gfx1151: the unrolled window kernel took 1.10 ms instead of 1.50 ms.
      Streaming queries plus a new softmax cut selected-history attention from 3.73
      to 2.69 ms. A later four-tile variant with interleaved rows saved 5% of a stage
      that accounted for 6% of prompt time. hipEngine kept the simpler kernel.
lineage:
  origin: >-
    hipEngine adapted online softmax to Hy4.1 prefill on gfx1151. Its implementation notes
    cite textiles PR 22 and Quat3rnion/hy41-flash as design references. The one-pass
    score/softmax/value kernel, local-memory query staging and selected-history ranking are
    hipEngine changes for the model's sliding, shared and selected-history attention.
  credit:
    - textiles PR 22 and Quat3rnion/hy41-flash (design references)
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-attention-half-lanes-DFTKkhR0Pd7q.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-selected-four-tiles-VJFiM7.md
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1151/attention/hy4_fused.hip
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/model-cards/MODEL-HY4.1-FLASH.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-attention-16-waves-b105bpaizpdR.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-selected-queries-NsiZs4.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-sparse-prefill-XDp6QIV4pWLv.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-window-attention-HgzbW5.md
    - https://github.com/shisa-ai/hipEngine/commit/46f6b36690
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/runtime/hy4_attention.py
---

## What it does

Hy4.1 splits prefill attention into pieces of up to 512 queries. Its [fused kernels](https://github.com/shisa-ai/hipEngine/commit/46f6b36690)
read FP16 tiles and accumulate in FP32. Online softmax lets each tile update the
output directly, eliminating a write and a read of the score matrix. Which queries
share a workgroup depends on whether they can reuse the same keys.

## How it works

- **Start with the sink.** Initialize the running maximum to the head's sink logit,
  the denominator to one and the weighted value sum to zero. Rescale both sums when
  a new key raises the maximum. The sink contributes mass but no value vector.
- **Shared keys: split queries.** In the [shared-history kernel](https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1151/attention/hy4_fused.hip),
  one workgroup handles 64 queries of one head. Sixteen waves each score 16 keys per
  round, exchange probabilities in local memory and accumulate 32 output channels each.
  Staging queries in local memory leaves more registers for those accumulators.
  Lanes split each row's softmax reduction.
- **Fixed window: fit one round.** For sliding attention, the later 32-query layout
  gives each of nine waves four key tiles. Fitting the whole window in one round
  avoids the three rounds needed by the original 64-query layout.
- **Different keys per token: split heads.** A [separate indexer](<./hy4-positive-group-sparse-history.md>)
  ranks completed groups with FP16 products. One workgroup covers one token and 32 heads
  with eight waves. The heads share 511 groups plus the visible part of the current
  group. Stream query fragments through space reused for probabilities instead of
  keeping a separate 36 KiB query copy.

The [compact score/value path](https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/runtime/hy4_attention.py)
has a separate dispatch threshold. It starts reading selected rows directly at
position 6,144. The model's selection budget applies earlier, after 2,048 positions.

## Results

Measured on a Radeon 8060S (`gfx1151`) with Hy4.1 Flash INT4.

| Measurement | Before | After |
|---|---:|---:|
| 512-row sliding / shared attention | 2.03 / 2.60 ms | 1.50 / 2.25 ms |
| Whole 4,096-token prefill | 1,018 tok/s | 1,050 tok/s |
| Window attention, nine waves and then loop unrolling | 1.50 ms | 1.23 → 1.10 ms |
| Window changes, 4,096-token prefill | 1,085 tok/s | 1,102 tok/s |
| Window changes, 16,384-token prefill | 1,055 tok/s | 1,079 tok/s |
| Selected-history attention, streaming and then softmax changes | 3.73 ms | 2.92 → 2.69 ms |
| Whole 4,096-token prefill with selected-history and block-gate changes | 1,049 tok/s | 1,069 tok/s |
| Whole 16,384-token prefill with selected-history and block-gate changes | not reported | 1,034 tok/s |
| Compact path from position 6,144, prompt of 4,105 tokens | 405.8 tok/s | 407.5 tok/s |
| Compact path from position 6,144, prompt of 16,393 tokens | 318.6 tok/s | 360.9 tok/s |

The [selected-history comparison](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-selected-queries-NsiZs4.md)
used 512 queries at 16K depth with groups selected from text (median of five).
Streaming alone took 2.92 ms. Changing softmax alone took 4.25 ms; together the
changes took 2.69 ms. The whole-prompt runs also changed the [block gate](<../model-specific/hyper-connection-fusion.md>).

## Tradeoffs and pitfalls

- **Check for register spills.** Local-memory queries with eight waves spilled 185 registers
  and took 1.99 / 2.57 ms for sliding / shared attention. Limits of 144 and 256 registers
  were also slower than 192.
- **All lanes must supply operands.** Loading FP16 WMMA inputs only in the lower 16
  lanes produced NaNs. The instruction reads all 32 lanes, even when fragments look
  redundant.
- **Selected-history variants interact.** In a [later kernel-only test](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-selected-four-tiles-VJFiM7.md),
  the shipped kernel took 2.74 ms. Four key tiles per wave took 3.05 ms and interleaved
  history rows 2.76 ms, but both together took 2.61 ms. hipEngine rejected the combination
  because that stage accounted for only 6% of prompt time. In the streaming test,
  limits of 10 and 12 waves per SIMD led to register spills (3.97 and 4.76 ms).
- **Check masked data as well as scores.** Zero out unused value rows when scratch
  may be uninitialized. A zero probability multiplied by a NaN still produces a NaN.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-attention-half-lanes-DFTKkhR0Pd7q.md>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-selected-four-tiles-VJFiM7.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1151/attention/hy4_fused.hip>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/KERNELS.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/model-cards/MODEL-HY4.1-FLASH.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-attention-16-waves-b105bpaizpdR.md>), [Citation 8](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-selected-queries-NsiZs4.md>), [Citation 9](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-sparse-prefill-XDp6QIV4pWLv.md>), [Citation 10](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-window-attention-HgzbW5.md>), [Citation 11](<https://github.com/shisa-ai/hipEngine/commit/46f6b36690>), [Citation 12](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/runtime/hy4_attention.py>)

## Related techniques

- [Hy4 sparse history with top-511 four-token groups and a live tail](<./hy4-positive-group-sparse-history.md>)
- [Tensor-core prefill attention over indexer-selected sparse KV rows](<./sparse-attention-tensor-core-prefill.md>)
- [gfx11 WMMA causal flash prefill for 16Q/2KV/D256 with two-wave D256 split and LDS QK partial exchange](<./gfx1151-wmma-flash-prefill-16q2kv-d256.md>)
- [Static WMMA fragment indexing to avoid per-thread scratch](<./fixed-fragment-index-scratch-free-attention.md>)
- [Hybrid dispatch: custom attention kernel only where it wins, FA3 elsewhere](<./hybrid-custom-attention-dispatch.md>)
- [One-pass attention prologue: issue every sequence-independent load at kernel entry](<./attention-prologue-load-hoisting.md>)
- [gfx11 WMMA QSA sparse/dense prefill attention with block-union sparse packing](<./gfx11-wmma-qsa-sparse-dense-prefill.md>)

<!-- END GENERATED REFERENCES -->
