---
id: kv-outer-cache-sized-prefill-tiles
name: Convert each KV block once across cache-sized prefill attention tiles
category: attention-kernels
secondary_categories:
  - prefill-batching
  - kv-cache
summary: >-
  When separate matrix kernels compute scores and weighted values, size the score tile
  for the GPU cache. Loop over key/value blocks first so all query tiles can reuse one
  conversion of the cached keys and values.
hardware:
  - Radeon 8060S (gfx1151)
hardware_features:
  - hipBLASLt FP32 matrix products
  - 32 MB GPU cache
model_features:
  - grouped-query global attention with 48 query heads and 8 KV heads
  - BF16 KV cache
models:
  - Laguna S 2.1 Q4_K_M
bottleneck: memory bandwidth
related:
  - gqa-shared-flash-prefill-mma-sync
  - hybrid-custom-attention-dispatch
  - wmma-masked-v-zeroing-batch-invariance
  - target-aligned-chunked-drafter-prefill
projects:
  - project: hipengine
    status: default
    date: 2026-12-30
    result: >-
      Laguna S 2.1 on gfx1151, one global attention layer, 1,024 queries after 32,768
      synthetic history tokens: 373 ms with 4,096 keys per tile, 335 ms with 1,024,
      304–315 ms when query tiles also shared the converted KV block.
lineage:
  origin: >-
    hipEngine's Laguna implementation applies blocked online softmax across separate
    library matrix products, reusing converted KV blocks across query tiles.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/runtime/laguna_attention_hipblaslt.py
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/kernels/hip_gfx1100/attention/laguna_kv_attention.hip
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-laguna-long-attention-tiles-OLRhN6bHFfSB.md
    - https://github.com/shisa-ai/hipEngine/commit/419bdb021f
---

## What it does

Unlike [fused attention](<./gqa-shared-flash-prefill-mma-sync.md>), a sequence of library
matrix products writes scores to memory between kernels. Two choices control the traffic:
how many scores must survive until the next kernel, and how often the same KV block is
unpacked. The best query tile can be much smaller than the prompt chunk.

## How it works

1. **Count all heads in the score buffer.** With 48 query heads and FP32 scores,
   128 queries × 4,096 keys need 96 MiB. Cutting to 1,024 keys gives 24 MiB, small
   enough to fit in the Radeon 8060S's 32 MB cache. Other buffers compete for that space.
2. **Put KV on the outside of the loop.** [Pack the queries once](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/runtime/laguna_attention_hipblaslt.py).
   Gather one block of BF16 keys and values into FP32 scratch. Visit each query tile
   that can see any of those keys before replacing the block. Overwrite the scores
   with masked exponential weights. Multiply those weights by the values.
3. **Keep a running result per query and head.** Track the maximum, exponential sum
   and unnormalized weighted output. When merging a block, rescale both sums and both
   outputs to the larger maximum before adding. For a partial result with maximum `m`,
   multiply by `exp(m − max(m_old, m_block))`. Divide by the accumulated sum at the
   last visible block for each query tile. A fully masked block contributes zero.

## Results

In [alternating tests](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-laguna-long-attention-tiles-OLRhN6bHFfSB.md)
with 1,024 new tokens after a synthetic 32,768-token history, one Laguna global attention
layer took 373 ms with 4,096 keys per tile, 335 ms with 1,024, then 304–315 ms after
sharing the conversion. Both 64 and 256 queries per tile were slower than 128.

On the whole model behind 3,072 tokens, all the changes together, padding included, cut
1,024 rows from 5.15 to 4.11 s and 476 rows from 2.80 to 2.27 s. Wider query tiles of
512–2,048 rows gained nothing.

Reported relative L2 error against FP64 stayed within `1e-5` for the tested shapes.

## Tradeoffs and pitfalls

- **Budget for partial outputs.** The score buffer covers one tile, but the running
  results cover every query in the chunk. A single query tile offers no conversion reuse.
- **Pad in scratch, not in the caller's buffers.** For an incomplete tile, [copy only live rows](https://github.com/shisa-ai/hipEngine/commit/419bdb021f)
  into and out of scratch. Mask keys by absolute position and keep padded
  values finite. Padding alone let a 127-token append after 100,001 synthetic tokens use
  the blocked path, cutting whole-model time from 10.73 to 2.65 s. That test still used
  4,096 keys per tile.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/runtime/laguna_attention_hipblaslt.py>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/kernels/hip_gfx1100/attention/laguna_kv_attention.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-laguna-long-attention-tiles-OLRhN6bHFfSB.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/commit/419bdb021f>)

## Related techniques

- [FlashAttention-2-style mma.sync prompt attention sharing K/V tiles across the GQA group](<./gqa-shared-flash-prefill-mma-sync.md>)
- [Hybrid dispatch: custom attention kernel only where it wins, FA3 elsewhere](<./hybrid-custom-attention-dispatch.md>)
- [Zero masked K/V in partially visible WMMA attention tiles to keep verify rows batch-invariant](<../numerics/wmma-masked-v-zeroing-batch-invariance.md>)
- [Match drafter prompt appends to target prefill chunks](<../speculative/target-aligned-chunked-drafter-prefill.md>)

<!-- END GENERATED REFERENCES -->
