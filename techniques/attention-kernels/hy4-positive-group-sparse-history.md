---
id: hy4-positive-group-sparse-history
name: Hy4 sparse history with top-511 four-token groups and a live tail
category: attention-kernels
secondary_categories:
  - low-level-gpu
  - model-specific
summary: "Score completed four-token groups with a weighted sum of positive query-key dot products.
  Keep the 511 highest-scoring groups plus the live tail. The original prefill masks excluded
  tokens; the fused path consumes the selected groups directly."
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - wave32
  - shared-memory bitonic sort
  - shared keep bitmap
  - templated group-count sort (N=512/1024/2048/4096)
  - compact gather
  - FP32 attention kernels with FP16 WMMA prefill operands
models:
  - Hy4.1 Flash INT4 (gfx1151)
  - Nace Hy4 Flash (Q4_K_M, gfx1151)
  - Hy4 family with 4-token compressor groups and 16 index heads / 128-dim keys
model_features:
  - grouped/compressed KV history; each completed group represents 4 tokens
  - 16 index query heads, 128-dim index keys
  - original bitonic sort up to 16,384 positions; Hy4.1 radix selection beyond that
  - top-511 groups = 2044 tokens plus live tail; selected token count is bounded independently of context length
  - queries attend to selected history plus local/recent tail
bottleneck: compute
related:
  - one-pass-prefill-attention-selected-history
  - sparse-attention-tensor-core-prefill
  - latent-sparse-attention-clustered-buckets
  - qwen-sparse-attention-qsa
  - sparse-indexer-topk-selection
  - interior-tile-mask-elision
  - sort-free-small-k-topk-multiblock-softmax
  - two-token-per-cta-longest-tiles-first-prefill-gqa
projects:
  - project: hipengine
    status: default
    date: 2026-12-14
    result: >-
      gfx1151 Nace Hy4 Flash Q4_K_M, greedy, FP32 cache, concurrency 1, no speculation, context
      2304, depths 2048, 33 outputs, 3 repeats, execution-profile fast: prefill 26.69 -> 199.47
      tok/s, decode 165.87 -> 69.53 ms/token (6.03 -> 14.38 tok/s); first 30/33 greedy outputs
      matched the reference, differing at output 31; selection/mask/gather tested at boundaries,
      ties and positions 8702 and 16383, with live checks at 2047-2049, reset, repeated public
      generation and all 12 sparse layers; kept as production feature, but end-to-end delta is
      confounded with faster projections and device-side session work and is not isolated to
      sparse history
  - project: hipengine
    status: default
    date: 2026-12-27
    result: >-
      Hy4.1 on gfx1151: scoring spans of 1,024 groups and selecting by radix threshold
      cut time per layer for 512 queries from 0.86 to 0.44 ms at 16,384 positions
      and from 5.36 to 2.80 ms at 122,880. The selected groups matched even on ties.
  - project: hipengine
    status: default
    date: 2026-12-26
    result: >-
      Hy4.1 on gfx1151: packing history once per chunk used 2 MiB plus 64 bytes per
      position of scratch. Prefill rose from 1,013 to 1,021 tok/s at 4,096 tokens,
      962 to 965 at 32,768 and 856 to 879 at 131,072. In a separate test, reading
      selected rows directly from position 6,144 raised 16,393-token prefill from
      318.6 to 360.9 tok/s.
lineage:
  origin: >-
    Original to hipEngine's gfx1151 Hy4 device session. The sparse-history kernels rank completed
    four-token compressor groups, keep a fixed top-511 group budget plus the live tail, mask
    prefill scores with a shared keep bitmap and gather compact decode keys; the mechanism is
    specific to Hy4's 4-token grouped history and 16-head 128-dim keys.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-sparse-prefill-XDp6QIV4pWLv.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-history-scoring-KN6KxHtKQk3Z.md
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1151/hy4_glue.hip
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-history-index-I8tTtqECUpTB.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-history-selection-cvIy8SkyLHPF.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-history-per-chunk-xqKHGyMwpTBa.md
---

## What it does

Hy4 scores one compressed key for every four completed tokens. Each query attends to
at most 511 winning groups (2,044 tokens) plus the visible part of its current group.
The index scan grows with context, but the number of values read by compact attention
stays bounded.

## How it works

1. **Score completed groups.** For each query, consider only groups completed before
   its position, even when later keys in the same prefill chunk are already in the cache.
   Across 16 heads, compute `score(g) = sum_h max(dot(q_h, k_g), 0) * w_h`, where
   `k_g` is the group key and `w_h` is the query's weight for head `h`.
2. **Break ties by position.** Prefer higher scores, then earlier groups. The original
   GPU implementation used a shared-memory bitonic sort with 512, 1,024, 2,048 or
   4,096 entries.
3. **Apply the selection.** In the original prefill path, a bitmap masks excluded
   groups before softmax. Decode gathers the selected keys and the visible tail into
   a compact sequence.

### Longer histories on Hy4.1

The original bitonic sort needed a host fallback beyond 16,384 positions. Hy4.1
finds the threshold on the GPU. It reads each score row once for up to 4,096 groups.
Beyond that, a sample supplies a lower bound for a second pass. Ties can force a
full threshold search. The [fused attention kernel](<./one-pass-prefill-attention-selected-history.md>)
reads the selected groups in position order.

## Results

On Hy4.1, scoring and selection for 512 queries in one layer fell from 0.86 to
0.44 ms at 16,384 positions and from 5.36 to 2.80 ms at 122,880. Separately,
[reading selected rows directly](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-sparse-prefill-XDp6QIV4pWLv.md)
from position 6,144 raised prefill from 318.6 to 360.9 tok/s at 16,393 tokens.
Starting at position 2,048 slowed short prompts.

Measured on gfx1151 (Radeon 8060S), Nace Hy4 Flash Q4_K_M, greedy, FP32 cache, concurrency 1, no
speculation, context 2304, depths 2048, 33 outputs, 3 repeats, execution-profile fast, same prompt
IDs and one warmup per path:

| Path | Prefill (tok/s) | Decode (ms/token) | Decode (tok/s) |
| --- | ---: | ---: | ---: |
| Host session | 26.69 | 165.87 | 6.03 |
| Device session with sparse history | 199.47 | 69.53 | 14.38 |

The first 30 of 33 greedy outputs agreed with the reference; the paths differed at output 31.

Component validation covered selection, mask and gather at boundaries, tied scores, and positions
8,702 and 16,383; live checks covered finite logits and teacher tokens at 2,047-2,049, reset,
repeated public generation and all 12 sparse layers. Those checks passed. The session
comparison also includes faster projections and moving session work to the GPU.

## Tradeoffs and pitfalls
- **Bound the selection workspace.** In Hy4.1, beyond 65,536 tokens the indexer scores
  and selects 128 queries at a time in one reusable buffer. At 122,880 tokens, smaller
  pieces of 64 and 32 queries took 2.89 and 3.54 ms per 512 queries versus 2.55 ms for 128.
- **Sliding-history capacity matters.** Reserve enough sliding history for the first query before
  writing an entire prompt chunk; a window-sized ring can otherwise overwrite keys before that
  query reads them.
- **Keep the deterministic ordering.** Score only completed groups, break ties by earlier group
  position, and keep the 511-group budget plus live tail; changing any of these changes the
  selected set and can alter outputs.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-sparse-prefill-XDp6QIV4pWLv.md>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-history-scoring-KN6KxHtKQk3Z.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1151/hy4_glue.hip>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/KERNELS.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-history-index-I8tTtqECUpTB.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-history-selection-cvIy8SkyLHPF.md>), [Citation 8](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-history-per-chunk-xqKHGyMwpTBa.md>)

## Related techniques

- [One-pass FP16 prefill attention with local-memory queries and selected history](<./one-pass-prefill-attention-selected-history.md>)
- [Tensor-core prefill attention over indexer-selected sparse KV rows](<./sparse-attention-tensor-core-prefill.md>)
- [Latent Sparse Attention with clustered buckets in a learned index space](<./latent-sparse-attention-clustered-buckets.md>)
- [Qwen Sparse Attention (QSA): pooled-key indexer plus split-KV attention over selected cells](<../model-specific/qwen-sparse-attention-qsa.md>)
- [GPU top-k selection for the sparse-attention indexer](<./sparse-indexer-topk-selection.md>)
- [Interior-tile classification and bounds-form masking](<./interior-tile-mask-elision.md>)
- [Sort-free small-k top-k/top-p sampler with multi-block vocabulary softmax](<../sampling/sort-free-small-k-topk-multiblock-softmax.md>)
- [2-token-per-CTA GQA=16 prefill attention with longest-tiles-first CTA scheduling](<./two-token-per-cta-longest-tiles-first-prefill-gqa.md>)

<!-- END GENERATED REFERENCES -->
