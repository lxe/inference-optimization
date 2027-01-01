---
id: sparse-fp8-mqa-decode-key-groups
name: Paged FP8 sparse MQA decode with 1,024-key index groups
category: attention-kernels
secondary_categories:
  - kv-cache
  - low-level-gpu
summary: >-
  Split one query's index scan across workgroups of 1,024 keys each, then divide
  the weighted value sum across lanes. With fewer page lookups and wider FP8 loads,
  NemoChonk Flash decode on gfx1151 rose from 12.40 to 15.42 tok/s after 4,096 tokens.
hardware:
  - Radeon Pro W7900 (gfx1100, dense decode comparison)
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - wave32
  - FP8 E4M3 paged KV cache with one UE8M0 scale per 128-wide block
  - 1,024-key index groups
  - lane-split value reduction
  - paged KVLiveSpans tables
models:
  - NemoChonk Nano 95B-A7B (dense decode comparison)
  - NemoChonk Flash 422B-A24B ternary GGUF (gfx1151)
model_features:
  - Flash has 32 query heads and 8 index heads; Nano has 16 and 4
  - one KV head, head_dim 256; index head_dim 128, top-k 2,048
  - FP8 E4M3 KV and indexer storage
  - dense attention below the sparse threshold
bottleneck: memory bandwidth
related:
  - fp8-mqa-wmma-paged-prefill
  - ordered-sparse-decode-three-pass-v2
  - sparse-indexer-tensor-core-scoring
  - sparse-indexer-topk-selection
  - paged-kv-page-table-ring-lookahead
  - fp8-e4m3-kv-cache
projects:
  - project: hipengine
    status: default
    date: 2026-12-24
    result: >-
      gfx1151 T-NemoChonk-Flash-422B GGUF, sparse MQA decode over FP8 paged KV: score index
      keys in groups of 1,024 instead of one workgroup per row, resolve cache rows once, read
      four codes per load, and split keys over lanes in the value sum. Per layer at 4,096
      tokens: index scores 0.63 -> 0.10 ms, attention 0.90 -> 0.14 ms (random 5-block model).
      Real model decode after 4,096 tokens 12.40 -> 15.42 tok/s; after 1 token 16.17 -> 16.18
      tok/s. Float64 reference parity passed.
  - project: hipengine
    status: default
    date: 2026-12-26
    result: >-
      W7900 NemoChonk Nano dense FP8 decode reused the sparse kernel body with 32-byte
      loads. Two rows at 160/2,048 keys: 48/461 -> 18/82 us. First and second sixths of
      a 6,000-token answer: median MTP cycle 14.87/18.19 -> 13.44/14.45 ms.
lineage:
  origin: >-
    hipEngine split the index scan for NemoChonk Flash on gfx1151 and later reused
    the attention kernel for dense NemoChonk Nano decode on gfx1100.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1151/nemochonk.hip
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/model-cards/MODEL-NEMOCHONK-FLASH.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-nemochonk-sparse-decode-TYAwoUoVAHAJ.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-nemochonk-dense-attention-1aDntVzzC1pQ.md
    - https://github.com/shisa-ai/hipEngine/commit/ac02dbee5f
---

## What it does

At single-token decode there is only one new query per request, but it may need to
score thousands of keys. NemoChonk Flash divides that scan among workgroups.
Its eight-head indexer selects the best 2,048 keys. A separate multi-query attention
(MQA) kernel gathers those rows from the paged FP8 cache. All 32 query heads share
one 256-dimensional KV head.

## How it works

- **Partition the candidate scan.** Assign workgroups to `(query, key range)` pairs,
  each scoring up to 1,024 visible keys. They write disjoint score ranges for the
  same query. Run top-k over the combined candidates, not independently per range.
- **Reuse page lookups.** Look up each selected row once for both the score and
  value passes. Read four FP8 E4M3 codes at a time, with one UE8M0 power-of-two
  scale per 128 values.
- **Split the value sum.** Each lane accumulates contributions from a subset of
  the keys. Reduce those partial sums across lanes.
- **Dense fallback.** Below the sparse threshold the layer still uses dense FP8 attention.
  The dense path later reused the attention body without the index scan. This differs
  from the [matrix-unit prefill path](<./fp8-mqa-wmma-paged-prefill.md>).

## Why it fits the hardware and the model

At 4,096 visible keys, [splitting the scan](https://github.com/shisa-ai/hipEngine/commit/ac02dbee5f)
gives four workgroups independent work for one query. Longer histories add index
workgroups while the attention kernel still reads at most 2,048 selected rows.
Reading FP8 directly avoids storing a dequantized copy.

## Results

Measured on a Radeon 8060S (`gfx1151`) with a random five-block model for per-layer timings
and the TernaryNet GGUF checkpoint for decode throughput. The comparison combines
index grouping, page lookup, load width and value reduction.

| Measurement | Before | After |
|---|---:|---:|
| Index scores per layer at 4,096 tokens | 0.63 ms | 0.10 ms |
| Attention per layer at 4,096 tokens | 0.90 ms | 0.14 ms |
| Checkpoint decode after 4,096 tokens | 12.40 tok/s | 15.42 tok/s |
| Checkpoint decode after 1 token | 16.17 tok/s | 16.18 tok/s |

The operator passed the float64 reference test. After one token, attention is dense
and the index scan does not run.

**Separate dense test on W7900.** On NemoChonk Nano, reusing the sparse attention
body without the index scan and loading 32 bytes at a time cut two-row attention from
48 to 18 µs at 160 keys and from 461 to 82 µs at 2,048 keys. The 18-prompt MTP battery
(129 outputs) took 8.16 ms/token, down from 8.40–8.52.

## Tradeoffs and pitfalls

The W7900 dense kernel passed the float64 operator test, but changing the reduction
order changed generated tokens. Teacher-forced ΔNLL was +0.00032 over 3,267 tokens
relative to the previous kernel, with a worst item of +0.0037.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1151/nemochonk.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/KERNELS.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/model-cards/MODEL-NEMOCHONK-FLASH.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-nemochonk-sparse-decode-TYAwoUoVAHAJ.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-nemochonk-dense-attention-1aDntVzzC1pQ.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/commit/ac02dbee5f>)

## Related techniques

- [Paged FP8 MQA prefill with four WMMA waves per query and shared dense tiles](<./fp8-mqa-wmma-paged-prefill.md>)
- [Three-pass ordered sparse decode: warp-tree scores, associative max-scan coefficients, staged-tile values](<./ordered-sparse-decode-three-pass-v2.md>)
- [Sparse-attention indexer scoring on tensor cores](<./sparse-indexer-tensor-core-scoring.md>)
- [GPU top-k selection for the sparse-attention indexer](<./sparse-indexer-topk-selection.md>)
- [Page-table rings with lookahead for page-size-1 paged KV](<./paged-kv-page-table-ring-lookahead.md>)
- [FP8 E4M3 KV cache with per-head, per-tensor or block scaling](<../kv-cache/fp8-e4m3-kv-cache.md>)

<!-- END GENERATED REFERENCES -->
