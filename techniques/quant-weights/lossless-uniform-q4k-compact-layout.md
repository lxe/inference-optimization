---
id: lossless-uniform-q4k-compact-layout
name: Lossless compact Q4_K layout for matrices with uniform block factors
category: quant-weights
secondary_categories:
  - gemm-gemv
  - speculative
summary: >-
  Some GGUF files repeat one scale and one minimum across all eight sub-blocks of every
  Q4_K block. Detect this per matrix when loading, store each block's two products in
  20 bits each without rounding, and use one resident layout for INT8 verification, prefill and decode.
hardware:
  - Radeon 8060S (gfx1151)
  - Radeon Pro W7900 (gfx1100)
hardware_features:
  - INT8 WMMA with INT32 accumulation
  - 64-byte cache lines
  - wave32
model_features:
  - Q4_K blocks with one scale and minimum per 256 weights
  - DFlash2 drafter resident beside the target
  - 16-row speculative verification
models:
  - Muse-Glimmer-1.5-30B UD-Q4_K_XL
  - Muse-Glimmer-1.5-30B DFlash2 Q4_K_M
bottleneck: memory bandwidth
related:
  - t16-output-tile-gguf-replacement-layout
  - coarse-block-int8-activation-quant
  - token-tree-verification
  - confirm-work-volume-held-constant
  - int8-mma-small-batch-verify-gemm
projects:
  - project: hipengine
    status: opt-in
    date: 2026-12-29
    result: >-
      W7900, Glimmer 1.5 `fast` profile with a drafter: replacing the resident T16 tiles with
      one compact layout using FP32 products cut 42 requests from 56.826 to 54.175 s and saved
      1,362,396,672 bytes across 453 target and draft matrices. Outputs were unchanged.
  - project: hipengine
    status: opt-in
    date: 2026-12-29
    result: >-
      Exact 20-bit products saved another 333,903,616 bytes and cut 42 requests from 46.854 to
      46.368 s (46.926 to 46.317 s in reverse order), with the same outputs and 1,185 rounds.
  - project: hipengine
    status: rejected
    date: 2026-12-29
    result: >-
      Rounding the products to FP16 made each round faster but added 108 rounds: 42 requests
      took 49.650 s instead of 46.823 s, and only 9 of 42 fast outputs matched.
  - project: hipengine
    status: default
    date: 2026-12-30
    result: >-
      W7900, production Glimmer 1.5 with DFlash2: 417 compact target matrices occupied
      13,778,179,328 bytes. Strict and target-only loads keep their original layout.
lineage:
  origin: >-
    Citri stores uniform Glimmer blocks as interleaved 16-output strips with two half-precision
    factors per 256 weights. hipEngine followed that layout and replaced the rounded factors
    with exact 20-bit products, checked per matrix at load.
  credit:
    - kazuho (Citri compact layout)
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/commit/9b81ea41b8
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/generation/muse_glimmer_gguf.py
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/generation/muse_glimmer_gguf.py
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/docs/campaigns/GFX1100-GLIMMER-CITRI.md
    - https://github.com/kazuho/citri-museglimmer15-rx7900xtx/blob/0fba51e8126c7398ae5e3ded122c99764e31600a/src/compact.c
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/hipengine/quant/gguf_q4_k_uniform.py
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_uniform.h
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/docs/campaigns/GFX1100-GLIMMER-CITRI.md
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-glimmer-compact-matrix-febwdpKlOdrP.md
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-glimmer-exact20-1kWXGJMIp60T.md
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-glimmer-base-aux-qzEM0MIRAC5c.md
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-glimmer-fp16-product-vZ636xGyPZ1U.md
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-glimmer-product-reader-NaOaUBsi5DGJ.md
---

## What it does

A Q4_K block holds 256 weights in eight sub-blocks, each with its own 6-bit scale and
6-bit minimum. In the two Glimmer 1.5 files tested here, all eight pairs are equal within
every Q4_K block: 108,802,304 blocks in the target and 9,984,000 in the drafter. The
repeated values waste space, and the kernel applies eight corrections where one is enough.

The loader checks each matrix. If every block qualifies, it stores one scale product and
one minimum product per block. Other matrices keep their ordinary tiles. This is a property
of the file, not of Q4_K, so do not infer it from the format or model name.

## How it works

- **Check the weights, not the file name.** The [packer](https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/hipengine/quant/gguf_q4_k_uniform.py)
  compares all eight scale and minimum codes in every block. One mismatch rejects the matrix.
- **Store exact products.** An FP16 base times a 6-bit integer needs at most 17 significant
  bits. The packer keeps 16 fraction bits and a 4-bit biased exponent, 20 bits per product.
  The all-ones code means positive zero. If any product falls outside that exponent range
  or would lose bits, the matrix keeps its T16 tiles.
- **Align the strips.** Each strip covers 16 output columns. A 256-weight group starts with
  16 words that hold the low 16 bits of both products, followed by 32 rows of code words.
  The high four bits sit together at the end of the strip, padded to 64 bytes.
- **Apply one correction per block.** With one scale `s` and minimum `m`,
  `dot(w, x) = s * sum(q * x) - m * sum(x)`. The INT8 verifier computes `sum(x)` once per
  activation group and reuses it for every output column. See
  [coarse-block-int8-activation-quant](<../numerics/coarse-block-int8-activation-quant.md>).

| Layout | Bytes per 256 weights, before alignment |
|---|---:|
| hipEngine T16 tile | 148 |
| GGUF Q4_K | 144 |
| Compact, two FP32 products | 136 |
| Compact, original FP16 bases and 6-bit codes | 134 |
| Compact, two exact 20-bit products | 133 |
| Compact, two rounded FP16 products | 132 |

## Results

On a W7900 with Glimmer 1.5 UD-Q4_K_XL and its Q4_K_M DFlash2 drafter, replacing compact
FP32 products with [exact 20-bit products](https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-glimmer-exact20-1kWXGJMIp60T.md)
saved 333,903,616 bytes. The `fast` run took 46.368 instead of 46.854 s for 14 uncached
prompts × three runs, one request at a time, 129 greedy outputs each. Times include prefill
but exclude loading. Both layouts needed 1,185 verification rounds.

Changing the storage format preserved all 42 outputs **within each verifier**. The INT8
verifier can still produce different text from ordinary decode.

## Tradeoffs and pitfalls

- **Check the number of rounds.** [Rounding products to FP16](https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-glimmer-fp16-product-vZ636xGyPZ1U.md)
  saved one more byte per block and cut time per round from 33.024 to 32.469 ms. It also
  raised the round count from 1,185 to 1,293 and total time from 46.823 to 49.650 s.
- **Ordinary decode needs its own reader.** The first 20-bit reader slowed four warm
  ordinary generations from 16.353 to 17.741 s. [Decoding the products once per wave](https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-glimmer-product-reader-NaOaUBsi5DGJ.md)
  fixed this: 12 requests took 46.674 s, against 49.177 s with FP32 products.
- **Separate storage from arithmetic.** With a drafter attached, Glimmer's gfx1100
  `production` and `fast` loaders compact eligible matrices. Even requests that fall back
  to ordinary arithmetic must read that layout. On [gfx1151](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/generation/muse_glimmer_gguf.py), only `fast` opted
  in at v0.14.0; `production` [joined later](https://github.com/shisa-ai/hipEngine/commit/9b81ea41b8). Strict and target-only loads keep T16.
- **A halfway format lost too.** Keeping the [original FP16 bases and 6-bit codes](https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-glimmer-base-aux-qzEM0MIRAC5c.md)
  beat FP32 products (46.812 → 46.604 s) but was larger and slower than 20-bit products.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/commit/9b81ea41b8>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/generation/muse_glimmer_gguf.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/generation/muse_glimmer_gguf.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/docs/campaigns/GFX1100-GLIMMER-CITRI.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/hipengine/quant/gguf_q4_k_uniform.py>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_uniform.h>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/docs/campaigns/GFX1100-GLIMMER-CITRI.md>), [Citation 8](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-glimmer-compact-matrix-febwdpKlOdrP.md>), [Citation 9](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-glimmer-exact20-1kWXGJMIp60T.md>), [Citation 10](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-glimmer-base-aux-qzEM0MIRAC5c.md>), [Citation 11](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-glimmer-fp16-product-vZ636xGyPZ1U.md>), [Citation 12](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-glimmer-product-reader-NaOaUBsi5DGJ.md>)
- [kazuho/citri-museglimmer15-rx7900xtx](<https://github.com/kazuho/citri-museglimmer15-rx7900xtx/blob/0fba51e8126c7398ae5e3ded122c99764e31600a/src/compact.c>)

## Related techniques

- [T16 output-column tile-major GGUF replacement layout for decode GEMV and WMMA prefill](<./t16-output-tile-gguf-replacement-layout.md>)
- [Int8 decode activations with one scale per 256 values](<../numerics/coarse-block-int8-activation-quant.md>)
- [Token-tree verification over drafter top-k (DDTree)](<../speculative/token-tree-verification.md>)
- [Confirm both compared arms execute the same work volume before timing](<../methodology/confirm-work-volume-held-constant.md>)
- [INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches](<../gemm-gemv/int8-mma-small-batch-verify-gemm.md>)

<!-- END GENERATED REFERENCES -->
