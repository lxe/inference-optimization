---
id: fp8-prefill-reverse-key-order-subnormal-fix
name: "Reverse key-tile traversal in FP8 prefill attention to avoid attention-sink E4M3 subnormal bias"
category: attention-kernels
secondary_categories:
  - numerics
  - low-level-gpu
summary: "Walking key tiles first-to-last in an SM90 FP8 wgmma prefill attention kernel produced up
  to 1.8x higher max error and 2.9x higher mean error than FlashAttention-3 on long-context
  attention-sink inputs even with identical per-element E4M3 arithmetic, because an early sink at
  key 0 forces 64k tail weights onto E4M3's 2^-9 subnormal grid (-12.9% downward bias in P while the
  FP32 denominator sums unrounded P). Reversing key-tile order to walk last-to-first (~15 lines)
  matched FA3 error on 16 of 19 test classes (tail max error 0.00700 -> 0.003997 vs FA3 0.003927)
  and ran 0.34 ms/chunk faster (70.68 vs 79.10 ms/chunk FA3)."
hardware:
  - "H200 SXM (sm_90a)"
  - "8x H200 SXM (sm_90a) NVLink node"
hardware_features:
  - "FP8 E4M3 wgmma (QGMMA)"
  - "online softmax with ex2.approx and FP32 accumulation"
models:
  - "Muse Spark Open 816B-A42B NVFP4 + Muse-Spark-Open-DFlash2 drafter"
model_features:
  - "FP8 E4M3 KV cache"
  - "head dim 64"
  - "long prompts (64k-74k tokens) with attention sinks at early positions"
  - "16 full-attention + 46 SWA layers"
bottleneck: quality
related:
  - fp8-wgmma-attention-sm90
  - fp8-softmax-probabilities-for-pv-mma
  - match-reference-rounding-points
  - lazy-online-softmax-rescaling
  - mufu-ex2-bound-hd64-attention
  - hybrid-custom-attention-dispatch
  - conditional-o-rescale-skip
projects:
  - project: other:sudhendra-okc-2026
    status: adopted
    date: 2026-11-19
    result: "1x H200 mean over 4.5 cold 16k chunks (46 SWA + 16 full layers): reverse-order FP8
      prefill kernel ran in 70.68 ms vs 79.10 ms FA3 (-8.43 ms/chunk) and 71.38 ms forward-order
      (-0.34 ms); on 64k attention-sink tail inputs, max |err| vs FP64 dropped 0.00700 -> 0.003997
      (mean 0.00151 -> 0.000515), matching FA3 (0.003927 / 0.000514) to 4 significant digits on 16
      of 19 test classes; lazy-max (+8.00 ms + NaN) and exact bit-exp2 (-3.67 to -18.05 ms slower)
      rejected in the same kernel"
lineage:
  origin: "Base SM90 FP8 prefill attention kernel derived from Apache-2.0 Open Kernel Challenge
    kernel-track code (vjeux/okc-2026), matching FlashAttention-3's FP8 softmax formulation;
    root-cause subnormal-bias diagnosis, 15-line reverse-key-tile fix, and Hopper softmax ablations
    are original from the Open Kernel Challenge 2026 serving track."
  credit:
    - "Sudhendra Kambhamettu (@Sudhendra)"
    - "vjeux/okc-2026 (Apache-2.0 base FP8 prefill kernel)"
    - "Tri Dao and FlashAttention-3 authors"
  confidence: high
  source_urls:
    - https://github.com/Sudhendra/open-kernel-challenge-2026
    - https://github.com/vjeux/okc-2026
    - https://arxiv.org/abs/2407.08608
---

## What it does

Custom SM90 FP8 `wgmma` prefill attention kernels can beat stock FlashAttention-3 (FA3) on long-context prefill (**70.68 vs 79.10 ms** across 62 layers per 16k cold chunk on H200, dispatched at `>= 1,024` query rows). However, even when a custom kernel matches FA3's per-element FP8 arithmetic identically—`P = ex2.approx(s * c - (m * c - 8))`, E4M3 round-to-nearest `satfinite`, FP32 row sum of unrounded `P`, and FP32 output rescaling—traversing key tiles **first-to-last** creates up to **1.8x higher max error** and **2.9x higher mean error** than FA3 on long-context inputs with attention sinks at key 0.

Reversing the key-tile loop to walk **last-to-first** (matching FA3's backward key-block schedule) eliminates the systematic E4M3 subnormal rounding bias on long tails, matching FA3's error to 4 significant digits across **16 of 19** adversarial and synthetic test classes while running **0.34 ms/chunk faster** than forward order.

## How it works

The numerical failure comes from how online softmax interacts with E4M3's limited exponent range when a large logit sits at position 0 (the standard LLM attention sink):

1. **Why first-to-last fails on attention sinks.** Suppose an attention sink at key 0 sits `15.8` binades above `64k` tail keys. Walking key tiles first-to-last sets the running row maximum `m` to the sink's logit on tile 0. Every subsequent tail key is then exponentiated relative to that global max:
   ```text
   P_unrounded = 2^(8 - 15.8) = 0.00449
   ```
   When packed to FP8 E4M3 for the `PV` `wgmma`, `0.00449` falls into E4M3's subnormal range (grid spacing `2^-9 = 0.001953`), rounding down to **`0.00391`**—a systematic **-12.9% downward bias** on every single tail key in `P * V`. Meanwhile, the softmax denominator `l` accumulates the *unrounded* FP32 `0.00449`. Across 64k tail keys, that systematic numerator/denominator mismatch accumulates into a large output bias.
2. **Why last-to-first fixes it (~15 lines).** Reversing the key-tile loop processes the newest (causal boundary) tile first and walks backward toward tile 0:
   - All 64k tail keys are quantized against their *own* local maximum first, keeping their `P` values in normal E4M3 where rounding is unbiased and fine-grained.
   - When tile 0 (the attention sink) finally arrives on the last iteration, `m` jumps up once, and the already-accumulated tail `O` and `l` are rescaled cleanly in **FP32** without ever re-quantizing tail probabilities through E4M3 subnormals.
3. **Dispatch threshold.** Dispatch the custom reverse-order FP8 kernel when query rows `>= 1,024` (below 1,024 rows, SMs stay underfilled and stock FA3 wins).

The same last-to-first traversal principle also applies to FP8 paged verify attention: applying last-to-first tile traversal in the 62-layer FP8 verify prefix kernel cost only ~0.1 ms at batch 32 relative to forward order while keeping worst-case full-layer error within **1.0008x** of stock FA3 across 64 configs and a 20-seed adversarial suite.

## Why it fits the hardware and the model

LLM prompts exhibit strong attention sinks at position 0 (BOS and system-prompt tokens), especially at 64k–74k context lengths. Because Hopper's native FP8 `wgmma` requires `P` in E4M3 (only 4 exponent bits, smallest normal `2^-6`, subnormal step `2^-9`), online softmax order is not merely an algebraic permutation—it determines whether tens of thousands of tail probabilities quantize as normal FP8 numbers or collapse into biased subnormals. Reversing the tile loop fixes the exponent frame at zero extra instruction cost and naturally handles the causal boundary tile first, leaving interior tiles branch-free.

## Results

**Timing (1x H200 SXM, mean over 4.5 cold 16k chunks across 46 SWA + 16 full layers):**

| Kernel / Variant | Time per 16k Chunk | Delta vs FA3 | Notes |
|---|---|---|---|
| Stock FA3 | **79.10 ms** | baseline | Last-to-first, 160-key blocks |
| Custom FP8 prefill (forward key order) | **71.38 ms** | **-7.72 ms** | Up to 1.8x max / 2.9x mean error on sinks |
| **Custom FP8 prefill (reverse key order)** | **70.68 ms** | **-8.43 ms** (**-0.34 ms** vs forward) | Matches FA3 error on 16/19 classes; adopted |
| Lazy max rescaling (`P` up to 464) | **79.06 ms** (vs 71.06 ms ctrl) | **+8.00 ms slower** | Rejected: serial 32-deep FADD chain + NaN on large logits |
| Exact bit-manipulation `exp2` (`n = 8 / 16 / 24 / 32` of 64 scores) | **75.31 / 80.01 / 85.40 / 89.69 ms** (vs 71.64 ms ctrl) | **+3.67 to +18.05 ms slower** | Rejected: 8 inst vs 2 (`FFMA+MUFU`), issue/latency-bound |

**Accuracy vs FP64 reference (1x H200 SXM, max `|err|` and mean `|err|`):**

| Test Case | Stock FA3 | Forward Key Order | Reverse Key Order | Reverse / FA3 |
|---|---|---|---|---|
| `tail_g15.8_1k_h64k` | **0.003927** (`0.000514`) | **0.00700** (`0.00151`) | **0.003997** (`0.000515`) | **1.018x** |
| `tail_g17.8_1k_h64k` | **0.004039** (`0.000819`) | **0.005971** (`0.00111`) | **0.004094** (`0.000819`) | **1.014x** |
| `growing_full_1k_h16k` | **0.04176** | **0.05117** | **0.04176** | **1.000x** |
| `rand_full_2k_h30k` | **0.03044** | **0.03297** | **0.03044** | **1.000x** |

Across all 19 adversarial and synthetic classes, reverse key order matched FA3 to 4 significant digits on 16 classes; the remaining **1.4–2.2%** difference on 3 classes came solely from key-block width (128 keys vs FA3's 160 keys).

## Tradeoffs and failure modes

- **Random Gaussian tests will not catch this bug.** Standard unit tests with i.i.d. Gaussian `Q/K/V` show only a tiny gap (`0.03297` vs `0.03044`) and easily pass loose tolerances. You must include long-context attention-sink fixtures (a strong early logit 14–18 binades above 64k tail keys) to expose E4M3 subnormal bias.
- **Sinks at the *end* of a sequence would invert the bias.** Reverse order works because real LLM attention sinks sit at the start of the prompt (BOS / system prompt). Synthetic tests with a dominant outlier at the very last key would see the symmetric effect.
- **Lazy max rescaling fails both speed and accuracy on Hopper FP8 `d=64`.** Allowing `P` up to `464` and rescaling only on row-sum overflow inserted a 32-deep FADD dependency chain ahead of E4M3 packing (**+8.00 ms slower**), produced **NaN** on large logits, and worsened error across 5 classes (`rand_full` **0.0437 vs 0.0304**, `peaked` **0.101 vs 0.068**) because the row maximum itself landed in `(256, 464]` and suffered rounding instead of staying exact at `256`.
- **Replacing `MUFU.EX2` with exact bit-manipulation `exp2` loses on Hopper `d=64`.** Even an inexact 2-instruction Schraudolph `FFMA+IMAD` stand-in (max error 0.6–1.1) capped out at 4.58–5.12 ms saved, while an exact 16-entry shared-memory threshold table cost 8 instructions per score vs 2 for `FFMA + MUFU.EX2`, regressing latency at every split (**-3.67 to -18.05 ms slower**) because the loop is instruction-issue/latency bound.
- **Dispatch threshold matters.** Below 1,024 query rows, the custom prefill kernel underfills Hopper's 132 SMs and should fall back to FA3.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Sudhendra/open-kernel-challenge-2026](<https://github.com/Sudhendra/open-kernel-challenge-2026>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](<https://arxiv.org/abs/2407.08608>)

## Related techniques

- [FP8 attention on Hopper via wgmma (QGMMA), not emulated FP8 mma.sync](<./fp8-wgmma-attention-sm90.md>)
- [FP8 (E4M3) softmax probabilities for the PV MMA: range scaling and packing](<../numerics/fp8-softmax-probabilities-for-pv-mma.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<../numerics/match-reference-rounding-points.md>)
- [Lazy online-softmax rescaling with a stale max](<../numerics/lazy-online-softmax-rescaling.md>)
- [MUFU ex2 throughput ceiling for head-dim-64 FP8 attention](<./mufu-ex2-bound-hd64-attention.md>)
- [Hybrid dispatch: custom attention kernel only where it wins, FA3 elsewhere](<./hybrid-custom-attention-dispatch.md>)
- [Skip the O rescale when no row max grew](<./conditional-o-rescale-skip.md>)

<!-- END GENERATED REFERENCES -->
