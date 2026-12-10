---
id: bf16-11bit-lossless-codec-escape-cliff
name: "Lossless 11-bit BF16 weight codec hits an escape-rate cliff"
category: gemm-gemv
secondary_categories:
  - quant-weights
  - numerics
summary: "Compressing BF16 weights below the 12-bit fixed-length codec to 11 bits/weight (halving the exponent window from 16 to 8 exponents) cuts SASS decode count below 12-bit (584 vs 640 instructions via bitwise-OR decode) yet fails badly: escapes jump to 1.2-1.35% (~3.5 per 256-weight warp-step), shrinking net byte savings to 4.75%, while every exact escape handler slows H200 M=1 pooler GEMV by +17% to +157% (22.75-49.6 vs 19.5 us) and drops full-portfolio scores from 1.5438x to 1.3213x-1.3611x."
hardware:
  - "H200 SXM (sm_90a)"
hardware_features:
  - HBM3e bandwidth-bound GEMV
  - Bitwise-OR and PRMT in-register decode
  - 128-register zero-spill budget
models:
  - Muse Spark Open 816B-A42B NVFP4 (BF16 dense projections)
model_features:
  - BF16 dense weights (Shannon entropy 10.46 bits/weight)
  - 8-exponent vs 16-exponent fixed window
bottleneck: memory
related:
  - lossless-12bit-bf16-weight-codec
  - lossless-12bit-coded-bf16-gemv
  - coded-weight-exception-correction
  - entropy-coded-lossless-weights
  - lossless-codec-exactness-gates
projects:
  - project: "other:sudhendra-okc-2026"
    status: rejected
    date: 2026-11-01
    result: "H200 M=1 pooler skeleton: 12-bit baseline 19.5 us vs 11-bit dense-only 18.6 us (-4.6%), +smem-x row-parallel sparse 22.75 us (+17%), +atomic sparse 36.4 us (+87%), +register-patch escapes 49.6 us (+157%); full-portfolio 11-bit exact decoders regressed 1.5438x -> 1.3213x / 1.3537x / 1.3611x"
lineage:
  origin: "Original lossless 11-bit BF16 codec design, bitwise-OR decode ablation, and escape-handling benchmarks on NVIDIA H200 SXM dense projections (Oct 28 - Nov 1, 2026)."
  credit:
    - "Sudhendra Kambhamettu (@Sudhendra)"
  confidence: high
  source_urls:
    - "https://github.com/Sudhendra/open-kernel-challenge-2026"
---

## What it does

Because trained BF16 dense projection weights (`bf16(randn/sqrt(K))`) have a Shannon entropy of ~10.46 bits/weight, the fixed-length 12-bit lossless codec (which leaves 25% of HBM bytes behind) appears to leave another ~1.5 bits/weight on the table. Testing a bit-exact **11-bit/weight** fixed-length codec on H200 SXM establishes a sharp practical floor at 12 bits: halving the exponent window from 16 exponents to 8 pushes the out-of-window escape rate into a cliff (`1.2–1.35%`) where sparse correction costs overwhelm the tiny remaining net byte reduction (`4.75%`), even when the 11-bit dense decoder itself executes *fewer* SASS instructions than 12-bit.

## How it works

1. **Exact 11.00 bits/weight dense packing.**
   Each BF16 weight (`s | e[7:0] | m[6:0]`) is split into a verbatim low byte (`e0 | m[6:0]`, 8 bits) plus a **3-bit code**: 1 sign bit and a 2-bit pair offset spanning an **8-exponent window** (compared to a 3-bit offset spanning a 16-exponent window in the 12-bit codec). Packing a fourth 8-weight group's 3-bit codes into spare bits yields an exact `11.00 bits/weight` dense stream, paired with a 32-bit sparse escape list for weights whose exponents fall outside the 8-exponent window. The format passed bit-exact CPU and GPU roundtrip verification including escapes, `±0`, and denormals, compiling cleanly with `0` `ptxas` spills (`128` registers on `pooler M=1`).

2. **Bitwise-OR decode eliminates ALU overhead as a confound.**
   By aligning the 8-exponent window to a power-of-two base and applying an exact `2^-shift` rescaling on the output, reconstructing the high byte replaces integer `ADD` with bitwise `OR`. This made the 11-bit dense decoder **cheaper in SASS than 12-bit** (**584 vs 640 SASS instructions per 256 weights/thread**). A direct control ablation applying the same bitwise-OR trick to the 12-bit codec cut its SASS from `640 -> 592` instructions with **`0 us`** latency change—proving conclusively that decode ALU is not what slows 11-bit down.

3. **Why the escape cliff kills 11-bit.**
   - **Byte-saving collapse:** Shrinking from 16 exponents to 8 raises the out-of-window escape rate to **`1.2–1.35%`**, or roughly **`~3.5` escapes per 256-weight warp-step**. Storing 32-bit sparse escape entries eats nearly half of the theoretical `8.3%` reduction over 12-bit, leaving just **`4.75%`** net byte savings. (Widening to a 12-exponent window at `11.62 bits/weight` leaves `<= 3%` net byte savings.)
   - **Dense ceiling is already small:** Even with all escape handling compiled out completely (lossy dense-only), `M=1` pooler improved by only **`-4.6%`** (`19.5 -> 18.6 us`, far less than the `8.3%` dense byte drop), and `M=16/32` measured **`0.93–1.02x`** because multi-token projections are no longer purely weight-byte bound.
   - **Every exact escape-handling mechanism loses decisively:** Register patching, atomic sparse accumulation, and shared-memory-`x` row-parallel sparse passes all cost far more than the `0.9 us` dense-only gain.

## Why it fits the hardware and the model

On H200 SXM (`sm_90a`), HBM3e delivers high bandwidth (`4.8 TB/s`), so small-M projections (`pooler`, `unpooler`, `qkv`, `o`) complete in `5–20 us` under the 12-bit codec. At a `0.007–0.05%` escape rate (12-bit, 16-exponent window), escapes are rare enough to amortize with sub-microsecond overhead. Crossing from 16 to 8 exponents hits the shoulder of the weight exponent distribution (`1.2–1.35%` escapes), turning rare exceptions into a per-warp-step branch/scatter workload that cannot fit inside a ~1 us latency budget on Hopper.

## Results

Measured on NVIDIA H200 SXM (`sm_90a`, CUDA 13.0, Oct 28 – Nov 1, 2026):

| Variant (`pooler M=1`, 1-CTA/SM skeleton) | SASS / 256 weights/thr | Latency | Delta vs 12-bit |
|---|---:|---:|---:|
| 12-bit baseline | 640 | **19.5 us** | Reference |
| 12-bit + bitwise-OR decode control | 592 | **19.5 us** | **0.0%** (proves decode ALU not binding) |
| 11-bit dense-only (no escape corrections) | 584 | **18.6 us** | **-4.6%** (0.95x; M=16/32: 0.93–1.02x) |
| 11-bit + shared-memory-`x` row-parallel sparse escapes | — | **22.75 us** | **+17% slower** |
| 11-bit + atomic sparse escapes | — | **36.4 us** | **+87% slower** |
| 11-bit + in-register escape patching | — | **49.6 us** | **+157% slower** |

Full-portfolio dense-projection evaluation of three earlier exact 11-bit decoder implementations (2026-10-28):

| Portfolio build | Overall dense-projection speedup |
|---|---:|
| 12-bit incumbent | **1.5438x** |
| 11-bit exact decoder (3 variants) | **1.3213x / 1.3537x / 1.3611x** |

## Tradeoffs and failure modes

- **Entropy gap does not imply speedups below 12 bits.** Even though weight entropy is `10.46 bits/weight`, fixed-length sub-12-bit windows fail because the escape-rate knee sits between 8 and 16 exponents, while variable-length entropy codes (Huffman/ANS) pay lookup and prefix-sum instruction costs that exceed H200's per-weight instruction slack.
- **Intermediate window widths cannot rescue the economics.** A 12-exponent window (`11.62 bits/weight`) reduces escapes but shrinks theoretical net byte savings to `<= 3%`, smaller than fixed launch, ramp, and sparse-pass costs on `10–20 us` kernels.
- **Keep 12-bit fixed-length coding as the practical lossless floor on HBM3e GPUs.** Invest effort in dataflow (such as register-A `wgmma` at `M=32..128` or faster `prmt`+`imad` unpacks where decode actually binds) rather than pushing fixed-length BF16 compression below 12 bits.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Sudhendra/open-kernel-challenge-2026](<https://github.com/Sudhendra/open-kernel-challenge-2026>)

## Related techniques

- [Lossless fixed-length 12-bit BF16 weight codec](<../quant-weights/lossless-12bit-bf16-weight-codec.md>)
- [Lossless 12-bit coded BF16 weights streamed through weight-bound GEMVs](<./lossless-12bit-coded-bf16-gemv.md>)
- [Handling 12-bit code exceptions: in-fragment patching vs fixer warps vs epilogue](<./coded-weight-exception-correction.md>)
- [Entropy-coded lossless weight compression (DFloat11, Huffman, ANS, ZipServ, Unweight)](<../quant-weights/entropy-coded-lossless-weights.md>)
- [Exactness gates for lossless weight codecs](<../methodology/lossless-codec-exactness-gates.md>)

<!-- END GENERATED REFERENCES -->
