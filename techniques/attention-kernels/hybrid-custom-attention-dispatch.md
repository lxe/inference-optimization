---
id: hybrid-custom-attention-dispatch
name: "Hybrid dispatch: custom attention kernel only where it wins, FA3 elsewhere"
category: attention-kernels
secondary_categories:
  - methodology
summary: Route only the shapes where a custom attention kernel measurably beats the library kernel
  (FA3, FA2) to it, using an exact shape predicate, and fall through to the library everywhere else,
  so a kernel tuned for decode cannot regress long-context batched verify or other shapes.
hardware:
  - Radeon 8060S (gfx1151)
  - H200 (sm_90a)
  - RTX 3090 (sm_86)
  - Radeon Pro W7900 (gfx1100)
hardware_features: []
model_features:
  - paged FP8 KV with page size 1
  - GQA 8
  - sliding and full attention layers
  - speculative verify blocks
models:
  - Gemma 4 26B-A4B UD-Q4_K_XL
  - Qwen4-35B-A3B UD-Q4_K_XL
  - Muse Spark challenge model
  - Qwen3.8-27B
  - Qwen3.5-35B-A3B PARO
bottleneck: other
related:
  - shape-based-attention-launch-planner
  - device-dependent-attention-tile-shapes
  - fa3-split-count-override
  - int8-qk-sageattention-prefill
  - verify-attention-negative-results
  - fused-split-merge-epilogue
projects:
  - project: muse-kernel
    status: experimental
    date: 2026-10-27
    result: PostTrainLLM attention board 1.0564x with broad custom dispatch (verify b16/b32 at
      0.553x/0.537x) -> 1.2804x with the narrow predicate; single-request sliding decode 2.05x
  - project: other:hyperqwen
    status: opt-in
    date: unknown
    result: int8-QK prefill attention 1.27x FA2 at 4k, 1.35x at 51k on RTX 3090; FA2 kept for every
      other shape
  - project: hipengine
    status: default
    date: 2026-05-16
    result: "W7900 gfx1100 Qwen3.5-35B-A3B PARO: forced AOTriton lost 3.5-16.7% at 32-256 prompt
      tokens and won +6.4%/+37.6%/+255.7% at 512/1024/4096; threshold 512 avoided short-prompt
      regressions and delivered +6.8% at 512/128 and +253.9% at 4096/128"
  - project: hipengine
    status: default
    date: 2026-12-23
    result: >-
      gfx1151 Qwen3.8-27B Q4_K_M resumed prefill after 5,500 cached tokens: switching
      from native HIP to AOTriton cut time including the output head from 647 to 271 ms
      for 8 new rows, 2,693 to 307 for 64 and 9,802 to 512 for 256 (best of 2–3).
      Final-token top-1 matched in 30/30 comparisons; KL ranged from 1e-9 to 4.5e-4.
  - project: hipengine
    status: default
    date: 2026-12-22
    result: >-
      gfx1151 Qwen3.6-35B-A3B UD-Q4_K_M, single BF16 request: WMMA flash attention
      cut server prefill from 126.8 to 123.6 ms at 50 tokens, 269.4 to 247.5 at 250
      and 478.3 to 386.8 at 490 (interleaved, median of 10).
lineage:
  origin: PostTrainLLM's Open Kernel Challenge attention submission (public repo posttrainllm), which
    documents the narrow-dispatch rule; the same pattern appears in ScrashOff's OKC
    kernels, in HyperQwen's int8 prefill patch, and in hipEngine's prompt-length-thresholded
    native-vs-AOTriton full-attention prefill selection.
  credit:
    - PostTrainLLM
    - ScrashOff
    - syv-ai (HyperQwen)
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-29-gemma4-short-prefill-CewnSKpyY5II.md
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-qwen4-short-prompt-pieces-Ymdc3AAIG6vT.md
    - https://github.com/PostTrainLLM/posttrainllm
    - https://github.com/ScrashOff/okc-muse-kernels
    - https://github.com/syv-ai/HyperQwen
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/reference/PREFILL.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-23-prefill-short-chunk-attention-Oie49o0unDoO.md
    - https://github.com/shisa-ai/hipEngine/commit/2d6409314
---

## What it does

A custom attention kernel is usually written for one regime (batch-1 decode, short sliding windows, a page size
of 1) and is slower than a mature library kernel outside it. A broad switch that sends every call to the custom
kernel turns local wins into board-level or end-to-end regressions. Hybrid dispatch keeps the library kernel as the
default and adds a shape predicate: only calls whose page size, GQA ratio, scales, q_len, batch and layer type are
in the measured winning set go to the custom kernel.

## How it works

PostTrainLLM's accepted mechanism on the Muse Spark attention board (H200) is a paged GQA split-K kernel with live
cache metadata, every legal key, FP32 online softmax and split reduction; FP8 Q/K/V convert losslessly to BF16 and
probabilities stay BF16 (finer than FA3's FP8 probability operands). Dispatch sends only two shape classes to it:

- one-token decode, and
- single-request sliding-window verify,

and only when page size = 1, GQA ratio = 8 and scales are unit. FA3 handles everything else, including batched
long-context verify. The predicate is a few integer compares on the call's metadata, made on the host before launch.

The same idea in other places:

- ScrashOff's Triton decode attention timed twelve configs under CUDA graphs per shape and kept one only if it ran
  under 0.97x of FA3's time; full V16 stayed on FA3 (237 vs 205 us).
- HyperQwen's `PREFILL_ATTN=int8` branch fires only for single-request prefill chunks on the exact serving geometry
  (head_dim 256, the 16 full-attention layers) and falls through to FA2 otherwise.
- hipEngine dispatches eligible full-attention prefill to AOTriton once the attended
  context (`start + rows`) reaches 512 tokens. A stable-ABI wrapper avoids a PyTorch
  dependency. A separate pass applies the sigmoid output gate missing from AOTriton.
  On gfx1151, [one short BF16 request](https://github.com/shisa-ai/hipEngine/commit/2d6409314)
  can use WMMA flash attention if the kernel supports the head geometry and buffers.
  Packed requests, INT8 KV and strict execution retain the native short-prompt path.

## Why it fits the hardware and the model

The Muse board scores the geometric mean over a fixed list of shapes, and a few shapes (decode-1 sliding) are
weighted far more per microsecond than the big full shapes. A kernel that wins 2x on decode-1 sliding and loses 2x
on verify-32 full can still lower the score. Splitting by shape lets each kernel keep only its wins. The same
applies to a server: prompt kernels and decode kernels see different shapes, and a library fallback is the safe
baseline.

## Results

On gfx1151, [resuming Qwen3.8](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-23-prefill-short-chunk-attention-Oie49o0unDoO.md)
with 32 new rows after 5,500 cached tokens took 1,404 ms with native HIP and 198 ms
with AOTriton (best of two or three runs, including the output head). Dispatching
on the 32 new rows alone would have selected the slower kernel.

| Configuration (PostTrainLLM, H200 attention board) | Score |
|---|---|
| Broad custom dispatch, first correct version | 1.0564x; long-context verify b16/b32 0.553x / 0.537x |
| Narrow predicate, FA3 elsewhere | 1.2804x; single-request sliding decode 2.05x |

| Configuration (hipEngine, W7900 gfx1100, Qwen3.5-35B-A3B PARO prefill) | Prefill throughput change vs native HIP |
|---|---|
| 32 / 64 / 128 / 256 prompt tokens | -16.7% / -16.6% / -10.9% / -3.5% |
| 512 / 1024 / 4096 prompt tokens | +6.4% / +37.6% / +255.7% |
| Threshold 512, 512/128 and 4096/128 prompt/decode | +6.8% and +253.9% prefill; decode unchanged |

PostTrainLLM's rejection table, each row with a cause:

| Trial | Score | Cause |
|---|---|---|
| Wider attention key tile | 1.2293x | 255 registers and 96 spills in large full decode |
| Shared-load verification attention | 0.8432x | 254-255 registers, zero spills |
| Attention merge/norm/gate fusion | 1.3068x | below the selected attention |
| Joint-head attention in the layer board | 1.1628x | failed an earlier 3% and non-overlap gate |

The wider-key-tile row independently matched the Muse team's own Codex Dev 2 result (a valid B32 N128 variant
lost 19.14%): wider N dies of register pressure in large full decode, not because wider tiles are wrong. The Muse
team noted that its own weak shapes were the same long-context verify class.

## Tradeoffs and pitfalls

- **Vary live keys independently of query rows.** On gfx1151, [Gemma 4](https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-29-gemma4-short-prefill-CewnSKpyY5II.md)
  kept strict attention below 256 live keys even though WMMA was faster at 128. The short
  fallback improved tool tasks from 69 to 71 of 76. A short tail after a long prefix still
  qualifies for WMMA.
- **Test between benchmark sizes.** On [16-head Qwen4](https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-qwen4-short-prompt-pieces-Ymdc3AAIG6vT.md)
  after 30,000 keys, scalar attention won at eight query rows and WMMA at nine. The old
  512-row threshold came from the smallest tested prompt. Moving attention, projections
  and residual mixing to wide kernels earlier cut a 256-token suffix after 2,048 tokens
  from 311 to 178 ms. That timing covers all three changes.

- The predicate must be exact. If it admits a shape outside the measured set, the regression comes back silently.
  Log which path each shape takes.
- Two kernels to maintain, and numerics differ between paths. PostTrainLLM's BF16 probabilities differ from FA3's
  FP8 probabilities, so outputs change at the dispatch boundary; the correctness check must pass for both.
- In CUDA-graph serving the dispatch decision is captured per graph shape; keep graph keys aware of the chosen
  kernel (the Nanbeige branch adds the attention algorithm to its graph cache keys for this reason).
- Standalone wins can vanish end to end: HyperQwen's int8 attention alone is +0.3% / +1.1% / +3.3% at 4k / 16k / 51k
  on the reference box and 1-6% negative on a WSL2 3090 (issue #62), so a narrow predicate is not a substitute for
  an end-to-end A/B.
- Re-sweep the threshold after either kernel changes. hipEngine's 512-token crossover is specific to the
  gfx1100 kernel, head shape and AOTriton release; threshold 0 regressed every short prompt. The alternative
  path must also preserve model-specific epilogues such as an output sigmoid gate that the library kernel
  does not accept.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-29-gemma4-short-prefill-CewnSKpyY5II.md>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-qwen4-short-prompt-pieces-Ymdc3AAIG6vT.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/reference/PREFILL.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-23-prefill-short-chunk-attention-Oie49o0unDoO.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/commit/2d6409314>)
- [PostTrainLLM/posttrainllm](<https://github.com/PostTrainLLM/posttrainllm>)
- [ScrashOff/okc-muse-kernels](<https://github.com/ScrashOff/okc-muse-kernels>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)

## Related techniques

- [Host launch planner that picks attention mode and splits from shape](<./shape-based-attention-launch-planner.md>)
- [Flash-attention tile shapes as template parameters chosen by shared memory per block](<./device-dependent-attention-tile-shapes.md>)
- [Overriding FA3's split count through scheduler metadata for short extends over long prefixes](<./fa3-split-count-override.md>)
- [SageAttention-style INT8 QK prefill attention](<./int8-qk-sageattention-prefill.md>)
- [Rejected verify-attention mechanisms on the Muse H200 attention board](<./verify-attention-negative-results.md>)
- [Fused split merge epilogue: inverse RoPE, output quant or output gate in the combine](<./fused-split-merge-epilogue.md>)

<!-- END GENERATED REFERENCES -->
