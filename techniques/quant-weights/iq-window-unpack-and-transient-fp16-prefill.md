---
id: iq-window-unpack-and-transient-fp16-prefill
name: Unpack eight IQ weights at a time and reuse dense FP16 weights during prefill
category: quant-weights
secondary_categories:
  - gemm-gemv
  - moe
summary: >-
  Read packed GGUF weights eight at a time. For dense prefill, unpack each matrix
  once into a temporary FP16 buffer shared across prompt rows. With new routed expert
  kernels too, Qwen4 UD-IQ3_XXS prefill on an RX 7900 XTX rose from 265 to 4,775
  tok/s at 4,096 tokens.
hardware:
  - RX 7900 XTX (gfx1100, 24 GB)
  - Radeon Pro W7900 (gfx1100, 48 GB)
hardware_features:
  - WMMA
  - eight-value IQ windows read from whole words
  - transient FP16 dense unpack
  - tile-map IQ expert WMMA
  - shared block decoders across decode, verify and prefill
models:
  - Qwen4-35B-A3B (UD-IQ3_XXS, UD-IQ4_XS; gfx1100)
  - Qwen3.8-27B UD-Q4_K_M (5-6 row verification)
model_features:
  - IQ4_XS, IQ3_S, IQ3_XXS, Q4_K, Q5_K and Q6_K blocks
  - dense and routed expert projections
  - 1-8 row decode and verify
  - 262,144-token context with INT8 KV cache
bottleneck: memory bandwidth
related:
  - ggml-iq-codebook-expert-kernels
  - low-bit-format-survey-batch1-gemv
  - gguf-native-block-decoders
  - t16-output-tile-gguf-replacement-layout
  - gfx1151-dense-prefill-wmma-schedules
  - int8-per-token-head-kv-cache
  - gold-text-nll-and-retrieval-model-quality-gate
projects:
  - project: hipengine
    status: default
    date: 2026-12-27
    result: >-
      RX 7900 XTX Qwen4-35B-A3B, combined dense and expert changes: 4,096-token
      prefill rose from 265 to 4,775 tok/s on UD-IQ3_XXS and 160 to 4,484 on UD-IQ4_XS.
      Plain decode rose from 89 to 106 and 60–69 to 92 tok/s respectively. On the
      W7900, UD-IQ3_XXS passed the 52-text quality gate at +0.0025 ± 0.0036 nats/token.
      UD-Q4_K_XL failed the 0.005 limit at +0.0054 ± 0.0040; without FP16 unpacking
      it scored +0.0014. hipEngine kept the faster path.
  - project: hipengine
    status: default
    date: 2026-12-27
    result: >-
      RX 7900 XTX Qwen4 UD-IQ3_XXS: two columns per tile cut plain decode from 9.5 to
      8.8 ms/token at 1,024 prompt tokens. Separately, on Qwen3.8-27B UD-Q4_K_M, sharing
      dense IQ unpack across 5-6 verify rows cut one 129-token greedy request from 4.05
      to 2.59 s. A prior W7900 release regression (47.1 -> 35.7 tok/s) prompted that fix.
lineage:
  origin: >-
    For Qwen4 on gfx1100, hipEngine added the shared
    whole-word IQ window decoder, transient FP16 dense unpack, tile-map IQ expert WMMA and
    missing IQ3_S expert kernels for the GGUF quantizations.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1100/quant/gguf_iq_window.h
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1100/quant/gguf_iq_expert_decode.hip
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-iq-window-kernels-jVdwiwqzW7S8.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-iq-verify-six-rows-tolEJpPqPshb.md
    - https://github.com/shisa-ai/hipEngine/commit/9625b94747
    - https://github.com/shisa-ai/hipEngine/commit/5bed89defa
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-dense-unpack-precision-7mCsRcicX1kL.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/results/2026-12-27-gfx1100-qwen4-quality-52-texts/README.md
    - https://github.com/shisa-ai/hipEngine/commit/28799cf2c
    - https://github.com/shisa-ai/hipEngine/blob/59a09bf8d1f8b121203b0ef7f4a709e50b864dea/README.md
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/benchmarks/results/2026-12-27-gfx1100-v0.13.0/README.md
---

## What it does

Qwen4 GGUF checkpoints mix dense projections and routed experts. Running a single-row
kernel for every prompt token repeatedly decodes the same dense weights. hipEngine
instead expands a dense matrix once per prefill launch. Routed experts use a tile map
so the GPU computes only the token-expert pairs the router selected.

## How it works

- **Read whole words.** A [shared decoder](https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1100/quant/gguf_iq_window.h)
  extracts eight values at a time for IQ4_XS, IQ3_S, IQ3_XXS, Q4_K, Q5_K and Q6_K.
  For IQ formats, it looks up the packed indices in the format's codebook. Decode,
  verification and routed prefill use the same unpacking rules.
- **Reuse dense weights across rows.** Unpack a Q4_K, Q5_K or Q6_K matrix into an
  FP16 buffer for one WMMA prefill launch. Release or reuse the buffer after the product.
- **Tile-map IQ expert WMMA.** Routed IQ experts use a tile map that groups token-expert
  pairs into WMMA tiles. For [single-token decode](https://github.com/shisa-ai/hipEngine/commit/5bed89defa),
  two columns per tile exposed more parallel work than four or eight.
- **Share unpacking across verification rows.** On Qwen3.8, two extra proposals
  increased verification to six rows. The fast kernel handled only two to four, so
  it fell back to separate rows. Extending it to five and six restored batching.

## Results

### Operator measurement

For a dense Q6_K matrix of shape 2048x8192 at 1,024 rows, time fell from 60 to 0.72 ms.
This measures the K-quant path, not IQ codebook decoding.

### End-to-end measurements

The [RX 7900 XTX experiment](https://github.com/shisa-ai/hipEngine/commit/9625b94747) changed both
dense and routed execution for Qwen4-35B-A3B. The greedy decode test used an
8,192-token context, 256 output tokens, two measured runs and no prefix cache.
It bypassed flat scratch
and pool reserves on the 24 GB card. The UD-IQ3_XXS baseline already included the
one-row IQ3_S expert kernels needed to run that checkpoint.

| Workload | Before | After |
|---|---:|---:|
| UD-IQ3_XXS 4,096-token prefill | 265 tok/s | 4,775 tok/s |
| UD-IQ3_XXS 98-token prompt | 640 ms | 98 ms |
| UD-IQ3_XXS plain decode | 89 tok/s | 106 tok/s |
| UD-IQ3_XXS DFlash2 conversation / structured / prose | 108 / 176 / 103 tok/s | 147 / 227 / 128 tok/s |
| UD-IQ4_XS 4,096-token prefill | 160 tok/s | 4,484 tok/s |
| UD-IQ4_XS 98-token prompt | 827 ms | 97 ms |
| UD-IQ4_XS plain decode | 60-69 tok/s | 92 tok/s |
| UD-IQ4_XS DFlash2 conversation / structured / prose | 69 / 101 / 65 tok/s | 107 / 158 / 97 tok/s |

### Quality and deployment

The [52-text gate](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/results/2026-12-27-gfx1100-qwen4-quality-52-texts/README.md)
compares production with `strict` and allows a mean loss increase of 0.005 nats/token.
On the W7900 with BF16 KV:

| Qwen4 checkpoint | ΔNLL ± 95% margin (nats/token) | Gate |
|---|---:|---|
| UD-IQ3_XXS | +0.0025 ± 0.0036 | pass |
| UD-Q4_K_XL | +0.0054 ± 0.0040 | **fail** |
| UD-Q4_K_XL, FP16 unpacking off | +0.0014 | pass |

All 16 retrieval answers were correct in every full run. An earlier UD-IQ3_XXS run
scored +0.0003, before the dense one-row and few-row kernels were added.

In [paired runs](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-dense-unpack-precision-7mCsRcicX1kL.md)
pooled over both checkpoints, FP16 unpacking scored 0.0018 ± 0.0017 nats/token worse
than per-row kernels. Unpacking to FP32 and multiplying with split BF16 did not lower
the loss. hipEngine [kept FP16 unpacking](https://github.com/shisa-ai/hipEngine/commit/28799cf2c)
because it reads UD-Q4_K_XL prompts of 24 to 128 tokens two to three times as fast.

The [v0.13.0 release](https://github.com/shisa-ai/hipEngine/blob/59a09bf8d1f8b121203b0ef7f4a709e50b864dea/README.md)
used a different workload on the W7900: 512 input tokens and 128 decode steps.
The [release measurements](https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/benchmarks/results/2026-12-27-gfx1100-v0.13.0/README.md)
include prefill with MTP enabled.

| Qwen4 checkpoint | Plain prefill (tok/s) | Plain decode (tok/s) | MTP prefill (tok/s) | MTP decode (tok/s) |
|---|---:|---:|---:|---:|
| UD-IQ3_XXS | 3,426.9 | 110.8 | 3,184.0 | 143.5 |
| UD-Q4_K_XL | 4,147.4 | 103.0 | 3,761.5 | 143.4 |

The release table does not specify KV precision or drafter for every run.

## Tradeoffs and pitfalls

- **Peak memory.** The temporary FP16 buffer still counts toward peak VRAM. For a few
  rows, unpacking the entire matrix can cost more than decoding blocks inside the product.
- **Falling back to separate rows is slow.** A Qwen3.8 verification test took 4.05 s with
  the fallback, 2.59 s with the wider kernel and 2.78 s without the extra proposals. Every
  fixture row matched the one-row kernel bit for bit. The gfx1151 build compiled but was not
  timed.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1100/quant/gguf_iq_window.h>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1100/quant/gguf_iq_expert_decode.hip>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/KERNELS.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-iq-window-kernels-jVdwiwqzW7S8.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-iq-verify-six-rows-tolEJpPqPshb.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/commit/9625b94747>), [Citation 8](<https://github.com/shisa-ai/hipEngine/commit/5bed89defa>), [Citation 9](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-dense-unpack-precision-7mCsRcicX1kL.md>), [Citation 10](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/results/2026-12-27-gfx1100-qwen4-quality-52-texts/README.md>), [Citation 11](<https://github.com/shisa-ai/hipEngine/commit/28799cf2c>), [Citation 12](<https://github.com/shisa-ai/hipEngine/blob/59a09bf8d1f8b121203b0ef7f4a709e50b864dea/README.md>), [Citation 13](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/benchmarks/results/2026-12-27-gfx1100-v0.13.0/README.md>)

## Related techniques

- [ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels](<./ggml-iq-codebook-expert-kernels.md>)
- [Survey of 1.5-2.5 bpw weight formats for batch-1 MoE GEMV](<./low-bit-format-survey-batch1-gemv.md>)
- [Native GGUF block-format serving with per-format decoders](<../serving-system/gguf-native-block-decoders.md>)
- [T16 output-column tile-major GGUF replacement layout for decode GEMV and WMMA prefill](<./t16-output-tile-gguf-replacement-layout.md>)
- [gfx1151 dense prefill WMMA schedules: 128/256-row Q5_K/Q6_K tiles and 256x64 NemoChonk tiles](<../gemm-gemv/gfx1151-dense-prefill-wmma-schedules.md>)
- [INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL](<../kv-cache/int8-per-token-head-kv-cache.md>)
- [Gold-text NLL and retrieval model-quality gate calibrated against the gate's own round-off envelope](<../methodology/gold-text-nll-and-retrieval-model-quality-gate.md>)

<!-- END GENERATED REFERENCES -->
