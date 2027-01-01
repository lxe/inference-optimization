---
id: ternary-g128-gguf-kernels
name: Balanced-ternary group-128 GGUF decode and matrix-unit prefill
category: quant-weights
secondary_categories:
  - gemm-gemv
  - moe
  - prefill-batching
summary: >-
  Give each lane 128 ternary weights and correct the unsigned codes with one
  activation sum. Sharing a wave across output rows helped expert decode but slowed
  single-request dense decode. For large dense prompts on gfx1151, expanding weights
  to BF16 per launch beat direct int8 products.
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - wave32
  - 128-weight groups with a grid-coded or FP16 weight scale
  - unsigned int8 dot products with activation sum correction
  - BF16 WMMA with FP32 accumulation
  - int8 matrix units with int32 partial sums
  - shared-memory panels and output-row grouping
models:
  - NemoChonk Flash 422B-A24B ternary GGUF (T3_2, U9_2, U27_1; gfx1151)
model_features:
  - packed balanced-ternary weights rotated by signs and a normalized Hadamard transform per 512 or 1024 values
  - 128-value group scale
  - routed expert formats T3_2 and U9_2, dense U27_1
  - 512 experts per block, top-10 routed
  - Q6_K embedding and output head
  - FP8 KV cache and sparse-attention indexer
bottleneck: memory bandwidth
related:
  - per-expert-scalar-quant-tiers
  - low-bit-format-survey-batch1-gemv
  - hadamard-128-expert-rotation
  - ggml-iq-codebook-expert-kernels
  - t16-output-tile-gguf-replacement-layout
  - mxfp4-sorted-moe-tile64
  - gfx1151-dense-prefill-wmma-schedules
projects:
  - project: hipengine
    status: default
    date: 2026-12-24
    result: >-
      gfx1151 NemoChonk Flash 422B shapes, random weights: sharing a wave across 4 or
      8 rows raised T3_2 expert up bandwidth from 131 to 205 GB/s and down from 186 to
      204. U9_2 up rose from 155 to 182 GB/s. Single-request dense U27_1 kept one row
      per wave. With checkpoint weights and eight requests, reusing weights across
      requests and computing four output rows per wave cut step time from 167.4 to 149.9 ms.
  - project: hipengine
    status: default
    date: 2026-12-24
    result: >-
      gfx1151 ternary prefill: load each 128-weight group once and split it into 32-value
      chunks in registers; 4,096 rows dense 31 -> 33 TFLOP/s, expert up 17.5 -> 19.3, expert
      down 22.9 -> 27.1 TFLOP/s; 256 tokens expert up 2.6 -> 5.5 TFLOP/s. Constant loop indices
      when storing results kept float accumulators in registers: U27_1 30720x5632 at 4,096
      rows 17.0 -> 35.6 TFLOP/s in the ablation harness and scratch 272 -> 0 bytes.
      Separate tests favored BF16 expansion for dense products from 1,024 rows and
      sorted tiles of up to 128 rows for routed experts.
  - project: hipengine
    status: default
    date: 2026-12-29
    result: >-
      Radeon 8060S NemoChonk Flash: rows of one draft check that use the same expert share
      its weight reads. An eight-row check fell from 128.1 to 115.9 ms and new text rose
      from 26.92 to 27.86 tok/s, bit-identical. This replaces the rejected December 24 test
      across separate requests.
lineage:
  origin: >-
    hipEngine tuned NemoChonk Flash ternary GGUF products for gfx1151. The
    format is TernaryNet's packed balanced-ternary GGUF; hipEngine adds the group-128 decode
    kernel, multi-row wave sharing, int8 matrix-unit prompt path and BF16 panel threshold.
  credit:
    - shisa-ai/hipEngine contributors
    - TernaryNet (GGUF format and llama.cpp trit unpacking at ce0c72e)
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1151/ternary_g128.hip
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/quant/gguf_ternary.py
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/model-cards/MODEL-NEMOCHONK-FLASH.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-decode-rows-per-wave-cGZV8G2i7FXw.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-panel-scratch-9Q8W88e8EXgh.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-bf16-expand-PEsaIrPXrkI9.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-expert-tile128-IPpyCGlrj0ne.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-dense-rows-per-wave-yXBY0wynD2BU.md
    - https://github.com/shisa-ai/hipEngine/commit/64f8221443
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-group-loads-lptHKl0w0ZC0.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-dense-rows-JUXxxEDI1eAR.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-shared-experts-gBz39c4t6aGc.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-expert-tile256-K0rNeA99YWkw.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-expert-split-kernels-2hHxhpbW0lr4.md
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-ternary-shared-expert-reads-4emIC3HH27bH.md
---

## What it does

A balanced ternary digit (trit) represents `-1`, `0` or `+1`. These GGUF formats combine
one, two or three trits per weight. That gives 3, 9 or 27 levels, respectively. A common
compute layout lets the engine use different precisions for experts and dense projections
without keeping an expanded model resident.

Decode assigns a 128-weight group to each lane. Prefill reuses that format for int8
matrix products or expands one dense matrix at a time to BF16. The output head uses
a separate [Q6_K tile layout](<./t16-output-tile-gguf-replacement-layout.md>).

## How it works

- **Separate weight and activation scales.** In the [format definitions](https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/quant/gguf_ternary.py),
  `T3_2` and `U9_2` store a grid index per 128 weights; `U27_1` stores an FP16 scale.
  Rotate the input with the corresponding signed Hadamard transform, quantize to int8
  with an FP32 scale per 128 activations and save an integer sum per 32.
- **Correct the offset once.** The [unpacker](https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1151/ternary_g128.hip)
  returns nonnegative codes with offsets
  `z = 1, 4, 13` respectively. Compute `dot(code, x) - z * sum(x)` before rescaling. Expert
  formats `T3_2` and `U9_2` share one wave across 4 or 8 output rows. For single-request
  dense `U27_1`, sharing reduced bandwidth from 228 to 224 GB/s in one test and from
  211 to 184–202 GB/s in another.
- **Multi-request dense decode.** For 2-8 active requests, dense projections unpack each
  weight once for the whole row batch instead of sending each row through the 128-row prompt
  kernel. Four output rows per wave help at 7-8 requests; one row per wave remains best below
  that. Eight activation rows outgrew the first-level cache; sharing output rows
  amortizes each activation load.
- **Matrix-unit prefill.** The prompt kernel reads each group once, splits it into 32-value
  chunks in registers, and accumulates int8 products in int32 before scaling each
  group's sum into the FP32 accumulator. Constant indices on output stores keep the
  accumulators in registers.
- **Routed expert tiles.** Routed prefill groups token-expert pairs into sorted tiles of up
  to 128 rows. For tiles of up to 64 or 32 rows, each group covers 256 or 512 output
  columns respectively.

## Why it fits the hardware and the model

Memory bandwidth and launch overhead limit decode on gfx1151, and routed experts account for
most of the bytes read per token.
[Grouping output rows](https://github.com/shisa-ai/hipEngine/commit/64f8221443) keeps more
lanes busy when one row has too few groups to fill a wave. This differs from multi-request
decode, which reuses weights across activations. The kernel credits TernaryNet/llama.cpp
(`ce0c72e`) for the trit unpacking.

## Results

On a Radeon 8060S (`gfx1151`), the bandwidth and prefill kernel tests used random
weights with NemoChonk Flash 422B shapes. The multi-request decode steps used the
TernaryNet GGUF checkpoint and 300-token prompts.

| Measurement | Before | After |
|---|---:|---:|
| T3_2 expert up / down decode bandwidth | 131 / 186 GB/s | 205 / 204 GB/s |
| U9_2 expert up decode bandwidth | 155 GB/s | 182 GB/s |
| Dense decode step, 2/4/6/8 requests | 97.3/119.3/144.3/167.4 ms | 74.1/95.5/123.5/162.6 ms |
| Dense decode step, 8 requests with 4-row waves | 162.6 ms | 149.9 ms |
| Dense U27_1 30,720 x 5,632 prefill at 4,096 rows (ablation harness) | 17.0 TFLOP/s, 272 B scratch | 35.6 TFLOP/s, 0 B scratch |
| T3_2 expert up / down prefill, 4,096 tokens (tile128, same background load) | 17.5 / 24.0 TFLOP/s | 27.6 / 32.7 TFLOP/s |
| Two expert blocks (tile128, no load) | 177 ms | 143 ms |

For the [30,720 × 5,632 dense U27_1 product](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-bf16-expand-PEsaIrPXrkI9.md),
hipEngine switched to BF16 panels at 1,024 rows. These times include unpacking the
weights on each launch.

| Rows | Direct int8 | BF16 expansion and product |
|---:|---:|---:|
| 512 | 5.2 ms | 5.8 ms |
| 1,024 | 10.4 ms | 9.3 ms |
| 4,096 | 41.4 ms | 30.8 ms |

The [GGUF model card](https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/model-cards/MODEL-NEMOCHONK-FLASH.md)
reports 439.7 / 522.8 / 627.6 tok/s prefill at 512 / 1,024 / 4,096 tokens and 16.1 tok/s
decode after 512 tokens at `f38178a37`. Its 15.4 tok/s decode after 4,096 tokens came
from a different revision (`a40b4ce4c`). These are end-to-end measurements.

### Shared expert reads in draft checks

Neighbouring tokens of one text choose the same expert more often than separate requests do:
34–40% of uses repeat across four rows and 46–53% across eight. On a Radeon 8060S,
[one kernel handles one or two uses](https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-ternary-shared-expert-reads-4emIC3HH27bH.md)
and a second handles runs of three and four from a compact list. Results are bit-identical
to separate jobs.

| Rows in the check | Separate jobs (ms) | Shared reads (ms) |
|---:|---:|---:|
| 2 | 70.4 | 68.4 |
| 4 | 85.6 | 81.8 |
| 6 | 107.7 | 99.8 |
| 8 | 128.1 | 115.9 |

Replies of 160 tokens rose from 26.92 to 27.86 tok/s on new text and 33.24 to 34.26 on
copied text. All six prompts were faster.

## Tradeoffs and pitfalls

- **Uniform tiles hid a regression.** Specializing by tile size raised up-projection
  throughput from 21.6 to 32.2 TFLOP/s on uniform 80-row tiles but ran 3% slower on
  checkpoint routes, where 69% of routes fell in 97–128-row tiles. A separate 256-row
  tile test ran about 5% slower.
- **Grouping experts across requests was slower.** At eight requests, 24% of expert uses
  repeated. One kernel for up to eight uses took 76.8 ms per step versus 66.6 ms for separate
  jobs, despite bit-identical results. Sharing within one request's draft check does pay; see
  the results above.
- **Empty launches cost time.** Running separate kernels for one, two and four uses over
  all jobs gave only half the gain, because each empty launch cost 7–15 µs.
- **The two prefill paths round differently.** One quantizes activations to int8; the other
  expands weights to BF16.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/kernels/hip_gfx1151/ternary_g128.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/quant/gguf_ternary.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/KERNELS.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/model-cards/MODEL-NEMOCHONK-FLASH.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-decode-rows-per-wave-cGZV8G2i7FXw.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-panel-scratch-9Q8W88e8EXgh.md>), [Citation 8](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-bf16-expand-PEsaIrPXrkI9.md>), [Citation 9](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-expert-tile128-IPpyCGlrj0ne.md>), [Citation 10](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-dense-rows-per-wave-yXBY0wynD2BU.md>), [Citation 11](<https://github.com/shisa-ai/hipEngine/commit/64f8221443>), [Citation 12](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-group-loads-lptHKl0w0ZC0.md>), [Citation 13](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-dense-rows-JUXxxEDI1eAR.md>), [Citation 14](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-shared-experts-gBz39c4t6aGc.md>), [Citation 15](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-expert-tile256-K0rNeA99YWkw.md>), [Citation 16](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-expert-split-kernels-2hHxhpbW0lr4.md>), [Citation 17](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-ternary-shared-expert-reads-4emIC3HH27bH.md>)

## Related techniques

- [Per-expert scalar quant tiers (ternary PTQ1_0, Q2_0, Q3_K)](<./per-expert-scalar-quant-tiers.md>)
- [Survey of 1.5-2.5 bpw weight formats for batch-1 MoE GEMV](<./low-bit-format-survey-batch1-gemv.md>)
- [128-block Hadamard rotation of routed experts with online activation rotation](<./hadamard-128-expert-rotation.md>)
- [ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels](<./ggml-iq-codebook-expert-kernels.md>)
- [T16 output-column tile-major GGUF replacement layout for decode GEMV and WMMA prefill](<./t16-output-tile-gguf-replacement-layout.md>)
- [Sorted MXFP4 MoE prefill with 64-row WMMA expert chunks](<../moe/mxfp4-sorted-moe-tile64.md>)
- [gfx1151 dense prefill WMMA schedules: 128/256-row Q5_K/Q6_K tiles and 256x64 NemoChonk tiles](<../gemm-gemv/gfx1151-dense-prefill-wmma-schedules.md>)

<!-- END GENERATED REFERENCES -->
