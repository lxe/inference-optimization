---
id: pad-global-activation-row-stride
name: Pad global activation rows to avoid slow power-of-two strides
category: low-level-gpu
secondary_categories:
  - gemm-gemv
  - prefill-batching
summary: >-
  If a matrix kernel reads the same columns across many rows, test a small aligned gap
  between rows in global memory. Change the physical stride without changing the dot
  product width or writing the gap.
hardware:
  - Radeon 8060S (gfx1151)
hardware_features:
  - aligned global vector loads
  - FP16 and BF16 matrix operands
model_features:
  - dense Q8_0 projections with FP16 or BF16 inputs
models:
  - Qwen4-35B-A3B UD-Q4_K_XL
  - Qwen3.6-35B-A3B UD-Q4_K_M
bottleneck: memory bandwidth
related:
  - vector-width-global-accesses
  - shared-memory-bank-conflict-avoidance
  - projection-epilogue-causal-conv-tile-edges
projects:
  - project: hipengine
    status: default
    date: 2027-01-01
    result: >-
      Qwen4-35B on gfx1151, 3,212 input rows, 4,096 to 2,048 projection: 4.89 to
      1.49 ms with 64 extra FP16 slots per row. Packed and padded outputs matched bitwise.
lineage:
  origin: >-
    hipEngine tested global activation strides in the Qwen4 prompt kernels on Strix Halo
    and extended the layout to Qwen3.6's raw Q8_0 path.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-qwen36-row-pad-bound-2LSNLQZ2dr9b.md
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/kernels/hip_gfx1100/linear/f16_mirror.py
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/kernels/hip_gfx1100/quant/gguf_q8_0_register_tiles.hip
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/runtime/gguf_q8_raw.py
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/tests/test_gpu_gguf_q8_0_register_tiles.py
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-qwen4-row-pad-sR9PQ6x3o3VE.md
    - https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-qwen36-raw-q8-gfVaOquyHp4I.md
---

## What it does

A row of 2,048 FP16 values occupies 4,096 bytes. A tile reading the same column
range across rows always starts at the same offset within a 4 KiB page. Depending
on cache indexing, those reads can repeatedly evict one another. Adding 128 bytes
per row shifts the next read while keeping it aligned. This changes the global input
layout, not the [shared-memory bank layout](<./shared-memory-bank-conflict-avoidance.md>).

## How it works

1. Allocate `rows × stride` elements. For width `K`, address element `(r, c)` as
   `r × stride + c`, but stop the reduction at `K`. The extra elements are never inputs.
2. Have the producer write the padded layout directly. Pass the stride to every
   consumer, including fused paths. [hipEngine's buffer lookup](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/kernels/hip_gfx1100/linear/f16_mirror.py) refuses to hand a
   padded buffer to a kernel that only accepts contiguous rows.
3. Sweep aligned gaps with the same weights, logical shape and tile schedule. Fill the
   gap and an extra row with sentinels. [Check both](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/tests/test_gpu_gguf_q8_0_register_tiles.py) after conversion and compare the
   product bit for bit with packed input.

## Results

On [Qwen4-35B](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-qwen4-row-pad-sR9PQ6x3o3VE.md), changing the FP16 row stride from 4,096 to 4,160 elements cut a
3,212-row projection with 2,048 outputs from 4.89 to 1.49 ms. The 4,096-token prompt
fell from 1,289 to 1,089 ms (median of three), including removal of a redundant
FP32 recurrence output.

[Qwen3.6's isolated test](https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-qwen36-row-pad-bound-2LSNLQZ2dr9b.md) kept the T16 kernel fixed and added 64 BF16 slots per
row. With 4,096 random rows and 2,048 inputs, time fell from 3.20 to 2.30 ms for
4,096 outputs but only from 0.74 to 0.72 ms for 1,024 outputs. This test measured
time only. The [whole-prompt comparison](https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-qwen36-raw-q8-gfVaOquyHp4I.md) also changed weight layout and dispatch.

## Tradeoffs and pitfalls

The timings establish sensitivity to stride, not the cache index function. Gaps of
32 to 128 halves worked similarly here. A separate repacking pass can cost more than
the projection saves. Include it in the comparison if the producer cannot write strided rows.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-qwen36-row-pad-bound-2LSNLQZ2dr9b.md>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/kernels/hip_gfx1100/linear/f16_mirror.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/kernels/hip_gfx1100/quant/gguf_q8_0_register_tiles.hip>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/runtime/gguf_q8_raw.py>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/tests/test_gpu_gguf_q8_0_register_tiles.py>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-qwen4-row-pad-sR9PQ6x3o3VE.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-qwen36-raw-q8-gfVaOquyHp4I.md>)

## Related techniques

- [Vector-width global loads and stores (LDG.128 / st.global.v4)](<./vector-width-global-accesses.md>)
- [Shared-memory bank-conflict removal by padding or per-bank replication](<./shared-memory-bank-conflict-avoidance.md>)
- [Fuse causal convolution into the projection and finish tile edges separately](<../launch-fusion/projection-epilogue-causal-conv-tile-edges.md>)

<!-- END GENERATED REFERENCES -->
