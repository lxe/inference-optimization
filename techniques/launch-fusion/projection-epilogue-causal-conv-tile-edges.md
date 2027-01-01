---
id: projection-epilogue-causal-conv-tile-edges
name: Fuse causal convolution into the projection and finish tile edges separately
category: launch-fusion
secondary_categories:
  - linear-attention-ssm
  - gemm-gemv
summary: >-
  A four-tap convolution needs data from a neighboring projection tile only for its first
  three outputs. Compute the rest from registers and save just the raw rows needed to
  finish the edges and update history.
hardware:
  - Radeon 8060S (gfx1151)
hardware_features:
  - FP16 WMMA with FP32 accumulation
  - wave32 half-wave exchange
model_features:
  - Q8_0 input projection
  - four-tap depthwise causal convolution with SiLU
models:
  - Qwen4-35B-A3B UD-Q4_K_XL
  - Qwen3.8-Flash-Next UD-Q4_K_XL
bottleneck: memory bandwidth
related:
  - gdn-causal-conv1d-silu-fused
  - pad-global-activation-row-stride
  - gdn-in-kernel-prefix-snapshot
  - gdn-token-walk-recurrent-prefill
  - producer-epilogue-activation-quant
projects:
  - project: hipengine
    status: default
    date: 2026-12-31
    result: >-
      Qwen4-35B on gfx1151, 852-token prompt: 339.9 to 297.4 ms with new projection
      kernels, FP16 inputs and convolution fusion together. No isolated fusion timing.
lineage:
  origin: >-
    hipEngine adapted Gufo's register-tiled projection and convolution boundary kernels
    at revision 7906f0e to its four-row history layout.
  credit:
    - gufo-org/gufo contributors
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/kernels/hip_gfx1100/quant/gguf_q8_0_register_tiles.py
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-qwen4-side-queue-C2isFQq0RE6Y.md
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/kernels/hip_gfx1100/quant/gguf_q8_0_register_tiles.hip
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/runtime/qwen4_exp_runner.py
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/kernels/hip_gfx1100/quant/gguf_q8_0_register_tiles.py
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/tests/test_gpu_gguf_q8_0_register_tiles.py
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-31-qwen4-prompt-register-tiles-mjuwO9OK0wBf.md
---

## What it does

A [standalone convolution](<../linear-attention-ssm/gdn-causal-conv1d-silu-fused.md>) reads
all the rows the projection just wrote. Fusing the two avoids that round trip, but a
workgroup cannot assume its predecessor has finished. Split the outputs by which inputs
are already in the workgroup's registers.

## How it works

1. **Put consecutive tokens in one lane.** In [hipEngine's projection](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/kernels/hip_gfx1100/quant/gguf_q8_0_register_tiles.hip),
   lanes in opposite halves of a wave exchange accumulator values. Each lane now has
   16 consecutive tokens of one channel per fragment. Carry the last three inputs
   across fragments within the tile.
2. **Compute the interior.** For a full 128-token tile, apply the four taps and SiLU
   to outputs 3 through 127. Save raw rows 0–2 for this tile's missing outputs and
   125–127 for the next tile. Only the chunk's final history may need another raw row.
3. **Finish the edges after the projection.** A second kernel combines the previous
   tile's tail with this tile's first three rows. At the start of a prompt chunk,
   read the previous chunk's history instead. Write only outputs that exist.
4. **Update history last.** hipEngine stores four raw rows per channel, though only
   three feed the next chunk. Save the chunk's final four even if they straddle a
   tile boundary. Overwriting history before the edge kernel runs corrupts the first tile.

## Results

In the [gfx1151 comparison](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-31-qwen4-prompt-register-tiles-mjuwO9OK0wBf.md),
median Qwen4-35B prompt time over six runs fell from 339.9 to 297.4 ms at 852 tokens
but barely changed at 2,048 (680.3 to 679.2 ms). The change also replaced the matrix
kernels and removed conversions through BF16. To isolate fusion, compare the fused and
standalone convolutions using the same projection, including edge and history updates.

## Tradeoffs and pitfalls

- The raw buffer can still have the full matrix shape. Its interior is unwritten. If
  another consumer needs every raw row, the store saving disappears. hipEngine skips
  this path when capturing per-row state. Its [fused Q8_0 kernel](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/kernels/hip_gfx1100/quant/gguf_q8_0_register_tiles.py) supports input widths
  up to 2,560. The [dispatch threshold](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-qwen4-side-queue-C2isFQq0RE6Y.md) fell from 96 to 40 rows as the prompt
  kernels changed. It is not a dependency of the convolution.
- Test a split one token past a tile boundary. The [GPU test](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/tests/test_gpu_gguf_q8_0_register_tiles.py)
  compares a 480-row pass with splits including 129 + 131 + 220. It requires identical
  outputs and final history, and checks that the row beyond the output is untouched.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/kernels/hip_gfx1100/quant/gguf_q8_0_register_tiles.py>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-qwen4-side-queue-C2isFQq0RE6Y.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/kernels/hip_gfx1100/quant/gguf_q8_0_register_tiles.hip>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/runtime/qwen4_exp_runner.py>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/kernels/hip_gfx1100/quant/gguf_q8_0_register_tiles.py>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/tests/test_gpu_gguf_q8_0_register_tiles.py>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-31-qwen4-prompt-register-tiles-mjuwO9OK0wBf.md>)

## Related techniques

- [Parallel causal depthwise conv1d + SiLU (+ q/k L2-norm) for GDN](<../linear-attention-ssm/gdn-causal-conv1d-silu-fused.md>)
- [Pad global activation rows to avoid slow power-of-two strides](<../low-level-gpu/pad-global-activation-row-stride.md>)
- [In-kernel GDN prefix-cache snapshot at chunk boundaries](<../linear-attention-ssm/gdn-in-kernel-prefix-snapshot.md>)
- [Token-walk recurrent GDN prefill kernels (non-chunked)](<../linear-attention-ssm/gdn-token-walk-recurrent-prefill.md>)
- [Producer kernels emit the next GEMV's quantized activations](<./producer-epilogue-activation-quant.md>)

<!-- END GENERATED REFERENCES -->
