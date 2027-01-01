---
id: reduction-association-blocks-foreign-kernel-port
name: Test reduction order and weight residency separately when porting a GEMV kernel
category: numerics
secondary_categories:
  - methodology
  - gemm-gemv
summary: >-
  Changing which lanes sum a dot product can change the rounded output. Test the
  required arithmetic separately from the speedup. Reusing one weight matrix can
  exaggerate how much a new mapping saves when decode streams weights from VRAM.
hardware:
  - AMD Radeon RX 7900 XTX (gfx1100, 24 GB)
  - AMD Radeon Pro W7900 (gfx1100)
hardware_features:
  - raw Q8_0 GEMV
  - wave32 reduction association
  - FP32 accumulators with BF16 output
model_features:
  - single-row dense Q8_0 projections (8192x2048, 4096x2048, 2048x4096)
models:
  - Qwen3.6-35B-A3B UD-Q3_K_M (gfx1100)
bottleneck: memory bandwidth
related:
  - l2-cold-weight-rotation-benchmarks
  - gold-text-nll-and-retrieval-model-quality-gate
  - deterministic-fixed-order-reductions
  - batch-invariant-gemm-numerics
  - golden-reference-kernel-parity-gates
  - q8-0-planar-dp4a-gemv
  - lab-to-engine-transfer-pitfalls
  - match-reference-rounding-points
projects:
  - project: hipengine
    status: experimental
    date: 2027-01-01
    result: >-
      Open for retest. On W7900, the block-serial kernel took 6–14% less time than
      pack8 on three Qwen3.6 shapes with 768 MiB of rotating random weights. No
      whole-model comparison or model-quality gate yet.
  - project: hipengine
    status: rejected
    date: 2026-07-22
    result: >-
      RX 7900 XTX, one cache-resident matrix per test: the port cut kernel time by
      34–55% but changed logits. Matching the required summation order instead cost
      21–80% more time than pack8. Both July implementations were removed.
lineage:
  origin: >-
    hipEngine ported the block-serial mapping from qwen-kernel's Q8_0 shader and
    later repeated the comparison with weights larger than the last-level cache.
  credit:
    - qwen-kernel contributors (original mapping)
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/docs/ROOFLINE.md
    - https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/results/2026-07-22-gpu1-q3-q8-blockserial-decode-rejected.json
    - https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-q8-decode-from-vram-0Pu9ez0JdqPB.md
    - https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/docs/EXECUTION-PROFILES.md
---

## What it does

Assigning fewer lanes to each output can change the order of FP32 additions and
move a sum across a BF16 rounding boundary. Test that arithmetic change separately
from the effect of reusing weights in cache.

## How it works

1. **Check the implied bandwidth.** Divide packed weight bytes by kernel time.
   Reading `8192 × 2048 × 34/32` bytes of Q8_0 weights in 11.53 µs implies
   1,546 GB/s on a card rated at 960 GB/s.
   The [July benchmark](https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/results/2026-07-22-gpu1-q3-q8-blockserial-decode-rejected.json) reused one matrix. For streaming decode, [rotate weights](<../methodology/l2-cold-weight-rotation-benchmarks.md>)
   beyond the last-level cache and time both kernels on the same device.
2. **Isolate the reduction order.** The port used 16 lanes per output and 16 outputs
   per workgroup. To match the original kernel, each lane emulated eight accumulator
   chains, reduced at offsets `16/8/4/2/1`, then added the four wave sums in order.
   This restored bitwise agreement on all three projections but cost more time,
   even with 256 threads, 32 VGPRs, no shared memory and no scratch.
3. **Test the required output.** If reordering is allowed, compare with a float64
   product on the same operands, rounded at the declared store boundary. Check
   repeatability, then compare matched requests and [model quality](<../methodology/gold-text-nll-and-retrieval-model-quality-gate.md>).

## Results

**July 2026, RX 7900 XTX.** In the Qwen3.6 UD-Q3_K_M decode trace, raw Q8 took
2.83934 ms/token across 200 launches, 32.17% of summed kernel time. The mix was
40 `8192×2048`, 30 `4096×2048`, 80 `2048×{4096,512}` and 50 dual `512×2048`
launches. The separate **cache-resident** tests below timed each variant against
its own pack8 control (µs).

| Outputs × inputs | Pack8 → port | Pack8 → port matching original sums |
|---|---:|---:|
| 8192 × 2048 | 24.539 → 11.530 (−53.01%) | 25.157 → 32.580 (+29.51%) |
| 4096 × 2048 | 14.517 → 6.567 (−54.76%) | 14.541 → 17.544 (+20.65%) |
| 2048 × 4096 | 13.143 → 8.640 (−34.26%) | 12.969 → 23.378 (+80.26%) |

The port changed one BF16 value in a sample `8192 × 2048` output. After one decode
step at 512, 1K and 4K context, all 248,320 FP32 logits differed from the pack8
outputs. The maximum absolute differences were 3.2123, 0.9094 and 3.8803, respectively.
The winning token stayed the same. The July test required identical logits.

**January 2027, W7900, weights streamed from VRAM.** The [retest](https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-q8-decode-from-vram-0Pu9ez0JdqPB.md) cycled through 768 MiB
of random matrices. Median µs per launch over seven runs:

| Outputs × inputs | Pack8 | One output per wave | Block-serial port |
|---|---:|---:|---:|
| 8192 × 2048 | 32.90 | 29.94 | 29.94 |
| 4096 × 2048 | 18.28 | 17.15 | 17.12 |
| 2048 × 4096 | 19.43 | 16.92 | 16.72 |

The port took 6–14% less time than pack8 across the three shapes. On the same
W7900, reusing one matrix for the largest shape gave 18.78 versus 12.08 µs for
pack8 and the port. Streaming reduced that advantage to 9%.
All three kernels had relative L2 error of 0.0016–0.0017 against float64, below
hipEngine's [BF16 limit](https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/docs/EXECUTION-PROFILES.md) of 0.008.

## Tradeoffs and pitfalls

[hipEngine reopened the comparison](https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/docs/ROOFLINE.md#1213-q8-decode-faster-kernels-with-a-different-reduction-order) because production allows reordered arithmetic.
Its existing `gguf_q8_0_wave_rows` kernel nearly matched the port, so a whole-model
retest needs no new kernel. For UD-Q4_K_M, hipEngine estimates a saving of
0.39 ms/token (3–4% at 93 tok/s). The matched decode comparison and model-quality
checks are still open.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/docs/ROOFLINE.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/results/2026-07-22-gpu1-q3-q8-blockserial-decode-rejected.json>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-q8-decode-from-vram-0Pu9ez0JdqPB.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/docs/EXECUTION-PROFILES.md>)

## Related techniques

- [L2-cold benchmarking by rotating weight copies larger than L2](<../methodology/l2-cold-weight-rotation-benchmarks.md>)
- [Gold-text NLL and retrieval model-quality gate calibrated against the gate's own round-off envelope](<../methodology/gold-text-nll-and-retrieval-model-quality-gate.md>)
- [Deterministic fixed-order reductions instead of float atomics](<./deterministic-fixed-order-reductions.md>)
- [Batch-invariant GEMM numerics (fixed shapes, pinned algorithms)](<./batch-invariant-gemm-numerics.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<../methodology/golden-reference-kernel-parity-gates.md>)
- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<../gemm-gemv/q8-0-planar-dp4a-gemv.md>)
- [Lab-to-engine gain transfer pitfalls](<../methodology/lab-to-engine-transfer-pitfalls.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<./match-reference-rounding-points.md>)

<!-- END GENERATED REFERENCES -->
