---
id: gfx1100-rocr-scratch-reserve-threshold
name: Lower HSA_SCRATCH_SINGLE_LIMIT on homogeneous gfx1100 to 16 MiB to release ROCr's per-process scratch reserve
category: hardware-os
secondary_categories:
  - offload-memory
  - serving-system
summary: >-
  On gfx1100, lowering ROCr's scratch threshold from 140 to 16 MiB frees 124 MiB per
  process per GPU. Going down to 8 MiB forced wide Qwen4 prefill kernels to allocate
  scratch on every launch, slowing 512-token prefill by 10% on the W7900.
hardware:
  - Radeon Pro W7900 (gfx1100)
  - RX 7900 XTX (gfx1100)
hardware_features:
  - ROCr 7.2.4 single-dispatch scratch reserve
  - rocprofv3 kernel trace with scratch-memory trace
  - HIP runtime loaded after process environment setup
model_features: []
models:
  - Qwen3.6-27B (Q4_K_M)
  - Qwen3.6-35B-A3B (UD-Q4_K_M)
  - Qwen4-35B-A3B (UD-IQ3_XXS, UD-Q4_K_XL)
bottleneck: VRAM capacity
related:
  - rocm-host-memory-reclaim-and-queue-pitfalls
  - gfx1151-unified-memory-gtt-setup-and-roof
  - per-arch-native-build-targets
  - wddm-sysmem-fallback-vram-budget
  - mechanical-isolated-cache-rocprof-workflow
  - analytic-roofline-fallback-when-pmc-broken
  - hardware-fixed-cost-constant-tables
projects:
  - project: hipengine
    status: superseded
    date: 2026-08-15
    result: "HSA_SCRATCH_SINGLE_LIMIT=8388608 on gfx1100 removed 128.6-131.1 MiB from clean
      whole-device peaks at 512/1K/4K/8K; every throughput median moved at most 0.235% and IDs stayed
      exact; cached 32-MiB crosscheck tracing showed one AOTriton attn_fwd family with 16 launches and
      16 x 314,572,800-byte allocation/free pairs retained under the lowered threshold"
  - project: hipengine
    status: default
    date: 2026-12-27
    result: "gfx1100 Qwen4-35B-A3B UD-IQ3_XXS on W7900: raising HSA_SCRATCH_SINGLE_LIMIT from
      8 to 16 MiB stopped wide Q8_0 and FP16 prefill kernels from allocating scratch per launch.
      512-token prefill 2,969 -> 3,313 tok/s; 32, 64 and 140 MiB add nothing (3,309-3,329). No
      change at 64/512/2,048 tokens for Gemma 4 UD-Q4_K_XL, Qwen3.6-35B Q4_K_M/UD-Q4_K_M and
      Qwen3.5-0.8B Q8_0/Q4_K_M. Costs 8 MiB VRAM per process. Scripts that called HIP before
      hipEngine loaded escaped the limit."
lineage:
  origin: "hipEngine gfx1100 scratch-reserve retention (commit 2026-08-15), documented in
    docs/ENVS.md, docs/RDNA3-TUNING-GUIDE.md section 7.3 and
    docs/reference/BENCHMARK-HARNESS-NOTES.md"
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/ENVS.md
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/reference/BENCHMARK-HARNESS-NOTES.md
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/RDNA3-TUNING-GUIDE.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-scratch-limit-UbXs6uGA6INd.md
    - https://github.com/shisa-ai/hipEngine/commit/af447f0fa7
---

## What it does

ROCr 7.2.4 reserves 140 MiB of scratch per process per GPU. A dispatch above the
threshold allocates scratch for that launch and releases it afterward. Lowering the
reserve saves VRAM until a frequently launched kernel crosses the threshold.

In hipEngine's first trace, only AOTriton `attn_fwd` needed scratch. Its 300 MiB
request exceeded even the stock limit. Later, wide Qwen4 prefill kernels needed more
than 8 MiB but fit within 16 MiB. This changed the cost of lowering the limit.

## How it works

**Set the variable before `libamdhip64` loads.** hipEngine sets
`HSA_SCRATCH_SINGLE_LIMIT=16777216` only when all recognized devices are gfx1100
and the user has not set a value. Set `146800640` to restore ROCr's 140 MiB default.

**Trace allocations per launch.** Run `rocprofv3 --kernel-trace --scratch-memory-trace`
and match each allocation/free pair to its kernel. The saved trace used a 32 MiB
threshold, not 8 MiB. Each of 16 `attn_fwd` launches requested 3,200 bytes per thread
and allocated and freed 314,572,800 bytes.

**Measure whole-device peaks.** The engine's allocator does not count the runtime
reserve. Compare fresh processes on the same host, record the threshold and check
throughput and generated IDs alongside peak VRAM.

## Results

In the [original 8 MiB test](https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/reference/BENCHMARK-HARNESS-NOTES.md)
on the RX 7900 XTX, throughput medians changed by at most 0.235%. Tracked bytes and
output IDs matched. Whole-device peaks fell by 128.641–131.070 MiB.

| Prompt tokens | Prefill (tok/s) | Decode (tok/s) | Peak reduction (MiB) |
|---:|---:|---:|---:|
| 512 | 973.457 | 33.521 | 130.180 |
| 1K | 1008.193 | 34.480 | 131.070 |
| 4K | 987.573 | 31.382 | 131.055 |
| 8K | 819.468 | 29.369 | 128.641 |

On the W7900 at 4K input and 128 output tokens, prefill changed from 883.024 to
884.762 tok/s (+0.197%) and decode from 26.545 to 26.517 tok/s (−0.106%). The
whole-device process delta fell from 16.776783 to 16.648766 GiB (−131.090 MiB).
The results are in `benchmarks/results/2026-08-15-gfx1100-rocr-scratch-reserve-retained.json`.

The [December 27 test](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-scratch-limit-UbXs6uGA6INd.md)
compared 8 and 16 MiB on the W7900. For Qwen4-35B-A3B UD-IQ3_XXS,
512-token prefill moved 2,969 -> 3,313 tok/s; 32/64/140 MiB produced 3,309-3,329 tok/s, within
noise of 16 MiB. Five other models (Gemma 4 UD-Q4_K_XL, Qwen3.6-35B Q4_K_M and UD-Q4_K_M, and
Qwen3.5-0.8B Q8_0 and Q4_K_M) showed no change at 64/512/2,048 tokens. The cost is 8 MiB of VRAM
per process relative to the 8 MiB setting.

## Tradeoffs and pitfalls

- Scripts that call HIP before hipEngine initializes the process bypass its default.
  Check the environment at library load time when comparing benchmark harnesses.
- A trace of one model can miss kernels used by another. Include the widest prefill
  projections in the trace before lowering the threshold on a new workload.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/ENVS.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/reference/BENCHMARK-HARNESS-NOTES.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/RDNA3-TUNING-GUIDE.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-scratch-limit-UbXs6uGA6INd.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/commit/af447f0fa7>)

## Related techniques

- [ROCm host-memory and queue pitfalls for offload engines on consumer Radeons](<./rocm-host-memory-reclaim-and-queue-pitfalls.md>)
- [Strix Halo GPU memory capacity and bandwidth limits](<./gfx1151-unified-memory-gtt-setup-and-roof.md>)
- [Per-architecture native build targets with compatibility keys](<./per-arch-native-build-targets.md>)
- [Size the VRAM cache below the card under Windows WDDM (sysmem fallback silently pages the excess)](<./wddm-sysmem-fallback-vram-budget.md>)
- [Mechanical isolated-cache rocprof workflow with compiler-activity and cache-mutation guards](<../methodology/mechanical-isolated-cache-rocprof-workflow.md>)
- [Analytic roofline fallback and kernel-body duplicate-work audit when hardware PMCs are unavailable](<../methodology/analytic-roofline-fallback-when-pmc-broken.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<../methodology/hardware-fixed-cost-constant-tables.md>)

<!-- END GENERATED REFERENCES -->
