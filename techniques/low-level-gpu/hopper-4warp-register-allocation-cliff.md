---
id: hopper-4warp-register-allocation-cliff
name: "Hopper 4-warp register allocation cliff when adding a lone producer warp"
category: low-level-gpu
secondary_categories:
  - attention-kernels
  - moe
summary: "Hopper (sm_90a) allocates CTA registers across 4 sub-partitions in 4-warp (128-thread) quanta, so adding even a single extra producer warp past 16 warps (512 -> 544 or 576 threads) rounds up to a 20-warp quantum and drops the per-thread cap from 128 to 96 registers—triggering spills and C7512 wgmma serialization (4x slowdown at 640 threads in FP8 prefill attention). Folding TMA issue into consumer warpgroup 3 thread 0 keeps 512 threads at 128 regs with 0 spills."
hardware:
  - "H200 SXM (sm_90a)"
hardware_features:
  - 64K 32-bit register file per SM (4 x 16K sub-partitions)
  - 4-warp (warpgroup) register allocation quantum
  - setmaxnreg.sync.aligned
  - wgmma
  - TMA bulk copy
  - "__launch_bounds__ / __maxnreg__"
models:
  - Muse Spark Open 816B-A42B NVFP4
model_features:
  - FP8 prefill attention (head_dim 64)
  - Persistent NVFP4 W4A16 MoE
bottleneck: compute
related:
  - setmaxnreg-producer-consumer-register-split
  - ptxas-wgmma-serialization-avoidance
  - launch-bounds-register-cap-occupancy
  - producer-warp-load-ownership
  - warp-specialized-attention-producer
  - sass-resource-build-gate
projects:
  - project: "other:sudhendra-okc-2026"
    status: adopted
    date: 2026-10-29
    result: "H200 FP8 prefill attention: adding 1 producer warp to 4 consumer WGs (512 -> 544 thr) dropped budget 128 -> 96 regs with spills + C7512 (640 thr spilled 0.7-2.4 KB, 4x slower: 5.6-6.1 vs 1.41 ms); having consumer WG3 thread 0 issue TMA 4 tiles ahead kept 512 thr at 128 regs / 0 spills, gaining 1.08-1.15x attention and lifting whole-layer score 1.7997x -> 1.8127x"
lineage:
  origin: "Original Hopper sm_90a register-quantum characterization and consumer-issued TMA design across FP8 prefill attention and persistent/WGS NVFP4 MoE kernels on NVIDIA H200 SXM with CUDA 13.0 ptxas (Oct 28 - Nov 1, 2026)."
  credit:
    - "Sudhendra Kambhamettu (@Sudhendra)"
  confidence: high
  source_urls:
    - "https://github.com/Sudhendra/open-kernel-challenge-2026"
---

## What it does

When scaling a Hopper (`sm_90a`) `wgmma` kernel up to 4 consumer warpgroups (512 threads = 16 warps), adding a single extra warp (544 threads = 17 warps) or two warps (576 threads = 18 warps) as a lightweight TMA producer causes an abrupt **register-allocation cliff**: the SM rounds the CTA into a **20-warp (640-thread)** allocation quantum and slashes the per-thread register cap from **128 down to 96 registers**. That sudden 25% register drop overflows `wgmma` accumulators into local memory spills and triggers `ptxas` `C7512` `wgmma` serialization (a 3–5x collapse).

Keeping the CTA strictly on a 4-warp multiple (512 threads) by eliminating the dedicated producer warp—and instead having a single consumer thread (warpgroup 3, thread 0) issue asynchronous TMA bulk copies 4 tiles ahead into a multi-stage shared-memory ring—preserves the full 128-register budget with zero spills and zero `wgmma` serialization.

## How it works

An H200 SM holds 65,536 32-bit registers divided across 4 warp-scheduler sub-partitions of 16,384 registers each. Warps of a CTA distribute across those 4 sub-partitions, so the heaviest sub-partition holds `ceil(W / 4)` warps. The maximum per-thread register budget (rounded down to the hardware 8-register granularity) is:

```text
max_regs_per_thread = floor(16,384 / (ceil(W / 4) * 32) / 8) * 8
```

This creates sharp step-function cliffs whenever `W` crosses a multiple of 4:

| CTA threads (`W` warps) | `ceil(W / 4)` warps/sub-partition | Rounded quantum | Max regs/thread | Notes |
|---:|---:|---:|---:|---|
| 320 (10 warps) | 3 | 12 warps (384 thr) | **168** | `__launch_bounds__(320)` caps at 168, not 204 |
| 384 (12 warps) | 3 | 12 warps (384 thr) | **168** | `384 * 168 = 64,512 / 65,536` regs (0 room for +8 regs) |
| 512 (16 warps) | 4 | 16 warps (512 thr) | **128** | Fits 4 FP16-accum `wgmma` consumer WGs cleanly |
| **544 (17 warps)** | **5** | **20 warps (640 thr)** | **96** | **+1 warp loses 32 regs/thread across the entire CTA** |
| **576 (18 warps)** | **5** | **20 warps (640 thr)** | **96** | 16 consumer + 2 producer warps locked to 96 regs |
| 640 (20 warps) | 5 | 20 warps (640 thr) | **96** | 4 consumer WGs + 1 producer WG |

Three additional CUDA 13.0 `ptxas` constraints compound this cliff:

1. **`__launch_bounds__` enforces the ceiling even with `setmaxnreg`.** `ptxas` caps compilation at the `__launch_bounds__` register ceiling regardless of `setmaxnreg` (though `__maxnreg__(N)` overrides cleanly), and `setmaxnreg.sync.aligned` operates only on whole 4-warp warpgroups—a 2-warp producer group cannot legally donate registers via `setmaxnreg`.
2. **Consumer-issued TMA avoids crossing the 16-warp boundary.** Because TMA bulk copy is asynchronous and issued by a single elected thread, dedicating an extra warp solely to issue TMA is unnecessary when the CTA already sits at 16 warps. In 4-warpgroup FP16-accumulator FP8 prefill attention, deleting the producer warp and having consumer warpgroup 3 thread 0 issue K/V TMA copies 4 tiles ahead into a 6-stage ring kept the CTA at exactly 512 threads (**128 regs, 0 spills, 0 `C75xx`**).
3. **Producer-budget `ptxas` hoisting spill trap under `setmaxnreg`.** Even in a 12-warp (384-thread) persistent MoE kernel where `setmaxnreg` legitimately splits 168 launch registers into 40 producer + 232 consumer registers, flattening an always-true runtime flag test in the producer loop allowed `ptxas` to hoist both TMA addresses and transfer sizes into one basic block—overflowing the producer's 40-register budget (`0/0` spills jumped to `16 B / 12 B` and `24 B / 36 B` across templates). Keeping the runtime branch restored `0/0` spills.

## Why it fits the hardware and the model

FP8 prefill attention (`head_dim = 64`) on H200 SXM is `MUFU.EX2` per-warp latency bound at 3 warpgroups/CTA, so moving from 3 to 4 consumer warpgroups is essential to saturate SFU issue slots (halving `QK^T` accumulators from 64 to 32 registers via FP16 accumulation lets each consumer fit inside 128 registers, but *not* inside 96 registers). Similarly, decode stream-K weight-streaming MoE kernels using 16 consumer + 2 producer warps (576 threads) are pinned to the 20-warp 96-register cliff, preventing tile-size doublings (64 -> 128 tokens) without a full thread-count redesign; and 384-thread prefill MoE small-tile kernels already consume `64,512 / 65,536` registers at 168 regs/thread, leaving zero margin for +8 registers.

## Results

Measured on NVIDIA H200 SXM (`sm_90a`, CUDA 13.0 `ptxas`, Oct 28 – Nov 1, 2026):

| Kernel & Thread Configuration | Quantum / Reg Cap | Spills & `ptxas` Status | Measured Performance |
|---|---:|---|---|
| Prefill FP8 attn, 4 consumer WGs + 1 producer warp (544 thr) | 20-warp / 96 regs | Spills + `C7512` `wgmma` serialization | Rejected at build gate |
| Prefill FP8 attn, 5 WGs (640 thr, 128-key / 64-key tiles) | 20-warp / 96 regs | **0.7–2.4 KB** spills (128-key) / **180–640 B** spills (variants) + `C7512` | **4x slower** on long full attn (**5.6–6.1 ms** vs **1.41 ms**) |
| Prefill FP8 attn, 4 consumer WGs, WG3 thr 0 TMA 4 tiles ahead (512 thr) | 16-warp / **128 regs** | **0 spills, 0 `C75xx`** | **1.146x** long full, **1.083x** turn-4 full, **1.080x** 16k sliding; whole-layer judge **1.7997x -> 1.8127x** |
| Persistent NVFP4 MoE (384 thr, `setmaxnreg` 40 / 232) | 12-warp / 168 launch | Flattening producer flag raised spills `0/0 -> 16/12 B` & `24/36 B` | Restoring runtime branch returned `0/0` spills |
| Stream-K WGS MoE (576 thr = 18 warps) | 20-warp / 96 regs | Doubling tile 64->128 exceeds 64K register file | Ruled out without thread-count redesign |

## Tradeoffs and failure modes

- **Consumer-issued TMA shares a warpgroup with compute.** Having warpgroup 3 thread 0 issue TMA copies slightly perturbs that warpgroup's instruction stream compared to a dedicated producer warpgroup; keeping 4 tiles in flight into a 6-stage ring hides the issue cost as long as TMA descriptors are precomputed and consumer warps do not stall behind turn barriers.
- **No `setmaxnreg` rescue for partial warpgroups.** Because `setmaxnreg.sync.aligned` requires full 128-thread warpgroups, you cannot use a 1-warp or 2-warp producer to donate registers to consumers; either keep the producer inside the consumer warpgroups (staying on a 4-warp multiple) or commit a full 128-thread producer warpgroup and verify that the remaining consumer warpgroups still fit in the SM's 65,536-register pool.
- **Always enforce a zero-spill, zero-`C75xx` compile gate.** Crossing a 4-warp boundary often still compiles and passes numerical correctness while silently spilling or serializing `wgmma` by 3–5x. Compiling with `-Xptxas -v` and failing the build on any `C75xx` warning or non-zero spill catches the cliff immediately before GPU benchmarking.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Sudhendra/open-kernel-challenge-2026](<https://github.com/Sudhendra/open-kernel-challenge-2026>)

## Related techniques

- [setmaxnreg register rebalancing between producer and consumer warpgroups](<./setmaxnreg-producer-consumer-register-split.md>)
- [Avoiding ptxas wgmma serialization (C751x warnings) and Hopper codegen traps](<./ptxas-wgmma-serialization-avoidance.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<./launch-bounds-register-cap-occupancy.md>)
- [Which warps own operand loads: dedicated loader warps vs consumer-owned loads](<./producer-warp-load-ownership.md>)
- [Warp-specialized producer/consumer attention (copy warps feed MMA warpgroups)](<./warp-specialized-attention-producer.md>)
- [Zero-spill / register build gate before timing](<../methodology/sass-resource-build-gate.md>)

<!-- END GENERATED REFERENCES -->
