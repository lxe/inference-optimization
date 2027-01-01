---
id: phase-counters-with-weight-prefetch
name: Fuse dependent phases with work counters and load weights while waiting
category: launch-fusion
secondary_categories:
  - low-level-gpu
  - gemm-gemv
summary: >-
  Run several small dependent kernels as one launch. Workgroups claim each phase's work
  from a counter and load the next phase's weights before waiting for its inputs. A group
  waits only for work that other groups have already claimed, never for an unstarted group.
hardware:
  - Radeon 8060S (gfx1151)
hardware_features:
  - device-scope atomics with acquire and release ordering
  - wave32 workgroups of 256 threads
model_features:
  - low-rank residual mixer with four streams
  - Q8_0 down and up projections
models:
  - Qwen4-35B-A3B UD-Q4_K_XL
  - Qwen3.8-Flash-Next UD-Q4_K_XL
bottleneck: memory bandwidth
related:
  - graph-replay-safe-flags-and-dependency-counters
  - whole-block-persistent-layer-kernels
  - dynamic-chunk-claiming-attention
  - hyper-connection-fusion
  - sass-resource-build-gate
projects:
  - project: hipengine
    status: default
    date: 2026-12-30
    result: >-
      Qwen4-35B residual mixer on gfx1151: one launch instead of several cut 43.3 to
      31.0 us at four rows and 49.3 to 39.9 us at eight. Activations also changed from
      8-bit to FP16. Recorded draft checks gained only 0.3-0.5 ms of 25-34.
lineage:
  origin: >-
    hipEngine adapted the scheme of Gufo's HcMixQ8FusedKernel at revision 7906f0e and
    wrote its own arithmetic.
  credit:
    - gufo-org/gufo contributors
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/kernels/hip_gfx1100/moe/qwen4_exp_router.hip
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-qwen4-router-roles-vWHtSL7nRAF3.md
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/kernels/hip_gfx1100/fused/qwen4_exp_mixer.hip
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/tests/test_gpu_qwen4exp_gr_read_shared_gpu.py
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-qwen4-mixer-one-launch-Xi8xNvEI1OAm.md
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-qwen4-router-one-launch-m4lUE20MAJtk.md
---

## What it does

A chain of small kernels leaves the memory bus idle at every boundary, and a short phase
may have too few workgroups to fill it. In one launch, groups that run out of work in one
phase can start reading the weights of the next.

## How it works

1. **Claim work from a counter.** Each phase has a `taken` counter and a `done` counter.
   A group atomically takes items until none are left, then moves to the next phase. Do not
   assign items by workgroup number: a group that has not started would own work that others
   need.
2. **Load, then wait.** After claiming an item, load its first weights into registers. Only
   then wait for the previous phase's `done` counter. In [hipEngine's mixer](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/kernels/hip_gfx1100/fused/qwen4_exp_mixer.hip),
   the down projection loads eight steps ahead for up to four rows and four steps ahead
   for five to eight.
3. **Publish before counting.** Write the results, fence, then increment `done` with release
   ordering. One thread per group polls with acquire ordering and sleeps between reads. The
   rest wait at the group's barrier.
4. **Reset inside the launch.** The last group to exit zeroes the counters, so a recorded
   graph can replay without a host write. Zero them once before the first launch.

**Why unstarted groups cannot block the launch.** A group reaches the wait only after every item of the earlier phase
has been claimed. Running groups hold those items, and each item depends only on phases
before it. Groups that start late find nothing to claim and exit. A barrier across the
whole grid lacks this property: it needs every group resident at once.

## Results

One [residual mixer](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-qwen4-mixer-one-launch-Xi8xNvEI1OAm.md) over rotating weights on gfx1151:

| Rows | Before (µs) | One launch (µs) |
|---:|---:|---:|
| 1 | 33.7 | 31.0 |
| 4 | 43.3 | 31.0 |
| 8 | 49.3 | 39.9 |

The new kernel also uses FP16 instead of 8-bit activations, so these times do not isolate
the fusion. Recorded draft checks gained 0.3–0.5 ms of 25–34 because graph replay had
already removed most gaps between launches. Measure inside the recorded graph.

The [first fused router](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-qwen4-router-one-launch-m4lUE20MAJtk.md) went from 19.5 to 15 µs but later dropped dynamic claims.
When one group can finish the entire reduction, assign products statically and let
[the last group to publish](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/kernels/hip_gfx1100/moe/qwen4_exp_router.hip) select the experts, one wave per row. Only a completion
counter is needed. No group spins. [Six-row recorded passes](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-qwen4-router-roles-vWHtSL7nRAF3.md) fell from 31.01 to 30.53 ms
with identical bits.

## Tradeoffs and pitfalls

- **Loading further ahead uses registers.** Prefetching eight steps ahead caused spills
  at five or more rows and took 58 µs at eight rows. On a larger model, spills began
  at two rows; see the [build gate](<../methodology/sass-resource-build-gate.md>).
- **Sharing reads was slower.** Passing one read of the rows to eight waves through shared
  memory added 5–9 µs.
- **Test with the GPU partly occupied.** hipEngine's [progress test](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/tests/test_gpu_qwen4exp_gr_read_shared_gpu.py)
  holds three quarters of the GPU with another kernel and checks that the launch finishes.
  An idle GPU can hide a dependency on groups that have not started.
- **Give each launch in flight its own counters.** Two launches sharing them would claim
  each other's work.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/kernels/hip_gfx1100/moe/qwen4_exp_router.hip>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-qwen4-router-roles-vWHtSL7nRAF3.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/kernels/hip_gfx1100/fused/qwen4_exp_mixer.hip>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/tests/test_gpu_qwen4exp_gr_read_shared_gpu.py>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-qwen4-mixer-one-launch-Xi8xNvEI1OAm.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-qwen4-router-one-launch-m4lUE20MAJtk.md>)

## Related techniques

- [Graph-replay-safe flags, epoch counters and grid barriers](<./graph-replay-safe-flags-and-dependency-counters.md>)
- [Whole layer or block as one or two persistent launches (TileRT, sgl-muse-mega, FlyDSL)](<./whole-block-persistent-layer-kernels.md>)
- [Dynamic key-chunk claiming from an atomic counter in attention](<../attention-kernels/dynamic-chunk-claiming-attention.md>)
- [Hyper-connection (HC) mix and combine fusion](<../model-specific/hyper-connection-fusion.md>)
- [Zero-spill / register build gate before timing](<../methodology/sass-resource-build-gate.md>)

<!-- END GENERATED REFERENCES -->
