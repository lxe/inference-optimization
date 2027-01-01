---
id: kfd-compute-queue-remap-stall-recovery
name: Recover a stuck KFD compute queue by remapping the process's queues
category: hardware-os
secondary_categories:
  - serving-system
  - methodology
summary: >-
  A watchdog remaps stalled compute queues without resubmitting the blocked HIP call.
  On gfx1151 the first remap freed all 83 stalls in a reproducer. A kernel deadlocked
  at a grid barrier resumes at the same barrier.
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - AMD Kernel Fusion Driver (KFD) user compute queues
  - AMDKFD_IOC_SET_CU_MASK ioctl
  - HIP blocking calls
  - ROCr
  - GPU_MAX_HW_QUEUES, GFXOFF and clock gating
models:
  - model-free Q4 WMMA prefill reproducer (gfx1151)
model_features:
  - blocking HIP calls that can hang
  - single-process compute queues
  - server request loop
bottleneck: other
related:
  - gfx1151-long-prefill-queue-stall-containment
  - cooperative-finalize-grid-barrier
  - flight-recorder-intermittent-gpu-stall-localization
  - rocm-host-memory-reclaim-and-queue-pitfalls
  - gfx1151-unified-memory-gtt-setup-and-roof
  - environment-anchored-gpu-telemetry
  - gfx1100-rocr-scratch-reserve-threshold
projects:
  - project: hipengine
    status: default
    date: 2026-12-24
    result: >-
      gfx1151 KFD stall recovery: a watchdog thread remaps the process's compute queues with
      AMDKFD_IOC_SET_CU_MASK while the original HIP call waits. It freed 83 of 83 reproduced
      stalls on the first attempt across 30 fresh processes (10 s each). A server completed
      1,585 requests in 600 s with one rescue. Two of about 900 forced remaps on mostly
      healthy work left the queue stopped. The guard retries until the call returns.
  - project: hipengine
    status: rejected
    date: 2026-12-24
    result: >-
      gfx1151 prevention tests: capping the clock at 2,000 MHz reduced the observed
      stall frequency but did not eliminate it (3 stalls in 2,367 bursts vs 20 in
      3,836 uncapped). Turning off all graphics clock gating gave 0 stalls in 723 bursts vs
      10 in 582 at stock, but stalled once in 2 earlier 10 s runs and needs root. Shifting
      code by four bytes did not generalize to other kernels.
lineage:
  origin: >-
    hipEngine tested KFD queue remapping on gfx1151 with a model-free Q4 WMMA
    prefill reproducer and a serving loop.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-stall-code-position-3Enc8IbBH8tK.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-stall-clock-cap-eqct08ht3UrV.md
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/core/gpu_stall.py
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/reference/DEBUG-GFX1151-STALL.md
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/reference/DEBUG-GFX1151-SERVING-STALL.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-stall-queue-remap-IzGPpG8ItO9E.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-stall-clock-gating-off-qjsP4GLOE72E.md
    - https://github.com/shisa-ai/hipEngine/commit/a400b31e52
    - https://github.com/shisa-ai/hipEngine/commit/3cd1d3f46
---

## What it does

A gfx1151 compute queue can stop advancing with work still pending and no HIP error.
While the caller waits, a watchdog asks KFD to unmap and remap the queue. This saves
and restores the resident waves so the original operation can finish without a GPU
reset or model reload. The cause of this intermittent stall remains unknown.

## How it works

1. hipEngine enables the [guard](https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/core/gpu_stall.py)
   by default on gfx1151 unless `HSA_CU_MASK` or `ROC_GLOBAL_CU_MASK` is set. An
   all-ones mask would override a user's compute-unit partition.
2. Arm the watchdog before a blocking HIP call. If the call is still waiting after
   two seconds, enumerate the process's compute queues on the affected gfx1151 devices.
3. Issue `AMDKFD_IOC_SET_CU_MASK` with an all-ones mask for each queue. KFD remaps
   the queue even if the mask is unchanged. The process needs no elevated privileges
   for its own queues.
4. Repeat at the same interval until the call returns. A forced remap can itself
   stop a healthy queue. Resubmitting the original operation could apply an update twice.

## Results

Measured on a Radeon 8060S (`gfx1151`) with the model-free stall reproducer and a serving
loop.

| Measurement | Result |
|---|---:|
| Stalls freed on first remap, 30 fresh processes × 10 s | 83 / 83 |
| Server run | 1,585 requests in 600 s, one rescue |
| Forced remaps on mostly healthy work | 2 of about 900 left the queue stopped; a retry freed the second |

**Settings tried as prevention.** Two interleaved 20 s runs each, counting stalls freed by
the rescue ([debugging notes](https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/reference/DEBUG-GFX1151-SERVING-STALL.md)):

| Setting | Stalls / bursts |
|---|---:|
| Stock | 10 / 582 |
| All graphics clock gating off (`profile_peak`, needs root) | 0 / 723 |
| Second queue launching one tiny workgroup every 1 ms | 4 / 669 |
| Instruction prefetch off | 16 / 531 |
| Waiting for the GPU after every launch | 14 / 536 |
| `GPU_MAX_HW_QUEUES=1` | 18 / 506 |
| GFXOFF disabled | 19 / 506 |

[Clock gating off](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-stall-clock-gating-off-qjsP4GLOE72E.md)
was the only clear effect in this set (one-sided p = 0.0003). It still stalled once in two
earlier 10 s runs, so hipEngine rejected it as a fix. In a separate interleaved test, a
2,000 MHz clock cap gave 3 stalls in 2,367 bursts against 20 in 3,836 uncapped
(one-sided p = 0.0083).

The [code-position test](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-stall-code-position-3Enc8IbBH8tK.md)
found 31 stalls in 2,372 bursts at offset 0 modulo 32 bytes, versus eight in 4,917 at the
other seven offsets. A four-byte shift saw none in 1,416 bursts, but other kernels still
stalled.

## Distinguishing a queue stall from a grid deadlock

A timeout can also mean [slow prefill](<./gfx1151-long-prefill-queue-stall-containment.md>).
Track [completion markers](<../methodology/flight-recorder-intermittent-gpu-stall-localization.md>)
independently of the watchdog. If repeated remaps leave one queue holding nearly every
wave slot, check where those waves are waiting.

In a [two-server incident](https://github.com/shisa-ai/hipEngine/commit/a400b31e52),
Qwen4 and NemoChonk Nano requests stopped for 16 minutes. The Qwen4 guard issued 121
remaps in the first 240 s. Ending Qwen4 freed the other server.

The pair hung in three of three trials. In the third, Qwen4 retired no packets in
12 s while Nano retired 94. Power was low for the GPU clock. The [wave capture](https://github.com/shisa-ai/hipEngine/commit/3cd1d3f46)
placed 1,276 of 1,280 slots in `qwen4_exp_gr_decode_fused_kernel`: 957 waves waited
at workgroup barriers and 319 spun in one loop. The kernel needed all 320 four-wave
workgroups to reach a [grid barrier](<../attention-kernels/cooperative-finalize-grid-barrier.md>).
Nano kept using the last four slots. Remapping restored the waiting waves without
letting the missing workgroup start.

Splitting the kernel back into three launches preserved the bits. Six more trials
with the same pair and one with two Qwen4 servers finished without a remap. Plain
decode slowed by 1–4%; drafted decode ran at the previous rate.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-stall-code-position-3Enc8IbBH8tK.md>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-stall-clock-cap-eqct08ht3UrV.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/core/gpu_stall.py>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/reference/DEBUG-GFX1151-STALL.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/reference/DEBUG-GFX1151-SERVING-STALL.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-stall-queue-remap-IzGPpG8ItO9E.md>), [Citation 8](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-stall-clock-gating-off-qjsP4GLOE72E.md>), [Citation 9](<https://github.com/shisa-ai/hipEngine/commit/a400b31e52>), [Citation 10](<https://github.com/shisa-ai/hipEngine/commit/3cd1d3f46>)

## Related techniques

- [gfx1151 long-prefill no-progress hazard: queue policy, containment paths and row constraints](<./gfx1151-long-prefill-queue-stall-containment.md>)
- [Cooperative finalize / spin merge across a co-resident grid](<../attention-kernels/cooperative-finalize-grid-barrier.md>)
- [Same-stream fence-marker flight recorder and elimination matrix for intermittent GPU stalls](<../methodology/flight-recorder-intermittent-gpu-stall-localization.md>)
- [ROCm host-memory and queue pitfalls for offload engines on consumer Radeons](<./rocm-host-memory-reclaim-and-queue-pitfalls.md>)
- [Strix Halo GPU memory capacity and bandwidth limits](<./gfx1151-unified-memory-gtt-setup-and-roof.md>)
- [GPU telemetry from the active ROCm installation](<./environment-anchored-gpu-telemetry.md>)
- [Lower HSA_SCRATCH_SINGLE_LIMIT on homogeneous gfx1100 to 16 MiB to release ROCr's per-process scratch reserve](<./gfx1100-rocr-scratch-reserve-threshold.md>)

<!-- END GENERATED REFERENCES -->
