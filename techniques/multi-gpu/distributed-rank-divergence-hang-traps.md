---
id: distributed-rank-divergence-hang-traps
name: "Distributed rank-divergence hang traps in multi-GPU LLM serving"
category: multi-gpu
secondary_categories:
  - serving-system
  - methodology
summary: "Five recurring rank-divergence deadlock traps observed on 8x H200 TP=EP=8 serving: Triton compile-time specialization on integer 1 crashing only rank 1 (600 s NCCL watchdog), per-rank local setup/exception guards, a BF16 layer-0 skipping an NVFP4 pipeline trigger for layer 1 (300 s scheduler watchdog), a HiCache quiet-sync counter placed after a rank-local early return, and single-rank duplicate IPCManager registration causing rank 0 to pick a different all-reduce backend."
hardware:
  - "8x H200 SXM (sm_90a) NVLink node"
hardware_features:
  - NVLink
  - NCCL collectives
  - Gloo host collectives
  - CUDA IPC and symmetric memory multicast
  - Triton JIT specialization
models:
  - Muse Spark Open 816B-A42B NVFP4
model_features:
  - "TP=8 / EP=8"
  - Heterogeneous BF16 layers 0 and 61 plus 60 NVFP4 MoE layers
  - Hierarchical host KV cache
bottleneck: other
related:
  - remove-scheduler-host-collectives
  - vmm-symmetric-memory-not-legacy-ipc
  - custom-allreduce-size-threshold-tuning
  - triton-mid-run-compile-census
  - symmetric-memory-epoch-flag-barriers
projects:
  - project: "other:sudhendra-okc-2026"
    status: adopted
    date: 2026-11-13
    result: "Diagnosed and fixed 5 distinct 8-GPU TP=EP=8 deadlock classes on SGLang v0.5.23 (600 s NCCL abort on rank-1 Triton int-1 specialization; 300 s scheduler watchdog on BF16 layer-0 trigger gap; Gloo quiet-sync counter placement; rank-0 duplicate IPCManager backend split; local multicast guard) via lockstep MIN all-reduce gates and pre-return counter updates"
lineage:
  origin: "Original multi-GPU failure forensics and defensive lockstep invariants from 8x H200 TP=EP=8 SGLang v0.5.23 serving optimization on Meta Muse Spark Open (Nov 8-13, 2026)."
  credit:
    - "Sudhendra Kambhamettu (@Sudhendra)"
  confidence: high
  source_urls:
    - "https://github.com/Sudhendra/open-kernel-challenge-2026"
---

## What it does

In multi-GPU tensor-parallel and expert-parallel serving, any control-flow branch, compile-time specialization, exception handler, or counter update that behaves differently on even one rank turns a benign local error or cache miss into a full-node NCCL or Gloo deadlock (typically surfacing only after a 300 s scheduler watchdog or 600 s NCCL timeout). This entry catalogs five concrete rank-divergence hang traps encountered and resolved during 8x H200 SGLang serving engineering, together with the lockstep invariants that prevent them.

## How it works

Each trap stems from a subtle asymmetry where one rank either skips a collective, enters a different collective, or waits forever on a cross-layer signal that another code path omitted:

1. **Triton compile-time specialization on scalar integer `1` (breaks rank 1 only).**
   Triton specializes any plain scalar integer kernel argument whose runtime value equals `1` as a compile-time constant (`constexpr`-like specialization). Passing `rank` as a plain integer argument into a Triton kernel where the body called `rank.to(tl.int64)` caused a `CompilationError` exclusively on **rank 1**, while ranks 0 and 2–7 compiled and ran normally. Rank 1 exited the setup block early, bypassed the second `dist.barrier`, and entered the final verdict all-reduce while peers waited at the barrier—hanging 7 ranks at collective sequence number 6 until the **600 s** NCCL watchdog aborted.
   - *Fix:* Never pass `rank` (or any per-rank integer that can take value `1`) as a specializable scalar if the kernel invokes tensor methods like `.to()` on it; pass it via a 1-element device tensor or perform integer arithmetic without method calls, and always synchronize setup verdicts across all ranks.

2. **Per-rank local setup guards and asymmetric exception catching.**
   Guarding a collective-backed feature with a rank-local check such as `if multicast_ptr == 0: return` hangs immediately if a single rank fails multicast allocation while peers proceed into setup collectives. Similarly, catching a setup exception locally and disabling an optimization on one rank leaves peers routing or communicating under the enabled path—causing either a hang or silent numerical corruption.
   - *Fix:* Execute all distributed initialization through a `run_in_lockstep` helper: each rank records a local `ok` integer inside `try/except`, then **unconditionally outside `try`** every rank participates in a `MIN` all-reduce over `ok` at every setup phase. If any rank reports `0`, all 8 ranks disable the feature together.

3. **Heterogeneous layer-0 pipeline trigger gap.**
   When pipelining asynchronous cross-layer work (such as launching layer `N+1`'s multicast weight copy and setting its readiness flag from layer `N`'s NVFP4 MoE pass), heterogeneous layer stacks break the induction base case: in Muse Spark Open, layer 0 is a BF16 layer that does not execute the NVFP4 replica pass, so layer 1's copy/flag was never triggered. Boot warmup passed because warmup chunks started at prefix length `0` (where dynamic tables stayed inactive); the very first prefix-continuing serving chunk spun forever waiting on layer 1's flag until the **300 s** scheduler watchdog terminated the engine.
   - *Fix:* Emit layer 1's initial pipeline trigger explicitly at chunk entry / layer-0 exit, and ensure boot self-tests exercise non-zero prefix lengths so active-table paths run before serving traffic.

4. **Collective-gating counter placed after a rank-local early return.**
   To eliminate idle per-step host Gloo all-reduces in hierarchical KV caching (HiCache quiet-sync throttling), the engine tracked transfer attempts with a counter to decide when ranks must synchronize. Placing that counter increment *after* a rank-local host-eviction early return caused a Gloo deadlock: during normal execution, KV write-back legitimately returns `0` on a subset of ranks, so those ranks returned early without incrementing the counter while other ranks incremented and entered the Gloo collective.
   - *Fix:* Update any counter that governs collective entry strictly *before* any rank-local early return, or gate collectives exclusively on already-synchronized scheduler state.

5. **Single-rank duplicate singleton registration splitting collective backends.**
   Calling `_init_ipc_manager()` directly inside a precompilation helper without `cache_once` caused `lazy_register_class` inside `CustomAllReduceV2` to raise `"Overriding sgl.IPCManager"` on **rank 0 only**. Rank 0 caught the initialization failure and fell back to `symm_mem`, while ranks 1–7 stayed on `car_1shot_push` and spun indefinitely waiting for rank 0 on the custom all-reduce channel.
   - *Fix:* Guard process-wide custom-op/IPC registrations with `cache_once`, and synchronize the chosen collective backend ID across all ranks after initialization so a backend mismatch fails fast with an explicit error instead of hanging.

## Why it fits the hardware and the model

All five bugs only manifest on multi-GPU nodes (`TP=8 / EP=8` on 8x H200 SXM) and are invisible to single-GPU unit tests. Furthermore, several depend on realistic model and workload features: heterogeneous layer types (BF16 layers 0 and 61 bracketing 60 NVFP4 MoE layers), hierarchical host KV write-back asymmetry across ranks, and prefix-continuing multi-turn requests that differ from zero-prefix boot warmups. On 8-GPU nodes, every unguarded hang wastes 5–10 minutes of wall time per failure waiting for scheduler or NCCL watchdogs.

## Results

| Trap | Date observed | Failure signature on 8x H200 | Verified fix |
|---|---|---|---|
| Triton int `1` scalar specialization | 2026-11-13 | `CompilationError` on rank 1 only; 7 peers hung at NCCL SeqNum 6 until **600 s** watchdog abort | Avoid `.to()` on scalar rank arg + lockstep setup barrier |
| Local multicast / `try-except` guard | 2026-11-13 | Collective mismatch hang or silent routing corruption on partial-rank setup failure | Unconditional `MIN` all-reduce outside `try` (`run_in_lockstep`) |
| BF16 layer-0 pipeline trigger gap | 2026-11-13 | Boot warmup passed (prefix 0); first prefix-continuing chunk hung until **300 s** scheduler watchdog | Explicit layer-1 trigger from layer-0 boundary + nonzero-prefix boot test |
| HiCache quiet-sync counter after early return | 2026-11-11 | Gloo collective deadlock when subset of ranks returned 0 write-backs | Move counter bump ahead of rank-local early return |
| Duplicate `IPCManager` registration | 2026-11-08 | Rank 0 fell back to `symm_mem` while ranks 1–7 spun in `car_1shot_push` | Protect singleton init with `cache_once` + verify uniform backend |

## Tradeoffs and failure modes

- **Lockstep checks add negligible setup overhead, never steady-state cost.** Running `MIN` all-reduces during one-time engine initialization or table rebuild adds microseconds once and zero runtime overhead inside captured decode/prefill graphs.
- **Zero-prefix boot warmups hide state-dependent deadlocks.** Any optimization gated on non-empty prefix history, non-zero eviction counts, or specific batch shapes can pass engine startup cleanly and hang on the first real multi-turn request unless pre-deployment tests replay those exact state transitions across >=2 ranks.
- **Single-rank Triton compilation errors remain easy to reintroduce.** Because Triton also treats `0` and `1` specially in heuristic/specialization paths, any Triton kernel receiving `rank`, `batch_size`, or per-rank shard counts should be smoke-tested across values `{0, 1, 2}` (or on at least 2 ranks) before 8-GPU deployment.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Sudhendra/open-kernel-challenge-2026](<https://github.com/Sudhendra/open-kernel-challenge-2026>)

## Related techniques

- [Take blocking per-step gloo collectives off the scheduler host loop](<../serving-system/remove-scheduler-host-collectives.md>)
- [Use symmetric-memory rendezvous, not legacy CUDA IPC, for peer access to VMM-allocated memory](<./vmm-symmetric-memory-not-legacy-ipc.md>)
- [Custom all-reduce algorithm table tuned by message size (one-shot push, two-shot pull, multicast two-shot)](<./custom-allreduce-size-threshold-tuning.md>)
- [Triton mid-run compile census](<../serving-system/triton-mid-run-compile-census.md>)
- [Coarsened symmetric-memory barriers with per-peer staging slots and epoch-numbered flags](<./symmetric-memory-epoch-flag-barriers.md>)

<!-- END GENERATED REFERENCES -->
