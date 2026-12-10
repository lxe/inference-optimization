---
id: device-initiated-expert-pair-push-combine
name: "Device-initiated MoE epilogue pair-push directly into owning ranks' symmetric combine slots"
category: multi-gpu
secondary_categories:
  - moe
  - prefill-batching
  - offload-memory
summary: "In EP8 sequence-parallel prefill, having the persistent grouped NVFP4 MoE GEMM2 epilogue
  write each routed (token, k) output row directly into the owning GPU's peer-mapped symmetric slot
  over NVLink overlaps expert-output transport with the entire 2.20 ms expert kernel, deletes the
  0.351 ms/layer serial combine kernel, removes 268 MB/layer of local HBM traffic and 1.09 GB of
  transient buffer, and shifts per-route RMSNorm plus deterministic FP32 k-order reduction to the
  owner rank (+2.5% at 32 users, -3.0% cold-storm TTFT p90, +1.06% judge-walk on 8x H200)."
hardware:
  - "8x H200 SXM (sm_90a) NVLink node"
  - "4x H200 SXM (sm_90a) NVLink node"
hardware_features:
  - "NVLink / NVSwitch"
  - "peer-mapped symmetric memory"
  - "posted SM stores in persistent TMA/wgmma epilogue"
  - "CUDA graphs"
models:
  - "Muse Spark Open 816B-A42B NVFP4 + Muse-Spark-Open-DFlash2 drafter"
model_features:
  - "EP8 persistent grouped NVFP4 MoE (256 experts, top-8, hidden 4096)"
  - "per-(token, expert) post-expert RMSNorm applied before top-k weighted sum"
  - "sequence-parallel prefill (16,384 tokens, 2,048 rows per owner rank)"
bottleneck: other
related:
  - gemm-epilogue-writes-into-peer-comm-buffers
  - moe-expert-output-transport-on-copy-engines
  - fused-moe-combine-finalize
  - symmetric-memory-epoch-flag-barriers
  - hybrid-dense-ce-sparse-sm-expert-input-push
  - sequence-parallel-layernorm-rs-ag
  - grouped-nvfp4-w4a16-prefill-moe-gemm
projects:
  - project: other:sudhendra-okc-2026
    status: adopted
    date: 2026-11-19
    result: "4x H200 8-rank-volume emulation: -0.092 to -0.137 ms/layer uniform and -0.100 to
      -0.123 ms/layer skewed (mean -0.113 ms/layer = -6.8 ms/chunk), deleting the 0.351 ms/layer
      combine kernel (0.518 ms p90), 268 MB/layer local HBM traffic, and 1.09 GB transient buffer;
      8x H200 paired A/Bs: +2.5% at 32 users, 32-user cold-storm TTFT p90 -3.0% (48.75 vs 50.24 s
      and 49.00 vs 50.44 s), +1.06% judge-walk composite; FP32 owner pair fold cut latency 72.5 ->
      46.5 us at 2,048 rows and max error vs FP64 from 0.077-0.111 to 0.031"
lineage:
  origin: "Original persistent MoE epilogue pair-push and owner-side FP32 fold implementation in
    SGLang during the Open Kernel Challenge 2026 serving track, inspired by device-initiated
    one-sided puts and output-side reduction in Hwu, Kirk, and El Hajj, Programming Massively
    Parallel Processors (5th ed., Ch. 22.2 and Ch. 23.5)."
  credit:
    - "Sudhendra Kambhamettu (@Sudhendra)"
  confidence: high
  source_urls:
    - https://github.com/Sudhendra/open-kernel-challenge-2026
---

## What it does

In sequence-parallel (SP) prefill with EP=8, the persistent grouped NVFP4 MoE kernel computes routed expert outputs over roughly **2.20 ms/layer** while NVLink sits idle. In a conventional split design, GEMM2 writes all routed rows to a local HBM buffer `y[max_rows, 4096]`, and a separate serial combine kernel (`_grouped_combine_kernel`, averaging **0.351 ms/layer** and **0.518 ms p90** = **~21 ms** per 16k chunk across 60 layers) reads `y` back, applies post-expert RMSNorm and router weights, sums partial outputs, and pushes them to token owners ahead of the reduce-scatter barrier.

Device-initiated pair push eliminates that entire local write-read-combine round-trip: GEMM2's epilogue stores each routed `(token, k)` row directly into the token-owning rank's peer-mapped symmetric-memory slot over NVLink as tiles complete. After a symmetric barrier, each owner rank runs a fast local fold kernel over its 8 received `(token, k)` slots, performing per-route RMSNorm, weighting, and deterministic FP32 accumulation in fixed `k` order.

## How it works

1. **Precompute per-row remote destinations during gather.** Inside `moe_gather_kernel`, compute an int64/pointer table `row_dst[row]` giving the exact peer-mapped symmetric-memory address for each routed row:
   ```text
   owner_rank = tok // rows_per_owner
   local_tok  = tok % rows_per_owner
   row_dst[row] = symm_peer_base[owner_rank] + (local_tok * top_k + k) * row_bytes
   ```
   Here `rows_per_owner = 2,048`, `top_k = 8`, and `row_bytes = 8,192` (4,096 BF16 elements). Padding rows receive `row_dst[row] = 0` and skip stores.
2. **One-sided epilogue puts inside GEMM2.** As each persistent tile finishes GEMM2, the epilogue issues posted global stores directly to `row_dst[row]` over NVLink. Because transport streams out incrementally over the full **2.20 ms** expert kernel, NVLink traffic overlaps completely with compute.
3. **Delete local `y` buffer and serial combine kernel.** Removing `_grouped_combine_kernel` eliminates **268 MB/layer** of local HBM traffic and **1.09 GB** of transient `y` output buffer while reusing the exact same **134 MB/rank** symmetric slot footprint (`[2048, 8, 4096]` BF16).
4. **Barrier + owner-side deterministic FP32 fold.** After the post-MoE symmetric-memory barrier ensures every peer's posted stores are visible, each rank executes `_pair_fold_kernel` locally on its `[2048, 8, 4096]` received slots: applying the per-`(token, expert)` post-expert RMSNorm, multiplying by the router weight, accumulating all 8 routes in **FP32** in fixed `k = 0..7` order, and writing one BF16 rounded output per owned token.

## Why it fits the hardware and the model

- **Idle NVLink during persistent MoE.** Copy-engine two-half splitting of MoE failed on Hopper because each extra kernel call re-streams the 906 MB expert weight bank (see [moe-expert-output-transport-on-copy-engines](<../moe/moe-expert-output-transport-on-copy-engines.md>)). Writing directly from the single persistent GEMM2 epilogue overlaps communication with the entire 2.20 ms MoE kernel without re-reading a single byte of weights.
- **Natural match for post-expert per-route RMSNorm.** Muse Spark Open applies RMSNorm per `(token, expert)` *before* the weighted top-8 sum. Delivering each `(token, k)` pair intact into its dedicated `[local_tok, k]` slot on the owner keeps normalization exact and avoids extra local-memory passes.
- **Deterministic FP32 reduction beats per-hop BF16 rounding.** Summing all 8 received slots in FP32 at the owner with a single BF16 rounding both improves numerical accuracy over per-hop BF16 ring reductions and executes faster than BF16 hopping.

## Results

| Measurement | Hardware & Conditions | Result |
|---|---|---|
| 8-rank-volume emulation (uniform routing) | 4x H200 SXM, 2 runs, 200 CUDA-graph replays | **-0.092 / -0.137 ms/layer** net (expert kernel +0.095 to +0.16 ms/layer from remote writes, minus deleted 0.351 ms combine) |
| 8-rank-volume emulation (skewed routing) | Same | **-0.123 / -0.0995 ms/layer** net (overall mean **-0.113 ms/layer = -6.8 ms/chunk**); bit-exact on deterministic routes |
| Publisher-warp store offload ablation | Same | **+0.015 / -0.014 ms/layer** (null) — proves the ~0.11 ms expert slowdown is fabric/receiver-HBM/L2 contention, not MMA-warp store issue |
| Owner-side `_pair_fold_kernel` FP32 upgrade | 1x H200 SXM, CUDA graph | Latency **8.1 -> 5.5 us** (128 rows), **9.8 -> 6.3 us** (256 rows), **72.5 -> 46.5 us** (2,048 rows); max error vs FP64 **0.077–0.111 -> 0.031** |
| End-to-end paired A/Bs (two pairs) | 8x H200 SXM, SGLang v0.5.23 | **+2.5%** throughput at 32 users; 32-user cold-storm TTFT p90 **-3.0%** in both pairs (**48.75 vs 50.24 s** and **49.00 vs 50.44 s**); **+1.06%** judge-walk composite |
| Memory footprint | 8x H200 SXM | Deletes **1.09 GB** transient `y` buffer; keeps **134 MB/rank** symmetric slot footprint unchanged |

Shipped in the final verified 8x H200 serving stack (**3.073x** geometric-mean frontier speedup over stock SGLang).

## Tradeoffs and failure modes

- **Fabric and receiver-L2/HBM contention eats part of the deleted combine.** Although deleting `_grouped_combine_kernel` removes **0.351 ms/layer** (mean), concurrent remote NVLink stores inside GEMM2 slow the expert kernel itself by **+0.095 to +0.16 ms/layer**, leaving a net **~0.113 ms/layer** (~6.8 ms/chunk) gain. Offloading half of the remote stores from MMA consumer warps to the publisher warp produced zero speedup (`+0.015 / -0.014 ms`), confirming the penalty is memory-subsystem/fabric contention rather than warp-issue overhead.
- **Symmetric-memory footprint scales with `rows_per_owner * top_k * hidden`.** At `2,048 x 8 x 4,096` BF16, each rank needs **134 MB** of symmetric memory. Much larger chunks or higher `top_k` values inflate the symmetric buffer linearly; if the architecture does *not* require per-route post-expert RMSNorm, pre-reducing multiple local routes on the sender before pushing can shrink the slot size by up to `top_k`.
- **Requires peer-mapped symmetric memory and a post-MoE barrier.** All ranks must map each other's combine buffers ahead of CUDA-graph capture, and the owner-side fold kernel must wait behind a full cross-rank barrier so every peer's posted epilogue stores have landed.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Sudhendra/open-kernel-challenge-2026](<https://github.com/Sudhendra/open-kernel-challenge-2026>)

## Related techniques

- [GEMM epilogue stores straight into peer or all-reduce buffers](<./gemm-epilogue-writes-into-peer-comm-buffers.md>)
- [MoE expert-output reduce-scatter on copy engines and split-half MoE pipelining](<../moe/moe-expert-output-transport-on-copy-engines.md>)
- [Fused MoE combine / finalize (expert sum + norm + residual, last-arriver)](<../moe/fused-moe-combine-finalize.md>)
- [Coarsened symmetric-memory barriers with per-peer staging slots and epoch-numbered flags](<./symmetric-memory-epoch-flag-barriers.md>)
- [Hybrid dense copy-engine and sparse SM posted-store push for sequence-parallel MoE inputs](<./hybrid-dense-ce-sparse-sm-expert-input-push.md>)
- [Megatron-style sequence parallelism (reduce-scatter / all-gather around norms) for prefill, on Hopper with rank-local experts](<./sequence-parallel-layernorm-rs-ag.md>)
- [Grouped NVFP4 W4A16 mixed-input GEMM for prefill MoE](<../moe/grouped-nvfp4-w4a16-prefill-moe-gemm.md>)

<!-- END GENERATED REFERENCES -->
