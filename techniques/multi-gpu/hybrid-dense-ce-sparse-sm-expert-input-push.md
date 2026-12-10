---
id: hybrid-dense-ce-sparse-sm-expert-input-push
name: "Hybrid dense copy-engine and sparse SM posted-store push for sequence-parallel MoE inputs"
category: multi-gpu
secondary_categories:
  - moe
  - prefill-batching
summary: "In TP8/EP8 sequence-parallel prefill, each token routes to ~5.3 of 8 ranks (per-peer
  hit rate ~0.662), leaving ~34% of dense pre-expert all-gather bytes unused; yet copy-engine DMA
  cannot skip rows dynamically inside a CUDA graph, while waiting for routing before sending all rows
  loses overlap. Splitting each rank's rows into two blocks—pushing block 1 dense via copy engine
  during block-2 projection and routing, then pushing only routed block-2 rows via posted SM stores
  into peers' dense symmetric slots—cut per-layer transport from 0.561 to 0.425 ms in 8-rank
  emulation and delivered +1.6% at 16/32 users (-6.1 ms/cold chunk) on 8x H200."
hardware:
  - "8x H200 SXM (sm_90a) NVLink node"
  - "4x H200 SXM (sm_90a) NVLink node"
hardware_features:
  - "NVLink / NVSwitch"
  - "copy engines (cudaMemcpyAsync, 0 SMs)"
  - "peer-mapped symmetric memory"
  - "posted SM global stores (st.global)"
  - "CUDA graphs"
models:
  - "Muse Spark Open 816B-A42B NVFP4 + Muse-Spark-Open-DFlash2 drafter"
model_features:
  - "EP8 MoE (256 experts, top-8 routing, 32 experts per rank)"
  - "sequence-parallel prefill (16,384 tokens, 2,048 rows per rank)"
  - "pre-expert projection width 4096"
bottleneck: other
related:
  - copy-engine-allgather-overlapped-with-shard-gemm
  - early-allgather-on-comm-stream
  - ep-all-to-all-vs-allgather
  - sequence-parallel-layernorm-rs-ag
  - symmetric-memory-epoch-flag-barriers
  - device-initiated-expert-pair-push-combine
  - moe-expert-output-transport-on-copy-engines
projects:
  - project: other:sudhendra-okc-2026
    status: adopted
    date: 2026-11-18
    result: "4x H200 8-rank-volume emulation (0.662 per-peer hit rate): hybrid 0.425 ms/layer vs
      0.561 ms dense CE (-0.136 ms/layer = -8.15 ms/chunk uniform, -8.05 ms/chunk skewed), beating
      all-sparse SM (0.500 ms) and all-dense SM (0.625 ms); 8x H200 paired A/B: +1.6% at 16 and 32
      users (-1.0% / -0.3% at 1 / 4 users), +1.02% judge-walk composite, cold 16k chunk 437.4 ->
      431.3 ms (-6.1 ms/chunk), bit-exact"
lineage:
  origin: "Original hybrid copy-engine plus sparse posted-SM-store transport design for
    sequence-parallel prefill MoE input exchange in SGLang during the Open Kernel Challenge 2026
    serving track."
  credit:
    - "Sudhendra Kambhamettu (@Sudhendra)"
  confidence: high
  source_urls:
    - https://github.com/Sudhendra/open-kernel-challenge-2026
---

## What it does

In sequence-parallel (SP) prefill with EP=8, each rank computes `pre_expert_proj` on its local `T/8` token shard (`[2048, 4096]` BF16 = 16.8 MB per rank for a 16,384-token chunk) and must deliver those activations to every peer rank whose local experts process them. Under top-8 routing across 256 experts on 8 ranks, each token visits only **~5.3 of 8 ranks** (per-peer hit rate **~0.662**), so roughly **34%** of a dense all-gather moves bytes that the receiving rank never reads.

Neither a pure copy-engine all-gather nor a pure SM-driven sparse dispatch is optimal on its own:

- **Pure dense copy-engine (`cudaMemcpyAsync`)** starts early with zero SM overhead, but cannot skip unrouted rows dynamically inside a captured CUDA graph.
- **Pure sparse SM push** must wait until the router finishes before sending anything, forfeiting overlap during the projection and routing compute.
- **Pure receiver-side SM pull** issues remote loads that pay round-trip NVLink latency rather than posted stores (measuring **-1.2% slower** at 32 users on 8x H200).

The hybrid design splits each rank's local rows into **two blocks**: block 1 is pushed densely by the copy engine while block 2's projection and the router execute; once routing finishes, a single fixed-grid Triton kernel pushes only the routed rows of block 2 using posted SM global stores (`st.global`) directly into each peer's dense symmetric-memory slot while the copy engine finishes draining block 1.

## How it works

Within each SP prefill MoE layer (`gather_blocks = 2`):

1. **Block 1 compute + dense CE push.** Run `pre_expert_proj` on the first half of the rank's owned rows (`1,024` rows) and immediately enqueue dense `cudaMemcpyAsync` pushes to peers' symmetric-memory slots on a dedicated copy stream. This requires zero SMs and starts NVLink transfer before routing is available.
2. **Overlapped block 2 compute + side-stream router.** While the copy engine transfers block 1, run `pre_expert_proj` on the second half (`1,024` rows) and run the router on a side stream to produce top-8 expert assignments for all local rows.
3. **Sparse posted SM push for block 2.** Once block 2's projection and routing finish—at a point where the copy engine is still busy with block 1 and the SMs would otherwise sit idle waiting at the pre-MoE barrier—launch one fixed-grid CUDA-graph-capturable Triton kernel (`_push_routed_rows_kernel`, 1 program per row). For each row in block 2, the program inspects the row's top-8 expert IDs, computes the peer-rank hit mask, and issues posted `st.global` writes directly into the peer's exact dense row slot *only* for peers owning at least one routed expert for that row.
4. **Barrier and unchanged downstream MoE.** Because every written row lands at its exact dense address in each peer's symmetric buffer, there is **no compaction, no index remapping, and zero precision change**: the grouped NVFP4 MoE kernel reads the exact same bit-identical rows as a dense all-gather, ignoring unrouted slots it never indexes.

```text
Main SMs:    [pre_expert_proj blk1] [pre_expert_proj blk2] [sparse SM st.global blk2] [barrier] [MoE]
Side stream: [router top-8 ------------------------------]
Copy engine:                        [dense cudaMemcpyAsync blk1 --------------------]
```

## Why it fits the hardware and the model

Hopper's copy engines and SMs can drive NVLink concurrently when work is partitioned across disjoint byte ranges. At TP=8 (7 peers per rank), the dense pre-expert all-gather is copy-bound, leaving an exposed communication tail after `pre_expert_proj` finishes where SMs are idle. Giving block 1 to the copy engine hides transfer behind compute, while giving block 2's sparse subset to otherwise-idle SMs cuts transferred bytes by ~34% on block 2 and runs concurrently with the tail of block 1's DMA. Using posted stores (`st.global`) avoids the round-trip latency stall of remote loads, and writing into fixed dense slot addresses keeps the entire exchange CUDA-graph-capturable with a fixed grid.

## Results

| Variant / Measurement | Hardware & Conditions | Measured Time / Throughput |
|---|---|---|
| Dense copy-engine (`D`) | 4x H200 (8-rank-volume emulation, 200 graph replays, 0.662 peer hit rate) | **0.561 ms/layer** |
| All-sparse SM push (`S`) | Same | **0.500 ms/layer** (only ~3.7 ms/chunk saved; loses overlap) |
| All-dense SM push (`A`) | Same | **0.625 ms/layer** (~343 GB/s) |
| **Hybrid dense CE + sparse SM (`H`)** | Same (uniform / skewed routing) | **0.425 ms/layer** (**-0.136 ms/layer** = **-8.15 ms/chunk** uniform, **-8.05 ms/chunk** skewed) |
| `gather_blocks = 2` vs `4` | Same (dense / sparse) | **0.312 vs 0.342 ms/layer** (dense); **0.347 vs 0.369 ms/layer** (sparse) — 2 blocks won both |
| End-to-end paired A/B | 8x H200 SXM, SGLang v0.5.23, token-ID client (2 runs at c16/c32) | **-1.0% / -0.3% / +1.6% / +1.6%** at 1 / 4 / 16 / 32 users; **+1.02%** judge-walk composite; cold 16k chunk **437.4 -> 431.3 ms (-6.1 ms/chunk)**; bit-exact |

Shipped on 8x H200 through the final verified serving stack (**3.073x** geometric-mean frontier speedup over stock SGLang).

## Tradeoffs and failure modes

- **Only pays when communication is copy-bound (high TP/EP degree).** At TP=8 (7 peers), dense CE leaves an exposed tail that sparse SM push shrinks; at **TP=4 (3 peers)**, dense CE is already hidden behind compute and the sparse SM path *lost* **0.03 ms/layer**.
- **Finer block splits hurt.** Increasing `gather_blocks` from 2 to 4 regressed both dense (`0.312 -> 0.342 ms/layer`) and sparse (`0.347 -> 0.369 ms/layer`) transport due to smaller transfers and extra launch/sync overhead.
- **Avoid receiver-side remote loads.** Pulling only routed rows from peers via SM loads measured **-1.2% slower** at 32 users on 8x H200 because remote NVLink loads are round-trips whereas remote stores are posted.
- **Routing-density sensitivity.** The sparse savings scale with `1 - per_peer_hit_rate`. Here top-8 over 256 experts on 8 ranks yielded `0.662` hit rate (~34% skipped). If `top_k >> ep_size` so nearly every token hits every rank, sparse SM push approaches the slower all-dense SM rate (`0.625 ms/layer`).
- **Do not try to fill the exposed pre-expert window with a separate local-first MoE pass.** Running a separate grouped NVFP4 pass on own-rank rows (~2,035 local routes) during the pre-expert gather window was tested on 4x H200 8-rank emulation and ran **+0.127 ms/layer slower** (3.564 vs 3.437 ms/layer uniform; 3.564 vs 3.446 ms/layer skewed): ~2,035 routes spread across 32 local experts (~64 rows/expert) forced re-streaming nearly all **906 MB** of expert weights for tiny tiles (0.590 ms local pass removing only 0.190 ms from the main pass, plus -5.7% copy-engine contention).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Sudhendra/open-kernel-challenge-2026](<https://github.com/Sudhendra/open-kernel-challenge-2026>)

## Related techniques

- [Copy-engine all-gather overlapped with per-shard GEMMs](<./copy-engine-allgather-overlapped-with-shard-gemm.md>)
- [Early expert-input all-gather on a side communication stream](<./early-allgather-on-comm-stream.md>)
- [All-to-all dispatch/combine vs all-gather + reduce-scatter for EP](<./ep-all-to-all-vs-allgather.md>)
- [Megatron-style sequence parallelism (reduce-scatter / all-gather around norms) for prefill, on Hopper with rank-local experts](<./sequence-parallel-layernorm-rs-ag.md>)
- [Coarsened symmetric-memory barriers with per-peer staging slots and epoch-numbered flags](<./symmetric-memory-epoch-flag-barriers.md>)
- [Device-initiated MoE epilogue pair-push directly into owning ranks' symmetric combine slots](<./device-initiated-expert-pair-push-combine.md>)
- [MoE expert-output reduce-scatter on copy engines and split-half MoE pipelining](<../moe/moe-expert-output-transport-on-copy-engines.md>)

<!-- END GENERATED REFERENCES -->
