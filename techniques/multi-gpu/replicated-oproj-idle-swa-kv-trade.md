---
id: replicated-oproj-idle-swa-kv-trade
name: "Replicated attention output projection trading idle SWA KV memory for an 8x NVLink wire-traffic cut"
category: multi-gpu
secondary_categories:
  - kv-cache
  - prefill-batching
  - numerics
summary: "In TP8 sequence-parallel prefill on hybrid sliding-window/full-attention models,
  replicating the full [8192, 8192] attention output projection (o_proj) across all ranks (7.75
  GiB/rank) using ~11 GB/GPU of idle sliding-window KV memory reclaimed by --swa-full-tokens-ratio
  0.13 lets each rank exchange pre-o_proj head outputs instead of post-o_proj partials. Wire traffic
  drops 8x (235 -> 29.4 MB/rank/layer), saving 15.5-24 ms per 16k chunk vs copy-engine
  reduce-scatter (32-38 ms/chunk vs NCCL), eliminating the fold kernel, and improving numerical
  precision to <= 0.5 ulp vs FP64."
hardware:
  - "8x H200 SXM (sm_90a) NVLink node"
hardware_features:
  - "NVLink / NVSwitch"
  - "copy engines (cudaMemcpyAsync on symmetric memory)"
  - "static hybrid KV pools"
models:
  - "Muse Spark Open 816B-A42B NVFP4 + Muse-Spark-Open-DFlash2 drafter"
model_features:
  - "TP8 head-parallel attention with sequence-parallel prefill"
  - "hybrid 16 full-attention + 46 SWA (window 2048) layers"
  - "hidden size 8192, head dim 64, 16 Q heads per rank (width 1024 per rank)"
bottleneck: other
related:
  - allgather-weight-shards-instead-of-reduce-scatter
  - swa-kv-pool-ratio-sizing
  - free-out-of-window-swa-slots
  - sequence-parallel-layernorm-rs-ag
  - copy-engine-allgather-overlapped-with-shard-gemm
  - fused-matmul-reduce-scatter
  - weight-repack-allocator-fragmentation-fix
projects:
  - project: other:sudhendra-okc-2026
    status: adopted
    date: 2026-11-17
    result: "Cut attention-output NVLink wire traffic 8x (235 -> 29.4 MB/rank/layer), reducing
      per-layer o_proj + collective time to 0.49-0.59 ms vs 0.84-0.88 ms copy-engine RS (-15.5 to
      -24 ms/16k chunk) and 1.10 ms NCCL RS (-32 to -38 ms/chunk); shrank transient buffers 268 ->
      67 MB; improved accuracy to <= 0.5 ulp vs FP64 (vs up to 372 ulp for NCCL ring); total GPU
      memory remained 3.4-4.5 GB under stock with full KV capacity at 3.22M-3.33M tokens"
lineage:
  origin: "Original system-level memory-for-bandwidth trade combining hybrid SWA KV pool shrinking
    with post-load o_proj weight replication for sequence-parallel prefill in SGLang during the
    Open Kernel Challenge 2026 serving track."
  credit:
    - "Sudhendra Kambhamettu (@Sudhendra)"
  confidence: high
  source_urls:
    - https://github.com/Sudhendra/open-kernel-challenge-2026
---

## What it does

In TP8 head-parallel attention with sequence-parallel (SP) prefill, each rank computes 1/8 of the attention heads for all `T` chunk tokens (`[16384, 1024]`) and then applies a `RowParallelLinear` output projection (`[1024, 8192]`) to produce full-width `[16384, 8192]` partials that must be reduce-scattered across 8 ranks—moving **235 MB/rank/layer** over NVLink.

If the full `[8192, 8192]` `o_proj` weight is replicated on every rank during load, each rank can exchange its narrow *pre-`o_proj`* head outputs (`[2048, 1024]` per owning rank = **29.4 MB/rank/layer**, an **8x** reduction in NVLink volume), assemble the full `[2048, 8192]` attention output for its owned token shard locally, and run one full-`K` FP32-accumulated GEMM with zero reduction fold kernel. On hybrid sliding-window/full-attention models where the default SWA KV pool ratio overprovisions sliding-window memory, the **7.75 GiB/rank** needed to replicate `o_proj` is funded entirely from reclaimed idle SWA KV HBM without reducing full-KV capacity or increasing total GPU memory.

## How it works

The optimization pairs a KV-pool sizing change with an all-to-all head exchange ahead of a local full-`K` output projection:

1. **Reclaim idle SWA KV memory.** On Muse Spark Open (16 full layers at 4,096 B/token, 46 SWA window-2048 layers at 11,776 B/token, and 5 DFlash draft layers at 2,560 B/token), SGLang's default `--swa-full-tokens-ratio 0.8` allocates ~70% of KV bytes to SWA slots, leaving ~90% (~11 GB/GPU) idle even at 32 concurrent users (peak SWA demand is ~105k–130k tokens). Lowering `--swa-full-tokens-ratio` to **0.13** (with out-of-window SWA slot freeing enabled) frees ~11 GB/GPU of idle SWA HBM while retaining **~405k–433k** SWA tokens (~3.9x peak SWA demand) and **3.22M–3.33M** full-KV tokens (above the 2.58M–2.78M peak demand for 32 conversations).
2. **Replicate `o_proj` once at load.** In `post_load_weights`, all-gather the sharded `[1024, 8192]` `o_proj` slices across the 8 TP ranks into a persistent full `[8192, 8192]` BF16 matrix per layer (**7.75 GiB/rank** = 8.32 GB across 62 layers). Because the weights sit inside the memory freed from the SWA pool, peak GPU memory stays **3.4–4.5 GB below stock**.
3. **Exchange narrow pre-`o_proj` head slices in SP prefill.** After attention produces `[T, 1024]` on each rank (`T = 16,384`, `2,048` rows per owner), push each owner's `[2048, 1024]` slice (**4.19 MB/peer**, **29.4 MB/rank/layer**) via copy-engine peer copies into the existing symmetric-memory slots already allocated for overlapped collectives (**0 extra symmetric memory**).
4. **Local permute + single full-`K` GEMM.** After a symmetric barrier, each rank permutes its received `[8, 2048, 1024]` head slices into contiguous `[2048, 8192]` rows and executes one cuBLAS GEMM `[2048, 8192] x [8192, 8192]^T` with FP32 accumulation. No reduce-scatter fold kernel is needed, and per-forward transient buffers shrink from **268 MB** to **67 MB**.
5. **Keep decode sharded.** Decode and verify batches do not use the replicated weight for GEMM (which would stream 8x more weight bytes per rank at small `M`); they continue using the sharded `RowParallelLinear` slice.

## Why it fits the hardware and the model

Two properties make this trade favorable on 8x H200 serving Muse Spark Open:

- **High TP expansion ratio across `o_proj`.** Each rank holds `1024` head channels (16 heads x `head_dim` 64) feeding an `8192`-wide hidden state. Communicating *before* `o_proj` rather than *after* cuts communication volume by the full TP degree (**8x**: `235 MB -> 29.4 MB/rank/layer`). Unlike weight all-gathering ([allgather-weight-shards-instead-of-reduce-scatter](<./allgather-weight-shards-instead-of-reduce-scatter.md>)), keeping the weight resident avoids re-shipping weights on every chunk.
- **Structural SWA memory surplus.** With 46 sliding-window layers of window 2048 and 16 full layers serving 64k–74k prompts, the stock SWA pool holds ~11 GB/GPU that cannot be used by 32 concurrent conversations. Spending 7.75 GiB of that surplus to remove 205.6 MB/rank/layer of NVLink traffic converts unusable capacity directly into prefill speed.
- **Strictly higher numerical accuracy.** Stock NCCL ring reduce-scatter sums 8 BF16 partials across 7 ring hops with a BF16 rounding after every hop (measuring up to **372 ulp** vs FP64 on near-cancelling sums). A single full-`K` GEMM accumulates the entire `K = 8192` dot product in FP32 with a single final BF16 rounding (**<= 0.5 ulp** vs FP64).

## Results

| Metric | Stock / Prior Path | Replicated `o_proj` (SP prefill) | Delta / Notes |
|---|---|---|---|
| NVLink wire volume per layer | 235 MB/rank (7 x 33.5 MB) | **29.4 MB/rank** (7 x 4.19 MB) | **8.0x reduction** |
| Per-layer `o_proj` + comm time | 1.10 ms (NCCL RS) / 0.84–0.88 ms (CE RS) | **0.49–0.59 ms** | **-15.5 to -24 ms/16k chunk** vs CE RS; **-32 to -38 ms/chunk** vs NCCL |
| Per-forward transient buffers | 268 MB | **67 MB** | **4x smaller**; 0 extra symmetric memory |
| Numerical error vs FP64 | Up to **372 ulp** (NCCL ring, near-cancelling) | **<= 0.5 ulp** (single full-`K` FP32 GEMM) | Strictly higher precision; zero fold kernel |
| Memory footprint (with ratio 0.13) | Stock baseline (ratio 0.8) | **-3.4 to -4.5 GB vs stock** | Persistent replica = **7.75 GiB/rank**; full KV **3.22M–3.33M** tokens |

Shipped on 8x H200 SXM in the Nov 17 scored stack (**2.8593x** official judge frontier speedup, up from 2.6814x together with custom FP8 prefill attention, small-`M` PDL GEMM, local router, and SiLU precision fix) through the final verified stack (**3.073x** geometric-mean frontier speedup over stock SGLang, memory **3.4 GB under stock/GPU**, decode KL **0.011**, prefill KL **0.054**).

## Tradeoffs and failure modes

- **Requires spare HBM without starving full KV.** The **7.75 GiB/rank** replica is only a net win when it can be funded from genuinely idle memory (such as an overprovisioned SWA pool). On pure full-attention models or memory-starved deployments, sacrificing 7.75 GiB of full KV capacity could trigger evictions or queue stalls that outweigh the 15–38 ms/chunk prefill win.
- **Must pair low `--swa-full-tokens-ratio` with out-of-window SWA slot freeing.** Dropping the SWA ratio to 0.13 while leaving out-of-window SWA slots pinned causes the shrunken SWA pool to fill up and collapse prefix cache hits; out-of-window SWA slot freeing must remain enabled.
- **Only pays when `o_proj` expands per-rank width (`TP > 1`).** The wire-volume cut equals `hidden_size / per_rank_attn_dim` (here `8192 / 1024 = 8x`). If `per_rank_attn_dim >= hidden_size` (e.g., GQA with oversized `num_q_heads * head_dim` at low TP), exchanging pre-`o_proj` activations moves as much or more data than post-`o_proj` partials.
- **Do not use the replicated weight for decode.** Running full `[8192, 8192]` `o_proj` in decode would multiply decode weight-read traffic by `TP` per rank; keep decode on the sharded row-parallel slice (or sharded view).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Sudhendra/open-kernel-challenge-2026](<https://github.com/Sudhendra/open-kernel-challenge-2026>)

## Related techniques

- [All-gather the projection weight shards instead of reduce-scattering activations in long prefill](<./allgather-weight-shards-instead-of-reduce-scatter.md>)
- [Shrink the sliding-window KV pool ratio in hybrid SWA/full-attention models](<../kv-cache/swa-kv-pool-ratio-sizing.md>)
- [Free out-of-window sliding-window KV slots so cached prefixes keep matching](<../kv-cache/free-out-of-window-swa-slots.md>)
- [Megatron-style sequence parallelism (reduce-scatter / all-gather around norms) for prefill, on Hopper with rank-local experts](<./sequence-parallel-layernorm-rs-ag.md>)
- [Copy-engine all-gather overlapped with per-shard GEMMs](<./copy-engine-allgather-overlapped-with-shard-gemm.md>)
- [Fused matmul + reduce-scatter for the output projection (torch symm_mem)](<./fused-matmul-reduce-scatter.md>)
- [Weight-repack allocation ordering to prevent CUDA caching-allocator fragmentation](<../kv-cache/weight-repack-allocator-fragmentation-fix.md>)

<!-- END GENERATED REFERENCES -->
