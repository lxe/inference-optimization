---
id: expert-tp-post-norm-combine-traffic-cliff
name: "Post-expert per-route RMSNorm creates an 8x combine traffic cliff under expert tensor parallelism"
category: moe
secondary_categories:
  - multi-gpu
summary: "In MoE architectures that apply a per-(token, expert) RMSNorm after the down-projection and before the weighted top-k sum, linearity is broken prior to combining routes. Under expert tensor parallelism (Expert-TP), ranks cannot sum partial expert outputs across top-k before normalizing, multiplying combine volume by top-k (8x at top-8: 917 vs 112 MB/rank/layer at 16k prefill; 56 vs 7 KiB/token) and making Expert-TP8 net -3.7% to -8.3% slower on 8x H200."
hardware:
  - "8x H200 SXM (sm_90a) NVLink node"
hardware_features:
  - NVLink all-reduce and reduce-scatter
  - Grouped NVFP4 W4A16 GEMM
models:
  - Muse Spark Open 816B-A42B NVFP4
model_features:
  - 256 experts top-8 MoE
  - Per-(token, expert) post-expert RMSNorm before weighted top-k sum
  - Hidden dimension 4096
bottleneck: memory
related:
  - expert-tensor-parallelism
  - ep-all-to-all-vs-allgather
  - eplb-live-routing-placement-rebalance
  - ep-straggler-wait-disguised-as-nccl-allreduce
  - fused-moe-combine-finalize
projects:
  - project: "other:sudhendra-okc-2026"
    status: rejected
    date: 2026-11-13
    result: "8x H200 measured-floor bound analysis: per-(token, expert) post-norm expands Expert-TP combine from [T, 4096] to [T x 8, 4096] (917 vs 112 MB/rank/layer; 56 vs 7 KiB/token), yielding net -3.7% to -8.3% slowdown for Expert-TP8 and at most +2.4% for hybrid EP4xTP2 before sharding/kernel overhead"
lineage:
  origin: "Original architectural communication-bound analysis of Expert-TP vs EP=8 on Meta Muse Spark Open (8x H200 SXM), evaluating per-route post-expert RMSNorm nonlinearity against measured NVLink and grouped NVFP4 GEMM floors (2026-11-13)."
  credit:
    - "Sudhendra Kambhamettu (@Sudhendra)"
  confidence: high
  source_urls:
    - "https://github.com/Sudhendra/open-kernel-challenge-2026"
---

## What it does

Tensor-sharding routed experts across GPUs (Expert-TP, such as TP=8 or hybrid EP4xTP2) is a standard way to eliminate expert-parallel (EP) load-imbalance straggler waits by construction, since every rank processes the same slice of every active expert. However, in MoE architectures that insert a **per-(token, expert) post-expert RMSNorm *before* the weighted top-k sum** (as in Meta Muse Spark Open), Expert-TP hits a hard communication cliff: the nonlinearity prevents summing a rank's partial outputs across a token's `top_k` routes prior to cross-rank reduction, inflating combine traffic by an exact factor of **`top_k`** (**8x** at top-8) and blocking column-split early combine as well.

## How it works

In a conventional MoE block without a post-expert norm, the layer output for token $t$ is linear in the expert down-projection partials:

```text
y_t = sum_{e in topk(t)} w_{t,e} * sum_{r=0}^{P-1} down_{e,r}(h_{t,e,r})
    = sum_{r=0}^{P-1} ( sum_{e in topk(t)} w_{t,e} * down_{e,r}(h_{t,e,r}) )
```

Because the two sums commute, each rank $r$ can locally weight and sum all `top_k` partial outputs for token $t$ into a single `[1, H]` vector, so cross-rank reduction moves only `[T, H]`.

When the architecture applies RMSNorm per routed `(token, expert)` pair before combining:

```text
y_t = sum_{e in topk(t)} w_{t,e} * RMSNorm( sum_{r=0}^{P-1} down_{e,r}(h_{t,e,r}) )
```

the two sums **no longer commute**:

1. **8x combine volume expansion.** Each `(token, expert)` output vector must be fully summed across all tensor-parallel ranks *before* `RMSNorm` can compute its root-mean-square denominator. The collective therefore operates on `[T x top_k, H]` instead of `[T, H]`. At `top_k = 8`, `H = 4096`, and a 16,384-token prefill chunk on 8 ranks, combine traffic jumps from **`112 MB/rank/layer`** (EP reduce-scatter of token sums) to **`917 MB/rank/layer`** (`8x` worse). Likewise, token-routed all-to-all combine moves **`56 KiB/token`** vs **`7 KiB/token`** for reduce-scatter under EP.
2. **Column-split early combine is also blocked.** Splitting the down-projection along output columns (so each rank computes a slice of the 4096 hidden dimension without K-partial reduction) still cannot apply `RMSNorm` locally because the RMS denominator depends on all 4096 elements of each `(token, expert)` vector.
3. **Narrower per-rank intermediate width degrades grouped GEMM efficiency.** Sharding each expert's intermediate dimension across 8 ranks narrows the per-rank intermediate width to `N = 1024`, hurting grouped NVFP4 W4A16 GEMM tile utilization at the exact same time that communication volume multiplies by 8x.

## Why it fits the hardware and the model

On an 8x H200 SXM NVLink node running Muse Spark Open (816B total / 42B active, 256 experts, top-8, hidden size 4096), EP=8 does suffer substantial straggler wait from routing skew (`64–85 ms/chunk` in optimized prefill, `1.7–2.3 ms/step` in decode). That makes Expert-TP appear tempting at first glance. Pricing the exact architectural boundary before writing kernels prevents weeks of wasted work: at high concurrency and 16k prefill chunks, NVLink bandwidth cannot absorb an 8x combine-byte explosion (`917 MB/rank/layer`), and the balance gain from eliminating EP skew is far smaller than the added wire and GEMM-narrowing penalties.

## Results

Bound analysis anchored to measured 8x H200 SXM NVLink bandwidth and grouped NVFP4 GEMM floors (2026-11-13):

| Sharding / Combine Design | Combine Payload | Modeled Net Impact on 8x H200 | Disposition |
|---|---:|---:|---|
| EP=8 with reduce-scatter (baseline) | 112 MB/rank/layer (7 KiB/token) | Reference | Retained; skew mitigated via online expert placement |
| Token-routed all-to-all (`MoeAlltoAll`) | 56 KiB/token (8x RS) | Strictly worse wire volume | Rejected |
| Expert-TP8 (sharded `N = 1024`, post-norm per route) | 917 MB/rank/layer (8x EP RS) | **-3.7% to -8.3% slower** | Rejected at bound |
| Hybrid EP4xTP2 | 2x EP RS | **+2.4% upper bound** (before loader/kernel sharding loss) | Rejected |

These H200 bounds align with upstream Blackwell measurements for NVFP4 expert-TP (`--ep-size 1`) on Muse Spark (documented in [expert-tensor-parallelism](../multi-gpu/expert-tensor-parallelism.md)), which reported `-12.6%` at 32 concurrent users in exchange for only `+2.8%` at 1 user.

## Tradeoffs and failure modes

- **Check for post-expert nonlinearities before designing an Expert-TP partition.** Any per-route normalization, gating, or activation placed after `down_proj` and before the top-k sum multiplies partial-sum communication by `top_k`. Where no such nonlinearity exists (e.g., standard linear weighted combine after `down_proj`), Expert-TP remains viable because partials commute with the top-k sum.
- **Batch-size asymmetry.** Expert-TP's communication penalty scales linearly with tokens (`T x top_k`), whereas EP routing skew averages down as batch size grows. Even when Expert-TP breaks even or slightly wins at batch 1, it degrades sharply at high-concurrency decode and long-context prefill.
- **Better remedies under post-expert norms.** When post-expert norms lock the engine to EP, attack EP straggler wait without multiplying combine bytes—using online routing-aware expert placement (`+1.9%` official judge score on 8x H200) and faster single-rank grouped MoE kernels that shrink the slowest rank proportionally.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Sudhendra/open-kernel-challenge-2026](<https://github.com/Sudhendra/open-kernel-challenge-2026>)

## Related techniques

- [Expert tensor parallelism instead of expert parallelism](<../multi-gpu/expert-tensor-parallelism.md>)
- [All-to-all dispatch/combine vs all-gather + reduce-scatter for EP](<../multi-gpu/ep-all-to-all-vs-allgather.md>)
- [EPLB expert placement rebalance from live routing](<./eplb-live-routing-placement-rebalance.md>)
- [Decompose EP straggler barrier wait disguised as NCCL all-reduce time](<../methodology/ep-straggler-wait-disguised-as-nccl-allreduce.md>)
- [Fused MoE combine / finalize (expert sum + norm + residual, last-arriver)](<./fused-moe-combine-finalize.md>)

<!-- END GENERATED REFERENCES -->
