---
id: ep-straggler-wait-disguised-as-nccl-allreduce
name: "Decompose EP straggler barrier wait disguised as NCCL all-reduce time"
category: methodology
secondary_categories:
  - multi-gpu
  - moe
summary: "Single-rank GPU profiles misattribute MoE expert-parallel (EP) straggler wait to NCCL communication: on an 8x H200 stock prefill trace, o_proj all-reduce ran at wire speed (1.33 vs 1.30 ms ideal) while MoE combine all-reduce took 3.97 vs 0.65 ms ideal (261 vs ~42 ms/chunk)—with 202-218 ms of excess matching 203 ms of cross-rank (max - mean) expert compute skew (185 ms layer-rotating, 17 ms whole-chunk). Decomposing all 8 ranks avoids wasted NCCL tuning and targets the real skew."
hardware:
  - "8x H200 SXM (sm_90a) NVLink node"
hardware_features:
  - NVLink
  - NCCL all-reduce
  - 8-rank synchronized GPU traces
models:
  - Muse Spark Open 816B-A42B NVFP4
model_features:
  - 256 experts top-8 MoE
  - "TP=8 / EP=8 (32 whole experts per GPU)"
bottleneck: other
related:
  - profile-on-real-hardware-first
  - step-decomposition-vs-floors
  - eplb-live-routing-placement-rebalance
  - offline-expert-placement-estimate-test
  - expert-tp-post-norm-combine-traffic-cliff
  - stock-serving-bottleneck-profile
projects:
  - project: "other:sudhendra-okc-2026"
    status: adopted
    date: 2026-11-07
    result: "8-rank trace audit proved ~2/3 of stock prefill MoE AR time (202-218 of 261 ms/chunk; 3.97 vs 0.65 ms/layer ideal) was EP straggler wait matching 203 ms/chunk of (max-mean) Marlin skew while o_proj AR ran at wire speed (1.33 vs 1.30 ms); guided grouped MoE and online expert placement (+1.9% official score) instead of dead-end NCCL tuning"
lineage:
  origin: "Original 8-rank synchronized GPU trace decomposition and profiler-artifact diagnosis on SGLang v0.5.23 serving Meta Muse Spark Open on 8x H200 SXM (Nov 7-15, 2026)."
  credit:
    - "Sudhendra Kambhamettu (@Sudhendra)"
  confidence: high
  source_urls:
    - "https://github.com/Sudhendra/open-kernel-challenge-2026"
---

## What it does

On a single-rank GPU trace (such as rank 0 in `nsys` or PyTorch Profiler), an MoE combine `all_reduce` after an expert-parallel (EP) MoE layer routinely dominates the profile—appearing as a massive "NCCL communication bottleneck" (`26%` of stock 16k prefill chunk time, or `1.94–2.56 ms/step` in decode). In reality, most of that collective duration is **barrier wait** spent idling inside NCCL until the slowest EP rank finishes its skewed expert workload.

Collecting and aligning traces across **all 8 ranks** separates true wire transfer from EP straggler wait, further splits straggler wait into persistent per-layer routing skew vs. whole-rank slowness, and exposes two common multi-rank trace-parser artifacts that otherwise distort bottleneck attribution.

## How it works

1. **Contrast the two collectives inside the same layer.**
   Compare an attention `o_proj` all-reduce (preceded by balanced head-parallel attention) against the MoE combine all-reduce (preceded by routed expert-parallel MoE) using each collective's NVLink wire-time floor. When `o_proj` all-reduce runs right at its wire ideal (`1.33 ms` measured vs `1.30 ms` ideal) while the MoE combine all-reduce runs `6x` above its wire ideal (`3.97 ms` vs `0.65 ms` ideal), the fabric and NCCL transport are already near speed of light; the excess (`202–218 ms/chunk` out of `261 ms/chunk`) is barrier wait.

2. **Reconcile collective excess against cross-rank `(max - mean)` expert compute.**
   For every layer $l$ and chunk, compute `max_r(t_expert[l, r]) - mean_r(t_expert[l, r])` across all 8 ranks and sum over layers. In the stock Marlin prefill trace, summed `(max - mean)` expert skew equaled **`203 ms/chunk`**, accounting for virtually 100% of the `202–218 ms/chunk` excess in the MoE all-reduce.

3. **Separate whole-chunk rank slowness from per-layer routing skew.**
   Compare a single rank's total expert time across a chunk against layer-by-layer maxima. Only **`17 ms/chunk`** came from one rank being globally slower across the chunk; **`185 ms/chunk`** was layer-rotating skew. The slowest rank changed almost every layer (mean run length **1.2 layers**), yet for any fixed layer it stayed locked to the **same rank 82% of the time** across chunks—driven by routed `(token, expert)` pairs per rank per layer spanning **`4.7k–39k`** (mean `16,384`, p90 `23.5k`). That signature immediately proves that per-layer expert placement rebalancing is viable, whereas tuning NCCL environment variables (`NCCL_ALGO`, `NVLS`, channel counts) cannot recover the wait (NCCL already delivered `316–330 GB/s`, 70–73% of NVLink).

4. **Guard against two multi-rank trace-parser pitfalls.**
   - **Profiler start-skew illusion:** When each rank enables profiling independently at its own `run_batch`, rank 0 entered its first all-reduce `134 ms` ahead of rank 5 (which waited `0.1 ms`), stalling rank 0's host launch `92 ms` behind that barrier and fabricating a false "host-bound" reading (`158 ms` host > `120 ms` GPU on rank 0) for a warm extend that was genuinely GPU-bound on unskewed rank 5 (`136 ms` GPU vs `58–75 ms` host). Always inspect the last-arriving / unskewed rank when attributing host vs. GPU time.
   - **Pre-completion collective launch double-counting:** When a custom MoE all-reduce launches `~15 us` before the preceding kernel finishes on every rank, naive single-rank floor subtraction inflated the apparent AR floor to `18 us` and double-counted **`0.7–0.9 ms/step`** at decode. Measure transport floors directly via isolated collective benchmarks (`2.8–3.0 us/call` at C1, `5.2–7.5 us/call` at C4) rather than inferring them from overlapped trace spans.

## Why it fits the hardware and the model

On an 8x H200 SXM NVLink node running Muse Spark Open (816B-A42B, 256 experts, top-8, EP=8 → 32 whole experts/GPU), NVLink provides high collective throughput while natural coding-corpus routing skew creates 8x load spreads across ranks within a single layer. Because NCCL's `all_reduce` kernel absorbs waiting time inside its GPU span, any single-rank profiler systematically blames the network for expert compute imbalance. Even after replacing Marlin with a ~3x faster grouped NVFP4 MoE kernel (shrinking the 16k chunk to `620 ms`), EP straggler wait remained **`64–85 ms/chunk`** alongside `137 ms` of true collective transfer and `124 ms` of grouped MoE compute.

## Results

Measured on 8x H200 SXM running SGLang v0.5.23 on Meta Muse Spark Open (Nov 7–16, 2026):

| Workload / Phase | Observed MoE AR | Wire / Transport Floor | Excess (EP Straggler Wait) | Cross-Rank Verification |
|---|---:|---:|---:|---|
| Stock prefill (Marlin, 7 chunks, C4) | 3.97 ms/layer (261 ms/chunk) | 0.65 ms/layer (~42 ms/chunk) | **202–218 ms/chunk** (~2/3 of AR) | Summed `(max - mean)` Marlin skew = **203 ms/chunk** (185 ms layer-rotating + 17 ms whole-chunk); `o_proj` AR = 1.33 vs 1.30 ms ideal |
| Mid-track optimized prefill (grouped NVFP4, 16k chunk = 620 ms) | — | 137 ms transfer (all collectives) | **64–85 ms/chunk** | Grouped MoE compute = 124 ms; straggler shrank proportionally with expert speed |
| Decode (patched stack, C1 / C4) | — | 2.8–3.0 us/call (C1) / 5.2–7.5 us/call (C4) | **1.94 ms/step (C1) / 2.56 ms/step (C4)** | 100% EP load imbalance rather than transport latency |

Acting on this decomposition avoided wasted NCCL transport tuning and prioritized (1) faster grouped NVFP4 MoE kernels (shrinking slowest-rank duration and straggler wait proportionally) and (2) online routing-aware expert placement fitted on live traffic, which delivered **`+1.9%`** official end-to-end score (`2.3705x -> 2.416x`, `+3.5–4.2%` on proxy).

## Tradeoffs and failure modes

- **All-8-rank trace export can OOM host RAM.** Exporting full PyTorch profiler JSON traces concurrently from all 8 ranks on a container host can exhaust host memory; stagger exports, limit traced iterations to a few chunks/steps, or emit lightweight per-layer CUDA event timestamps per rank instead.
- **High layer-rank persistence does not guarantee cross-corpus transfer.** Observing that the same rank is slowest on a given layer 82% of the time *within one corpus* proved only that online rebalancing works—not that an offline static table will generalize. A static placement table fitted on one coding corpus removed 84% of local straggler wait (`+8% to +14%` on proxy) yet delivered **`-0.3%` (zero)** on the hidden evaluation corpus; rebalancing must be fitted online from live traffic.
- **Mixed batch sizes fool heuristic graph classifiers.** In decode traces mixing `bs=3` and `bs=4`, classifying "second-largest CUDA graph = draft" mislabeled `bs=3` verify graphs as draft graphs. Tag graph launches explicitly rather than inferring roles from node count.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Sudhendra/open-kernel-challenge-2026](<https://github.com/Sudhendra/open-kernel-challenge-2026>)

## Related techniques

- [Profile on the real box first: nsys for where, ncu for why, SASS for what](<./profile-on-real-hardware-first.md>)
- [Whole-step critical-path decomposition against per-op floors](<./step-decomposition-vs-floors.md>)
- [EPLB expert placement rebalance from live routing](<../moe/eplb-live-routing-placement-rebalance.md>)
- [Offline expert placement estimate test from real routing ranks](<./offline-expert-placement-estimate-test.md>)
- [Post-expert per-route RMSNorm creates an 8x combine traffic cliff under expert tensor parallelism](<../moe/expert-tp-post-norm-combine-traffic-cliff.md>)
- [Code-traced and measured profile of stock SGLang serving to seed patch trials](<./stock-serving-bottleneck-profile.md>)

<!-- END GENERATED REFERENCES -->
