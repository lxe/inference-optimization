---
id: speculative-riders-cold-chunk-lru-eviction-trap
name: "Speculative verify riders in mixed cold prefill chunks cause an LRU prefix-eviction cascade"
category: speculative
secondary_categories:
  - prefill-batching
  - kv-cache
summary: "Letting decoding requests verify full 8-token DFlash blocks inside mixed prefill chunks looked positive at 4 users (+1.6%) but regressed -1.95% overall (-4.5% at 32 users, +9.8 s wall time): turn-0 requests finished decoding mid-storm and unlocked their radix-cache nodes while turn 1 queued behind FCFS cold prompts, evicting 6 unlocked 74k-token prefixes (452k re-prefilled tokens, +11.9 s) alongside +17-30 ms/chunk cold-chunk overhead; even gating riders to unchunked warm prefills lost -0.30%."
hardware:
  - "8x H200 SXM (sm_90a) NVLink node"
hardware_features:
  - NVLink
  - Breakable prefill CUDA graphs
models:
  - Muse Spark Open 816B-A42B NVFP4
  - Muse-Spark-Open-DFlash2
model_features:
  - DFlash2 block-8 speculative drafting (1 anchor + 7 drafts)
  - 16 full-attention + 46 SWA (window 2048) hybrid attention
  - Multi-turn 64k-74k coding conversations
bottleneck: other
related:
  - mixed-verify-prefill-step
  - dflash-block-diffusion-drafter
  - swa-kv-pool-ratio-sizing
  - prefill-consumed-rows-only-output
  - protected-lru-prefix-cache-segment
  - prefill-delayer-coalesce-later-turns
projects:
  - project: "other:sudhendra-okc-2026"
    status: rejected
    date: 2026-11-18
    result: "8x H200 paired A/B: ungated 8-token DFlash riders in mixed chunks regressed -1.95% overall (-0.2/+1.6/-1.1/-4.5% at c1/c4/c16/c32; c32 wall 209.0 -> 218.8 s, +11.9 s from 6 evicted 74k prefixes / 452k tokens across 28 extra cold chunks); gating riders to unchunked warm prefills still lost -0.30% (+0.4/-0.1/-1.0/-0.1%)"
lineage:
  origin: "Original implementation, paired 8x H200 A/B evaluation, and forensic wall-time decomposition on SGLang v0.5.23 serving Meta Muse Spark Open with DFlash2 speculative decoding (Nov 13-18, 2026)."
  credit:
    - "Sudhendra Kambhamettu (@Sudhendra)"
  confidence: high
  source_urls:
    - "https://github.com/Sudhendra/open-kernel-challenge-2026"
---

## What it does

Under mixed chunked prefill (`--enable-mixed-chunk`) with block speculative decoding (DFlash2, block size 8 = 1 anchor + 7 draft tokens), running decode requests that ride along inside a prefill chunk normally drop down to a plain 1-token forward, forfeiting speculative acceptance during prefill. Extending mixed-chunk execution so decoding "riders" verify their full 8-token speculative block alongside the prefill chunk looks attractive on paper—and even shows a modest gain at low concurrency (`+1.6%` at 4 users)—yet fails end-to-end across multi-turn workloads (`-1.95%` overall, `-4.5%` at 32 users). Even after gating speculative riders out of cold/chunked forwards so they run only during unchunked warm prefills, the optimization still measured `-0.30%` and was rejected.

## How it works

Forensic wall-time decomposition of paired 8x H200 runs uncovered three compounding systems-level failure modes that outweigh the saved decode steps:

1. **LRU prefix-eviction cascade (`+11.9 s` at 32 users).**
   In a multi-turn workload opening with a storm of 32 concurrent ~64k–74k cold turn-0 prompts, advancing turn-0 decoding rapidly inside mixed cold chunks caused early turn-0 requests to *finish decoding mid-storm* (at `31–40 s` instead of finishing together after the cold storm at `64 s`). Finishing a request releases the lock on its radix-cache prefix tree nodes, returning them to the LRU eviction pool. Its turn-1 follow-up then arrived while cold turn-0 prompts were still draining under FCFS scheduling, sitting queued for `33–37 s`. During that wait, ongoing cold-storm KV allocations—especially under a tight ~415k-token SWA KV pool (`--swa-full-tokens-ratio 0.13`)—evicted **6 unlocked 74k-token prefixes**, forcing **452k tokens (28 extra cold prefill chunks)** to be prefilled from scratch.

2. **Cold-chunk execution overhead (`+17 to +30 ms/chunk`).**
   Allowing speculative riders to ride middle cold chunks broke the unread-last-layer skip (which otherwise skips layer 61's attention output, `o_proj`, and BF16 MoE entirely on pure-extend middle chunks). Carrying 8-token verify riders on those chunks forced a draft forward, an eager read-rows tail on layer 61, a DFlash state rebuild, and `8n` displaced prefill rows—costing more per chunk than the speculative tokens earned, yielding net per-chunk losses at both 4 users (`+7.5 ms`) and 16 users (`+21.1 ms`).

3. **Batch-shrinking conversion loss (`eta = 0.48` at 16 users).**
   Extra accepted tokens produced inside mixed chunks did not eliminate full decode steps one-for-one. At 16 concurrent users, advancing riders faster caused some requests to finish earlier and shrank subsequent steady-state decode batch sizes (`13.5 -> 12.9`), converting only `48%` of extra tokens into eliminated decode steps.

**Engine CUDA-graph pitfall encountered during implementation:** SGLang's breakable prefill CUDA-graph runner rebuilt static batches without custom tail fields (`spec_mixed_num_tails`, `spec_mixed_tail_block`) and reconstructed `LogitsProcessorOutput` inside `_trim_logits_output` from a hardcoded whitelist that silently dropped `spec_mixed_tail_logits`, crashing graph-replayed mixed chunks until the runner explicitly preserved tail outputs or opted riding batches out to eager execution.

## Why it fits the hardware and the model

This failure mode is specific to high-concurrency, long-context, multi-turn serving on memory-constrained hybrid-attention models (Muse Spark Open: 16 full-attention + 46 SWA layers with `--swa-full-tokens-ratio 0.13`, 8x H200 NVLink node). When SWA pool sizing is tightened to free GPU memory for full-attention KV capacity and replicated weights, prefix-cache residency depends on turn-0 requests staying locked until their turn-1 continuations can admit promptly—or finishing after the cold-prefill allocation wave subsides. Simultaneously, on 16,384-token prefill chunks where pure-extend middle chunks skip layer 61 (`-14.6 ms/chunk`), injecting decode verify rows into middle chunks forfeits a large guaranteed prefill win for a small, partially converted decode gain.

## Results

Paired 8x H200 SXM A/B evaluations on SGLang v0.5.23 (token-ID multi-turn coding client, 1 / 4 / 16 / 32 concurrent users, 2026-11-18):

| Variant | c1 | c4 | c16 | c32 | Overall walk | Notes |
|---|---:|---:|---:|---:|---:|---|
| Ungated 8-token DFlash riders in all mixed chunks | -0.2% | +1.6% | -1.1% | -4.5% | **-1.95%** | c32 wall `209.0 -> 218.8 s` (`+9.8 s`) |
| Gated 8-token riders (unchunked warm prefills only, 6 runs at c4) | +0.4% | -0.1% | -1.0% | -0.1% | **-0.30%** | Eviction cascade eliminated, still net negative; rejected |

**32-user wall-time decomposition (`+9.8 s` total, `209.0 -> 218.8 s`) for ungated riders:**

| Component | Wall-time delta | Mechanism |
|---|---:|---|
| Lost prefixes (6 x 74k tokens) | **+11.9 s** | 452k tokens / 28 extra cold chunks re-prefilled after mid-storm LRU eviction |
| Full cold-chunk rider overhead | **+5.3 s** | Lost unread-last-layer skip + draft forward + DFlash rebuild + `8n` displaced rows |
| Warm-prefill rider overhead | **+0.7 s** | Extra per-chunk bookkeeping and tail work |
| Decode steps saved | **-7.0 s** | 239 decode steps eliminated |

Keeping middle chunks pure-extend (allowing plain 1-token decode rows to ride only prompt-ending chunks) preserved the unread-last-layer skip across ~100% of middle chunks and avoided the LRU eviction cascade.

## Tradeoffs and failure modes

- **Low-concurrency gains can mask catastrophic high-concurrency regressions.** Evaluating only at `c4` showed `+1.6%` and would have shipped a `-4.5%` regression at `c32`. Any change that accelerates turn-0 completion relative to cold-prompt admission must be tested under full-concurrency multi-turn arrival storms with realistic KV-pool pressure.
- **Tight SWA KV pools amplify LRU timing sensitivity.** Rebalancing `--swa-full-tokens-ratio` down to `0.13` leaves ~415k SWA tokens—ample when turn-0 requests finish together after the cold storm, but tight enough to evict unlocked prefixes if requests finish mid-storm and wait 30+ seconds behind FCFS cold prompts.
- **Protected LRU or priority turn-1 admission would be required to revisit.** Without protecting recently finished multi-turn prefixes from cold-storm eviction (or prioritizing short warm continuations ahead of queued cold prompts), finishing early decode turns mid-storm is actively harmful; and even with cold chunks excluded, warm-only speculative riders still failed to clear their per-forward overhead (`-0.30%`).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Sudhendra/open-kernel-challenge-2026](<https://github.com/Sudhendra/open-kernel-challenge-2026>)

## Related techniques

- [Mixed step: speculative verify rows and prefill chunks in one forward](<./mixed-verify-prefill-step.md>)
- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [Shrink the sliding-window KV pool ratio in hybrid SWA/full-attention models](<../kv-cache/swa-kv-pool-ratio-sizing.md>)
- [Compute final layer and LM head only for consumed prefill rows](<../prefill-batching/prefill-consumed-rows-only-output.md>)
- [Protected LRU segment for prefix-cache retention](<../kv-cache/protected-lru-prefix-cache-segment.md>)
- [Stock prefill delayer to coalesce later-turn prefill passes (hold admissions until a queue builds)](<../prefill-batching/prefill-delayer-coalesce-later-turns.md>)

<!-- END GENERATED REFERENCES -->
