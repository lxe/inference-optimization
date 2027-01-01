---
id: unread-last-layer-skip-breakable-cuda-graph
name: "Unread last-layer skip via conditional segments in breakable prefill CUDA graphs"
category: prefill-batching
secondary_categories:
  - launch-fusion
  - serving-system
summary: "In multi-chunk prefill, the final transformer layer's post-attention path (o_proj, MoE,
  norms, all-gather) is provably unread on middle chunks once its KV cache is written, and on
  prompt-ending chunks only the final token row per sequence is read by LogitsProcessor. Adding a
  conditional segment primitive (run_segment_if) to SGLang's BreakableCUDAGraph skips layer 61's
  captured tail bit-identically on middle chunks (-14.6 ms/chunk median) and runs only the <= 256
  consumed rows eagerly on prompt-ending chunks (-9 to -11 ms/chunk, 33 MB allocation), while
  keeping a captured full-tail fallback that avoids +2.2 to +2.7 GB eager OOM spikes."
hardware:
  - Radeon 8060S (gfx1151, eager prefill)
  - "8x H200 SXM (sm_90a) NVLink node"
  - "H200 SXM (sm_90a)"
hardware_features:
  - "breakable piecewise CUDA graphs"
  - "conditional CUDA-graph segment replay"
models:
  - Qwen3.6-35B-A3B UD-Q4_K_M
  - Qwen3.8-Flash-Next UD-Q4_K_XL
  - "Muse Spark Open 816B-A42B NVFP4 + Muse-Spark-Open-DFlash2 drafter"
model_features:
  - "62-layer MoE with BF16 final layer (layer 61)"
  - "chunked prefill (16,384-token chunks over 64k-74k prompts)"
  - "DFlash2 auxiliary hidden-state taps on layers {1, 16, 30, 44, 59} (final layer not tapped)"
bottleneck: compute
related:
  - prefill-consumed-rows-only-output
  - prefill-dependency-cone-late-layers
  - cuda-graph-lifetime-safety-rules
  - mixed-verify-prefill-step
  - large-prefill-chunk-size
projects:
  - project: other:sudhendra-okc-2026
    status: adopted
    date: 2026-11-16
    result: "8x H200 cold 16k prefill trace (32 rank-chunks): Mode A (middle chunks) removed
      12.1-17.6 ms/chunk (median 14.6 ms/chunk, bit-identical); Mode B (prompt-ending/mixed batches
      <= 256 reqs) removed ~9-11 ms/chunk with only 33 MB eager allocation (fixing an earlier +2.2 to
      +2.7 GB runtime peak spike from full-16k eager fallback); pairing with final-only mixed chunks
      raised Mode A coverage from ~10% to ~100% of middle chunks; 22/22 alternating run/skip
      breakable-graph replays bit-equal to eager"
  - project: hipengine
    status: adopted
    date: 2026-12-21
    result: >-
      Eager gfx1151 prefill, paired medians: Flash-Next 7,680 tokens with 4,096-token
      chunks 8,029.05 -> 7,685.65 ms; Qwen3.6 1,024 tokens 552.95 -> 545.54 ms.
      Identical logits on both. Flash-Next skipped intermediate tails only.
lineage:
  origin: "Original conditional breakable-CUDA-graph segment primitive (run_segment_if) and
    two-mode unread last-layer skip implemented in SGLang during the Open Kernel Challenge 2026
    serving track; documents why skipping draft-KV writes outside the sliding window is not lossless
    under prefix caching (matching SGLang PR #50740)."
  credit:
    - shisa-ai/hipEngine contributors (eager HIP adaptation)
    - "Sudhendra Kambhamettu (@Sudhendra)"
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/commit/57e6d94638
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/EXPERIMENTS.md
    - https://github.com/Sudhendra/open-kernel-challenge-2026
    - https://github.com/sgl-project/sglang/pull/50740
---

## What it does

During multi-chunk prefill of long prompts (64k–74k tokens split into 16,384-token chunks), the final transformer layer must still compute `QKV` and write `K/V` into the KV cache so later chunks and decode turns can attend to those tokens. However, once layer 61's `K/V` write completes, the rest of the final layer—attention output computation, `o_proj`, the BF16 MoE layer, boundary norms, and hidden-state all-gather—produces outputs that are **provably unread** on middle chunks when no logits, logprobs, embeddings, hidden states, or expert traces are requested and the speculative drafter does not tap the final layer (Muse Spark's DFlash2 taps layers `{1, 16, 30, 44, 59}`). Even on prompt-ending and mixed chunks, `LogitsProcessor` reads only the final token row of each sequence (`cumsum(extend_seq_lens) - 1`).

Capturing the final layer's post-attention tail inside a conditional segment of SGLang's `BreakableCUDAGraph` lets the engine skip that segment dynamically at replay time without breaking CUDA-graph capture or triggering a gigabyte-scale eager fallback. On 8x H200, this removes **14.6 ms/chunk** (median) on middle chunks bit-identically and **~9–11 ms/chunk** on prompt-ending chunks.

## How it works

Add a generic `run_segment_if(body, runs=, on_skip=)` primitive to `BreakableCUDAGraph` so the graph runner captures layer 61's tail as its own toggleable graph segment and selects among three exact modes at replay time:

1. **Mode A — Unread middle chunks (bit-identical).** Active when the chunk produces no committed tokens/logits, requests no logprobs/embeddings/hidden-state capture, and has no active expert capturer (`get_global_experts_capturer() is None`). `RadixAttention` executes `write_extend_kv_only` (invoking the identical `set_kv_buffer` call as stock), skips the captured tail segment, and zeroes the hidden-state buffer (~0.1 ms `memset`).
2. **Mode B — Prompt-ending or mixed batches with `<= 256` consumed rows.** Runs layer-61 attention on all rows, skips the captured 16k tail segment, and runs the stock tail eagerly *only* on the `<= 256` rows read by `LogitsProcessor`. Because the eager slice has at most 256 rows instead of 16,384, transient eager memory is only **~33 MB**.
3. **Full captured fallback.** Whenever `return_logprob`, prompt logprobs, embeddings, full hidden-state capture, expert-routing capture, or `> 256` consumed rows are required, `runs=True` replays the captured full-16k tail segment inside the existing graph memory pool—avoiding any eager memory spike.

**Scheduler synergy (`mixed_chunk_final_only`).** Under standard mixed-chunk prefill, decoding requests ride along on every prefill chunk, forcing middle chunks out of Mode A into Mode B (~10% Mode A coverage). Restricting decode riders to prompt-ending chunks keeps middle chunks pure EXTEND, lifting Mode A coverage from **~10%** to **~100%** of cold middle chunks.

## Why it fits the hardware and the model

On Muse Spark Open, layer 61 is a full-precision **BF16 MoE** layer (layers 1–60 are NVFP4), making the final layer disproportionately expensive per 16k chunk (**12.1–17.6 ms/chunk** vs ~2.2 ms for an NVFP4 MoE layer). Skipping layer 61's unread post-attention tail removes ~15 ms from every middle chunk—equivalent to roughly 3% of a 500 ms cold chunk—with zero precision loss and zero extra GPU memory. Keeping the full tail captured as a conditional graph segment solves the memory-peak failure that blocked naive eager-fallback implementations (compare [prefill-consumed-rows-only-output](<./prefill-consumed-rows-only-output.md>)).

## Results

**The dependency test also applies without graphs.** In [hipEngine's eager path](https://github.com/shisa-ai/hipEngine/commit/57e6d94638),
intermediate chunks still write KV. Qwen3.6 can also project only the consumed row on
an eligible final chunk. On Flash-Next, shrinking the final chunk's tail changed logits
and ran slower, so only intermediate chunks skip it. The retained path matched logits
exactly. Keep the full path when hidden states feed another consumer.

| Measurement | Hardware & Conditions | Result |
|---|---|---|
| Mode A (unread middle chunks) | 8x H200 SXM, cold 16k prefill trace (32 rank-chunks) | **-12.1 to -17.6 ms/chunk**, median **-14.6 ms/chunk** (bit-identical) |
| Mode B (prompt-ending / mixed `<= 256` reqs) | Same | **-9 to -11 ms/chunk**; transient eager allocation **33 MB** (down from **+2.7 GB** full-16k eager fallback bug) |
| Mode A applicability w/ `mixed_chunk_final_only` | 8x H200 SXM | **~10% -> ~100%** of cold middle chunks |
| Breakable-graph correctness gate | 1x H200 SXM | **22/22** passed alternating run/skip/run/skip replays, bit-equal to eager |

Shipped on 8x H200 from the Nov 16 scored stack (**2.6814x**, +10.6% raw 32-user throughput over 2.416x together with copy-engine overlap and wave-aware FA3 splits) through the final verified stack (**3.073x** geometric-mean frontier speedup over stock SGLang).

## Tradeoffs and failure modes

- **Full-chunk eager fallback causes a concurrency-dependent +2.2 to +2.7 GB memory spike.** An earlier implementation skipped capturing layer 61's tail and ran layer 61's `o_proj` and BF16 Triton MoE *eagerly* on all 16k rows whenever `return_logprob` was requested. Startup memory matched stock and 16-user runs read **-0.8 GB**, yet 32-user runs spiked **+2.2 to +2.7 GB** over stock because only 32-user concurrency ran a logprob chunk concurrently with 31 decoding users. Capturing the full tail as a toggleable segment in `BreakableCUDAGraph` eliminated this hazard completely.
- **Every hidden-state consumer must gate the skip.** Omitting `get_global_experts_capturer() is None` silently drops middle-chunk layer-61 expert IDs and compacts final-chunk survivor rows into indices `0..n-1`. Non-DFlash deployments requesting `capture_hidden_mode`, embeddings, or prompt logprobs must likewise force the full captured segment.
- **Speculative riders in cold middle chunks cancel the gain.** Letting decoding requests verify 8-token speculative blocks inside cold middle chunks breaks Mode A and adds draft forward + eager tail + DFlash rebuild overhead (**+17 to +30 ms/chunk**), contributing to a **-1.95%** overall serving regression when tested.
- **Related trap — skipping DFlash draft KV writes outside the 2,048 sliding window is NOT lossless.** Skipping draft-model hidden projection and draft-KV writes for prompt tokens outside the 2,048 sliding window initially saved **15.4 ms/chunk** (~2 ms/chunk after sharding the draft feature projection), but broke prefix caching: a later request sharing >2,048 tokens of that prefix lost draft KV and suffered a **7.5–17.7% acceptance drop** over the next 2,400 tokens (also documented in SGLang [#50740](<https://github.com/sgl-project/sglang/pull/50740>)). Unlike layer 61's unread hidden output, draft KV is a persisted prefix-cache artifact and must not be skipped.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/commit/57e6d94638>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/EXPERIMENTS.md>)
- [Sudhendra/open-kernel-challenge-2026](<https://github.com/Sudhendra/open-kernel-challenge-2026>)
- [\[Feat\] spec/dflash: Per-request draft KV ring for all-sliding-window MHA drafts (trtllm_mha, fa4)](<https://github.com/sgl-project/sglang/pull/50740>)

## Related techniques

- [Compute final layer and LM head only for consumed prefill rows](<./prefill-consumed-rows-only-output.md>)
- [Prefill dependency cone: run late layers only on positions still attended to](<./prefill-dependency-cone-late-layers.md>)
- [CUDA graph capture and lifetime safety rules](<../launch-fusion/cuda-graph-lifetime-safety-rules.md>)
- [Mixed step: speculative verify rows and prefill chunks in one forward](<../speculative/mixed-verify-prefill-step.md>)
- [Larger prefill chunks to amortize per-chunk costs](<./large-prefill-chunk-size.md>)

<!-- END GENERATED REFERENCES -->
