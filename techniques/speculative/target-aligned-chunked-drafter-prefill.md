---
id: target-aligned-chunked-drafter-prefill
name: Match drafter prompt appends to target prefill chunks
category: speculative
secondary_categories:
  - prefill-batching
  - kv-cache
summary: >-
  Choose the target's prefill width first. Capture the hidden rows the drafter needs
  in device memory. A sliding-window drafter can skip entire chunks and append just
  the live suffix without splitting the target pass.
hardware:
  - Radeon 8060S (gfx1151)
  - Radeon Pro W7900 (gfx1100)
hardware_features:
  - strided device copies
model_features:
  - DFlash and DFlash2 drafters that consume target hidden rows
models:
  - Laguna S 2.1 Q4_K_M
  - Qwen3.8-27B Q4_K_M
  - Muse Glimmer 1.5 30B UD-Q4_K_XL
bottleneck: latency/launch
related:
  - batched-kv-only-mtp-prompt-priming
  - dflash-greedy-verify-tap-handoff
  - compacted-sliding-window-draft-kv-logical-start
  - selective-fp32-recompute-nonfinite-wmma
  - kv-outer-cache-sized-prefill-tiles
projects:
  - project: hipengine
    status: opt-in
    date: 2026-12-29
    result: >-
      Laguna S 2.1 with BF16 DFlash on gfx1151, 64 to 128 rows per append: median wall time
      for eight warm requests fell from 33.245 to 24.831 s. The longest prefill call grew
      from 0.633 to 0.962 s.
  - project: hipengine
    status: opt-in
    date: 2026-12-30
    result: >-
      Qwen3.8-27B DFlash2 on gfx1151, 5,021 prompt tokens: using the target's 256-row chunks
      took 10.3 and 10.4 s versus 14.1 and 13.8 s with the larger chunks.
  - project: hipengine
    status: opt-in
    date: 2026-12-29
    result: >-
      Glimmer 1.5 with Q4_K_M DFlash2 on W7900: staging BF16 features on device cut wall
      time from 51.341 to 50.253 s with the same 42 outputs and 1,191 verification rounds.
lineage:
  origin: hipEngine's prompt ingestion for drafters that read intermediate target layers.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/speculative/laguna_dflash.py
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-laguna-dflash-wide-prefill-IUm23TeQADKj.md
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-29-laguna-dflash-prefill-NEq5ZJX7UWlP.md
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-29-laguna-prompt-alignment-awgW8L8j5SaF.md
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-dflash2-27b-prompt-chunks-Lw4mBt7ZcN9e.md
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-29-glimmer-prompt-taps-6WFAl2HCU2KV.md
    - https://github.com/shisa-ai/hipEngine/commit/14b5858b27
---

## What it does

A drafter that reads intermediate target layers can force the target to process the prompt
one token at a time. Let the target choose its normal prefill width. Give the drafter enough
space to consume the live part of each chunk before the target overwrites its activations.

## How it works

1. Find the chunk size that works well **without** the drafter. Count target calls and draft
   appends separately. A 64-row buffer can split every 128-row attention pass in two.
2. For each required layer, write its features into the corresponding columns of a
   `[token, layer × hidden]` buffer. Glimmer uses a [strided BF16 copy](https://github.com/shisa-ai/hipEngine/commit/14b5858b27)
   into existing draft scratch. Fall back to host staging if the chunk does not fit.
3. For a drafter that projects each row independently into a window of `W` tokens,
   [count the tokens still to come](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/speculative/laguna_dflash.py), including later scheduler calls. If `R` remain
   after this chunk, append at most its last `max(0, W − R)` rows. Advance the draft
   position over skipped rows. Skip capture altogether when `R ≥ W`.
4. Append at the original absolute positions after all layers have contributed. Split
   the append, not the target pass, if the drafter accepts fewer rows. A sliding window
   alone does not justify skipping rows if they affect later draft states.

## Results

On gfx1151, [Laguna](https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-29-laguna-prompt-alignment-awgW8L8j5SaF.md)
needed 9 instead of 17 appends for 1,025 tokens when the buffer grew from 64 to 128 rows.
The [wider target pass](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-laguna-dflash-wide-prefill-IUm23TeQADKj.md) then used 1,024 rows and fed only the final 512 to the drafter.
For 3,072 tokens, median prefill over three alternating rounds fell from 16.87 s at 128
rows to 10.30 s. Doubling to 2,048 took 10.03 s but made other requests wait twice as
long per chunk. Across six tested prompt lengths, skipping rows preserved draft KV,
metadata and proposals bit for bit.

[Qwen3.8-27B](https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-dflash2-27b-prompt-chunks-Lw4mBt7ZcN9e.md)
benefited from shrinking 4,096-row chunks to 256 on a 5,021-token prompt. At 1,500 tokens
both paths took 3.1 s.

## Tradeoffs and pitfalls

Test feature capture and chunk size separately. With fixed chunking, Laguna's final logits
matched bit for bit with capture on and off. [Serial and 64-row prefill](https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-29-laguna-dflash-prefill-NEq5ZJX7UWlP.md)
matched on only 21 of 24 greedy outputs. Compare intermediate rows too: a non-finite value in an earlier
row can reach the drafter even when the last target prediction looks correct.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/speculative/laguna_dflash.py>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-laguna-dflash-wide-prefill-IUm23TeQADKj.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-29-laguna-dflash-prefill-NEq5ZJX7UWlP.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-29-laguna-prompt-alignment-awgW8L8j5SaF.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-dflash2-27b-prompt-chunks-Lw4mBt7ZcN9e.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-29-glimmer-prompt-taps-6WFAl2HCU2KV.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/commit/14b5858b27>)

## Related techniques

- [Batched KV-only MTP prompt priming](<./batched-kv-only-mtp-prompt-priming.md>)
- [Device-side greedy verification and staged target-tap handoff for DFlash2](<./dflash-greedy-verify-tap-handoff.md>)
- [Bounded sliding-window draft KV compacted in place with a logical absolute start](<../kv-cache/compacted-sliding-window-draft-kv-logical-start.md>)
- [Selective FP32 recomputation of non-finite WMMA accumulators](<../numerics/selective-fp32-recompute-nonfinite-wmma.md>)
- [Convert each KV block once across cache-sized prefill attention tiles](<../attention-kernels/kv-outer-cache-sized-prefill-tiles.md>)

<!-- END GENERATED REFERENCES -->
