---
id: incremental-output-decode
name: Incrementally decode streamed output instead of re-decoding the whole answer
category: serving-system
secondary_categories:
  - speculative
  - methodology
summary: >-
  Keep a UTF-8 decoder per request and feed it only newly committed tokens. This
  avoids rescanning the answer on every update. On a W7900, Qwen4 took 14.048
  instead of 16.067 ms/token over one 3,000-token response.
hardware:
  - Radeon 8060S (gfx1151)
  - Radeon Pro W7900 (gfx1100, 48 GB)
hardware_features:
  - host-side detokenization
  - streaming response
  - speculative verify blocks
models:
  - Gemma 4 26B-A4B UD-Q4_K_XL
  - Qwen4-35B-A3B (UD-Q4_K_XL, gfx1100)
  - NemoChonk Nano 95B-A7B (gfx1100)
model_features:
  - incremental tokenizer decode
  - sampler planning once per request
  - streaming output
  - MTP verification
bottleneck: latency
related:
  - lazy-prompt-decode
  - incremental-tool-call-streaming
  - chat-prompt-token-cache
  - segment-aware-chat-template-tokenization
  - speculative-state-in-prefix-cache
projects:
  - project: hipengine
    status: default
    date: 2026-12-26
    result: >-
      gfx1100 Qwen4-35B-A3B UD-Q4_K_XL on W7900, one prompt and 3,000 greedy outputs, old
      and new paths in one process with old first: plain decode 16.067 -> 14.048 ms/token,
      last quarter 16.619 -> 13.195 ms/token; MTP Q8 14.167 -> 13.288 ms/token, last quarter
      15.021 -> 13.085 ms/token. Token IDs and text were identical.
  - project: hipengine
    status: default
    date: 2026-12-26
    result: >-
      W7900 NemoChonk Nano 95B-A7B, incremental text plus once-per-request sampler
      planning, one prompt with 6,000 greedy outputs at MTP depth 1: 9.281 -> 8.798 ms/token; GPU idle
      between cycles for the first/last sixth 379/1,918 -> 246/393 us.
  - project: hipengine
    status: default
    date: 2026-12-30
    result: >-
      Gemma 4 on gfx1151: the HTTP test produced 40 nonempty updates both with and without
      MTP. Concatenated text matched blocking output.
lineage:
  origin: >-
    hipEngine compared incremental and whole-answer detokenization in the Qwen4
    and NemoChonk serving loops.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/commit/53df007eee
    - https://github.com/shisa-ai/hipEngine/commit/ab1605ee70
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/chat/qwen4_exp.py
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/tokenization/nemochonk.py
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-qwen4-incremental-decode-NjMGUlcai3Gj.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-nemochonk-incremental-decode-zcpjGO4fVPdP.md
    - https://github.com/shisa-ai/hipEngine/commit/96226e6bd4
    - https://github.com/shisa-ai/hipEngine/commit/52a7d569fb
---

## What it does

A server that detokenizes the whole answer after every token visits `n(n+1)/2`
token positions for an `n`-token reply. An incremental decoder visits each position
once. It carries incomplete characters across updates so the final text matches a
single decode of all committed tokens.

## How it works

- **Carry incomplete characters forward.** Feed token bytes to a persistent UTF-8
  decoder. A token can end partway through a character. Decoding it independently
  can insert a replacement character before the remaining bytes arrive.
- **Flush at tokenizer boundaries.** [Qwen4](https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/chat/qwen4_exp.py)
  flushes and restarts the decoder around output delimiters. [NemoChonk](https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/tokenization/nemochonk.py)
  flushes pending bytes before emitting a special token and at the end of the answer.
- **Committed-token boundary.** Speculative verification can commit several tokens at once;
  feed the accepted token IDs in order and leave rejected drafts out of decoder state.
- **Separate committed text from publishable text.** Hold a suffix that could still complete
  a stop string or tool marker. Stream the safe prefix once and withhold tool calls until
  validation. [Qwen4](https://github.com/shisa-ai/hipEngine/commit/ab1605ee70) had buffered
  even ordinary text when tools were declared. Test delivery by [blocking generation](https://github.com/shisa-ai/hipEngine/commit/53df007eee)
  until the client receives an update. Final text equality alone misses this failure.
- **Check against whole-answer decoding.** Compare concatenated pieces after flushing
  against the tokenizer's decode of the same IDs. Both hipEngine experiments exercised
  300 random sequences with split and invalid UTF-8 and special tokens or chat markers.
  The [tool-call streaming entry](<./incremental-tool-call-streaming.md>) describes a
  byte-fallback pipeline where the entire run must be buffered.

## Why it fits the hardware and the model

When the host prepares text before launching the next GPU step, the GPU waits for
the tokenizer. In a synthetic Qwen4 test, decoding the whole answer once took 2.7 ms
at 4,000 tokens and 10.7 ms at 16,000. On Nano the same operation took 29 µs at 128
tokens and 2,423 µs at 16,000. Short answers hide most of the cost.

## Results

Both W7900 comparisons used one greedy run per variant with an 8,192-token context
and prefix reuse off. The [Qwen4 comparison](https://github.com/shisa-ai/hipEngine/commit/96226e6bd4)
ran the old path first in the same process (one prompt, 3,000 output tokens). The separate
[NemoChonk MTP run](https://github.com/shisa-ai/hipEngine/commit/52a7d569fb) generated 6,000 tokens and
also moved sampler planning out of the loop. Its timing includes both changes.

| Model / mode | Before | After |
|---|---:|---:|
| Qwen4 UD-Q4_K_XL plain decode | 16.067 ms/token | 14.048 ms/token |
| Qwen4 plain decode, last quarter | 16.619 ms/token | 13.195 ms/token |
| Qwen4 MTP Q8 decode | 14.167 ms/token | 13.288 ms/token |
| Qwen4 MTP Q8, last quarter | 15.021 ms/token | 13.085 ms/token |
| NemoChonk Nano decode | 9.281 ms/token | 8.798 ms/token |
| Nano median GPU idle between cycles, first sixth | 379 µs | 246 µs |
| Nano median GPU idle between cycles, last sixth | 1,918 µs | 393 µs |

Token IDs and text matched exactly in both comparisons.

## Tradeoffs and pitfalls

A UTF-8 decoder alone cannot handle a tokenizer that revises earlier text. Buffer
any suffix that its cleanup rules can still change before emitting the next piece.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/commit/53df007eee>), [Citation 2](<https://github.com/shisa-ai/hipEngine/commit/ab1605ee70>), [Citation 3](<https://github.com/shisa-ai/hipEngine>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/chat/qwen4_exp.py>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/tokenization/nemochonk.py>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-qwen4-incremental-decode-NjMGUlcai3Gj.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-nemochonk-incremental-decode-zcpjGO4fVPdP.md>), [Citation 8](<https://github.com/shisa-ai/hipEngine/commit/96226e6bd4>), [Citation 9](<https://github.com/shisa-ai/hipEngine/commit/52a7d569fb>)

## Related techniques

- [Lazy decode of the prompt text for text-only chat requests](<./lazy-prompt-decode.md>)
- [Incremental streaming of tool-call arguments with a UTF-8-safe streaming detokenizer](<./incremental-tool-call-streaming.md>)
- [Per-piece token-id LRU cache for chat prompt encoding](<./chat-prompt-token-cache.md>)
- [Exact chat-template port with segment-aware tokenization (control-token anti-injection)](<./segment-aware-chat-template-tokenization.md>)
- [Saving drafter/MTP state in prefix-cache entries and keeping positions exact after speculative stops](<../kv-cache/speculative-state-in-prefix-cache.md>)

<!-- END GENERATED REFERENCES -->
