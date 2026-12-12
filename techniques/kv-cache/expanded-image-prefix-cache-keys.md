---
id: expanded-image-prefix-cache-keys
name: Image-aware prefix caching with expanded visual spans
category: kv-cache
secondary_categories:
  - "serving-system"
  - "model-specific"
summary: "Represent each image by its content tag repeated for its visual token count, then translate a cache hit back to a valid prompt boundary before resuming prefill."
hardware:
  - RTX 3090 (sm_86)
hardware_features:
  - "host embedding cache"
  - "GPU KV cache"
model_features:
  - "image placeholders"
  - "variable-length visual embeddings"
  - "multimodal rotary positions"
models:
  - Qwen4-35B-A3B
bottleneck: latency/launch
projects:
  - project: q4x
    status: default
    date: 2026-12-11
    result: "Two RTX 3090s. A cold image prompt took 4,188.9 ms of server prefill, a follow-up 68.3 ms and a retry 56.3 ms. Changing the image yielded zero cached positions and 4,063.1 ms."
lineage:
  origin: "Content-based matching also appears in dsx. The q4x implementation combines a separate encoder LRU with expanded cache keys and a reverse mapping to raw image boundaries."
  credit:
    - q4x contributors
  confidence: high
  source_urls:
    - https://huggingface.co/Qwen/Qwen4-35B-A3B
related:
  - "native-vision-tower-mrope"
  - "longest-common-token-prefix-reuse"
  - "prompt-boundary-checkpoints-exact-retry"
---

## What it does

An image placeholder consumes one ID in the request but can produce thousands of positions in the model.
The cache needs to distinguish image content and count positions in the same coordinates as the KV cache.
The server also needs a way to resume from that position using the original text and images.

## How it works

Keep two independent caches. The first stores encoded embeddings and image geometry. q4x uses a 16-entry
host LRU keyed by a 64-bit FNV-1a digest of the input bytes and their length. Reusing an image in a different
prompt can hit this cache even when no language-model state is reusable.

For the prefix cache, reserve the high bit of a 32-bit ID for synthetic tags. Fold the image digest and
length into the remaining bits. Repeat the tag once per visual embedding in a comparison-only sequence.
Store the half-open expanded span and image ordinal for each raw placeholder. Text IDs each span one position.

For example, `[A, image, B]` with three visual rows compares as `[A, tag, tag, tag, B]`.
A match of four positions resumes at raw token `B`, skipping the image. A match of two ends inside the image.
In that case q4x resets and prefills the complete request. Synthetic IDs must never be embedded as text.

## Why it fits the hardware and the model

A vision encoder can be expensive even for a short text prompt. Reusing both the encoder output and the
expanded language-model prefix also saves attention and recurrent-state updates. Keep the checkpoint's
rotary position state consistent with the expanded prefix.

## Results

In one four-request q4x trace on two RTX 3090s, the server reported the following prefill times.

| Request | Cached expanded positions | Prefill (ms) |
|---|---:|---:|
| First image | 0 | 4,188.9 |
| Follow-up with that image | 1,635 | 68.3 |
| Retry | 1,590 | 56.3 |
| Different image | 0 | 4,063.1 |

The follow-up has a different text suffix. The trace measures the combined cache paths and does not isolate
the cost of vision encoding. The exact retry generated 36 tokens versus 45 on the cold request at temperature zero.
The trace predates a reduction-order fix. It demonstrates reuse, while output parity needs a separate test.

## Tradeoffs and pitfalls

A 31-bit tag can collide. Repeating it encodes length without adding entropy. For untrusted inputs, verify
the full image identity before accepting a hit. Include preprocessing options, encoder revision and model
variant in the appropriate cache namespaces. Test different images of equal dimensions, reordered images,
mismatched placeholder counts and hits inside a visual span.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Qwen/Qwen4-35B-A3B](<https://huggingface.co/Qwen/Qwen4-35B-A3B>)

## Related techniques

- [Native vision tower with bit-exact preprocessing and 3-D M-RoPE positions](<../model-specific/native-vision-tower-mrope.md>)
- [Prompt prefix reuse by longest common token-id prefix across sessions](<./longest-common-token-prefix-reuse.md>)
- [Prompt-boundary checkpoints (turn boundary, near-tail, root) with exact-retry logit reuse](<./prompt-boundary-checkpoints-exact-retry.md>)

<!-- END GENERATED REFERENCES -->
