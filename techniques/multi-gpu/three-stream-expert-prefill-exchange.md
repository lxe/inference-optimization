---
id: three-stream-expert-prefill-exchange
name: Three-stream activation exchange for expert-split prefill
category: multi-gpu
secondary_categories:
  - "moe"
  - "prefill-batching"
summary: "Split a prompt into slices so the second GPU can receive the next slice, run its resident experts and return the preceding partial sum concurrently."
hardware:
  - RTX 3090 (sm_86)
hardware_features:
  - "PCIe 3.0 x4"
  - "concurrent H2D and D2H copy engines"
  - "CUDA streams and events"
  - "mapped pinned host memory"
model_features:
  - "resident experts split across two GPUs"
  - "top-8 routing"
  - "2048-wide hidden states"
models:
  - Qwen4-35B-A3B
bottleneck: PCIe
projects:
  - project: q4x
    status: default
    date: 2026-12-11
    result: "Two RTX 3090s, 16,384 prompt tokens, NVFP4 KV, speculation off. Four slices reduced time to first token from 4,479.5 to 4,230.6 ms. One run per setting."
lineage:
  origin: "q4x applied CUDA copy and compute overlap to a host-mediated expert split. The stage sweep isolates this implementation from concurrent attention and projection changes."
  credit:
    - q4x contributors
  confidence: high
  source_urls:
    - https://huggingface.co/Qwen/Qwen4-35B-A3B
related:
  - "compressed-activation-exchange-over-pcie"
  - "lock-free-cross-gpu-handoff-mapped-host-wait-value"
  - "moe-expert-split-across-gpus"
  - "two-stream-prefill-microbatch-overlap"
---

## What it does

When the second GPU owns part of a mixture-of-experts layer, it needs the routed activations before it can
compute its contribution. Returning the entire result after all experts finish leaves both copy engines idle
during compute. Splitting the token rows lets each direction make progress independently.

## How it works

1. GPU 0 routes the sub-batch and publishes the token rows, expert IDs and weights in mapped host memory.
   GPU 1 waits for the route sequence number on its input stream and copies the routing metadata once.
2. For each slice, enqueue two host-to-device copies, one for the INT8 values and one for FP16 scales.
   At width 2,048 with groups of 32, each token occupies 2,048 data bytes and 128 scale bytes.
   Keep both offsets relative to the full sub-batch. Record an input-ready event after both copies.
3. The compute stream waits on that slice's event, unpacks it, groups the routed slots by local expert and
   produces a compressed partial sum. A second event releases the result to the device-to-host stream.
4. The output stream returns values and scales to the same token offsets. It publishes the completion flag
   after the final return copy. GPU 0 can work on its own experts until it needs to combine the two results.

For example, while GPU 1 computes rows 512–1,023 it can receive rows 1,024–1,535 and return rows 0–511.
A single copy stream would serialize the two transfers. A device-wide synchronization would also stall compute.

## Why it fits the hardware and the model

The second RTX 3090 uses a PCIe 3.0 x4 link without peer access. The expert weights stay on their owning GPUs.
The implementation uses this path for ungraphed prefill with Trellis experts on both devices, Q8 exchange
and at least 512 rows. It defaults to four slices and caps the count at one per 128 rows, up to eight.

## Results

The q4x sweep used a 5.20 bpw checkpoint, GPU 0 expert fraction 0.42, NVFP4 KV, 16,384 prompt tokens,
eight generated tokens and no speculation. Each setting ran once. The MoE column is one profiled
2,048-token chunk at step 4. The other columns cover the whole prompt.

| Slices | MoE time (ms) | Time to first token (ms) | Prefill (tokens/s) |
|---|---:|---:|---:|
| Pipeline disabled | 236.72 | 4,479.48 | 3,657.57 |
| 1 | 231.73 | 4,461.06 | 3,672.67 |
| 2 | 194.05 | 4,256.46 | 3,849.21 |
| 4 | 195.99 | 4,230.63 | 3,872.71 |

Four slices improved prompt throughput by 5.9% over the disabled path. Two captured most of that gain.
The small difference between two and four needs repeated runs before selecting a winner on another system.

## Tradeoffs and pitfalls

Smaller slices reduce the number of tokens that can reuse one expert's weights. Sweep slice count at
fixed routing, KV format and prompt length. Measure both the first GPU's wait and full prompt time.
Check that the consumer cannot observe a ready flag before the scale plane arrives. Give each in-flight
slice distinct storage or enforce a return-copy completion dependency before recycling its buffer.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Qwen/Qwen4-35B-A3B](<https://huggingface.co/Qwen/Qwen4-35B-A3B>)

## Related techniques

- [Quantized activation exchange over a slow PCIe link (Q8_0 or f16 + row scale, windowed pipelining)](<./compressed-activation-exchange-over-pcie.md>)
- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<./lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [Expert-split MoE across GPUs with routing-frequency balance and disjoint expert caches](<../moe/moe-expert-split-across-gpus.md>)
- [Split prefill into micro-batches on two streams to overlap compute with memory or communication](<../prefill-batching/two-stream-prefill-microbatch-overlap.md>)

<!-- END GENERATED REFERENCES -->
