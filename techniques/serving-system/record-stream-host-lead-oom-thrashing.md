---
id: record-stream-host-lead-oom-thrashing
name: "Avoid record_stream OOM thrashing under deep host-ahead multi-stream prefill"
category: serving-system
secondary_categories:
  - multi-gpu
  - prefill-batching
summary: "Pinning communication buffers with PyTorch tensor.record_stream(comm_stream) causes severe OOM thrashing when an async serving host enqueues an entire ~500 ms prefill chunk ahead of the GPU: no comm_stream event retires during host submission, pinning every layer's collective buffers across 62 layers x 2 microbatches until 125 allocator OOM retries spike a chunk to 2,132 ms despite 20.7 GB free/rank. Dropping record_stream and releasing explicit tensor handles after compute_stream.wait_event(comm_done) eliminates the retries."
hardware:
  - "8x H200 SXM (sm_90a) NVLink node"
hardware_features:
  - CUDA multi-stream execution
  - PyTorch CUDA caching allocator
  - "CUDA events (record_event / wait_event)"
  - NVLink
models:
  - Muse Spark Open 816B-A42B NVFP4
model_features:
  - 62-layer MoE transformer
  - 16,384-token chunked prefill
  - "TP=8 / EP=8"
bottleneck: VRAM
related:
  - two-stream-prefill-microbatch-overlap
  - stream-ordered-pool-for-transient-buffers
  - free-dead-weight-copies-to-grow-kv-pool
  - copy-engine-allgather-overlapped-with-shard-gemm
  - early-allgather-on-comm-stream
projects:
  - project: "other:sudhendra-okc-2026"
    status: adopted
    date: 2026-11-13
    result: "8x H200 two-microbatch prefill overlap with 20.7 GB free/rank: record_stream triggered 125 allocator OOM retries (0 in control) and a 2,132 ms chunk spike (vs 441 ms unhit / 481 ms graph); replacing record_stream with explicit handle retention released after compute_stream.wait_event(comm_done) eliminated all OOM retries"
lineage:
  origin: "Original root-cause diagnosis and allocator lifetime fix from two-microbatch sequence-parallel prefill overlap experiments on SGLang v0.5.23 serving Meta Muse Spark Open across 8x H200."
  credit:
    - "Sudhendra Kambhamettu (@Sudhendra)"
  confidence: high
  source_urls:
    - "https://github.com/Sudhendra/open-kernel-challenge-2026"
---

## What it does

Multi-stream communication/compute overlap in PyTorch usually guards every tensor passed to a side communication stream with `tensor.record_stream(comm_stream)`. Under deep host-ahead execution—where the CPU scheduler enqueues an entire ~500 ms chunked prefill forward before the GPU finishes the early layers—`record_stream` prevents PyTorch's CUDA caching allocator from reusing any communication buffer until the GPU physically completes `comm_stream`'s recorded events. Across 62 layers and two microbatches, those unrecycled transient buffers exhaust tens of gigabytes of free VRAM and force repeated allocator OOM drains and retries.

Replacing `record_stream` with explicit handle-owned tensor references that are dropped immediately after `compute_stream.wait_event(comm_done)` lets the caching allocator recycle every collective buffer immediately on `compute_stream`, eliminating allocator OOM thrashing while preserving strict stream ordering.

## How it works

PyTorch's CUDA caching allocator tracks stream ownership per block. When a tensor allocated on `compute_stream` is handed to `comm_stream`:

1. **Why `record_stream` pins VRAM across the entire forward pass.** Calling `buf.record_stream(comm_stream)` registers `comm_stream` on the underlying block. When Python frees `buf` on `compute_stream`, the allocator cannot put the block back into `compute_stream`'s free list immediately; instead, it records an event on `comm_stream` and defers reuse until `cudaEventQuery` reports completion on the host. When the host thread runs ~500 ms ahead of the GPU submitting a 16,384-token prefill chunk, **zero** `comm_stream` events have completed on the GPU while layers 0 through 61 are being enqueued. Every collective buffer for all `62 layers x 2 microbatches` remains quarantined in the allocator until free VRAM runs dry, forcing a synchronous `cudaDeviceSynchronize` / cache flush retry cycle.
2. **Event-ordered explicit lifetime management.** Instead of calling `record_stream`, attach the communication input/output tensors to the pending collective handle returned by the non-blocking collective launch:
   - On `compute_stream`: record `ready_ev` after producing the collective input.
   - On `comm_stream`: `wait_event(ready_ev)`, launch the collective, and record `comm_done`.
   - Hold references to the collective tensors inside the handle object so Python cannot free them early.
   - When `compute_stream` reaches the join point: call `compute_stream.wait_event(comm_done)` and immediately drop the handle's tensor references.

Because `compute_stream` is now ordered strictly after `comm_done` in GPU execution order, any subsequent allocation on `compute_stream` that reuses those same caching-allocator blocks cannot execute on the GPU until `comm_stream` has finished reading and writing them. The caching allocator recycles the blocks across layers on the host immediately without polling GPU completion.

## Why it fits the hardware and the model

Deep MoE models such as Meta Muse Spark Open (62 layers, 816B parameters, TP=EP=8) run with tight VRAM headroom because the KV cache is sized to consume nearly all GPU memory left over after weights and CUDA graphs. On an 8x H200 SXM node running 16,384-token prefill chunks (~480–600 ms/chunk), an async overlap scheduler naturally enqueues an entire forward pass far ahead of GPU execution to hide Python and host-launch latency. With `62 layers x 2 microbatches` of multi-tens-of-megabyte all-gather and reduce-scatter buffers in flight on the CPU submission queue, even `20.7 GB` of free memory per rank is rapidly exhausted if cross-stream buffers cannot be recycled between layers on the host side.

## Results

Measured on an 8x H200 SXM NVLink node running SGLang v0.5.23 with two-microbatch prefill overlap (>=8,192-token chunks) on Meta Muse Spark Open (2026-11-13):

| Configuration | Free VRAM per rank | Allocator OOM retries | Observed prefill chunk latency |
|---|---:|---:|---|
| Single-stream CUDA-graph control | 20.7 GB | 0 | 481 ms (unhit baseline) |
| Two-microbatch overlap with `record_stream(comm_stream)` | 20.7 GB | 125 | Up to 2,132 ms on OOM-hit chunks (441 ms on an unhit chunk, -8.3%) |
| Two-microbatch overlap with handle release after `compute_stream.wait_event(comm_done)` | 20.7 GB | 0 | OOM retries eliminated cleanly; steady eager chunks ran 581–614 ms vs 576–607 ms graph control |

Dropping `record_stream` completely eliminated the 125 allocator retries and the 2,132 ms tail spikes. Separately, once allocator thrashing was removed, clean timing showed that SM-based NCCL two-microbatch overlap still ran 1.1% slower than single-stream graphs (`581–614 ms` vs `576–607 ms`) because persistent grouped MoE kernels and full-SM GEMMs starved NCCL's communication SMs—motivating zero-SM copy-engine symmetric-memory overlap instead.

## Tradeoffs and failure modes

- **Strict stream-order precondition.** Dropping `record_stream` is only memory-safe if every tensor freed on `compute_stream` is guaranteed to have its last `comm_stream` access ordered before `compute_stream.wait_event(comm_done)` *before* the last Python reference is dropped. If an exception path or early return drops the handle before `compute_stream.wait_event(comm_done)` is enqueued, `compute_stream` can overwrite an in-flight collective buffer and silently corrupt outputs. Wrap handle teardown so wait-before-release holds on every exit path, or fall back to synchronizing `comm_stream` on error.
- **No third-stream consumers.** If a third stream (other than `compute_stream`) could allocate from the same pool without waiting on `comm_done`, explicit `compute_stream` ordering is insufficient; either keep allocations confined to `compute_stream` or use dedicated preallocated persistent buffers / a separate stream-ordered memory pool.
- **Does not solve SM contention.** Eliminating allocator OOM thrashing exposes the true hardware overlap behavior of multi-stream collectives; on Hopper, overlapping NCCL SM kernels with 132-CTA persistent MoE kernels still fails to hide collective time unless communication moves off the SMs onto copy engines.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Sudhendra/open-kernel-challenge-2026](<https://github.com/Sudhendra/open-kernel-challenge-2026>)

## Related techniques

- [Split prefill into micro-batches on two streams to overlap compute with memory or communication](<../prefill-batching/two-stream-prefill-microbatch-overlap.md>)
- [Stream-ordered memory pool for per-prefill buffers](<../offload-memory/stream-ordered-pool-for-transient-buffers.md>)
- [Free dead weight copies and allocator holes before KV pool sizing](<../offload-memory/free-dead-weight-copies-to-grow-kv-pool.md>)
- [Copy-engine all-gather overlapped with per-shard GEMMs](<../multi-gpu/copy-engine-allgather-overlapped-with-shard-gemm.md>)
- [Early expert-input all-gather on a side communication stream](<../multi-gpu/early-allgather-on-comm-stream.md>)

<!-- END GENERATED REFERENCES -->
