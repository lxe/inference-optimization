---
id: sparse-indexer-reuse-across-draft-steps
name: Reuse sparse-attention indexer selections across MTP draft steps
category: attention-kernels
secondary_categories:
  - speculative
summary: "Keep the first sparse block selection during an MTP draft chain and append each newly drafted position. q4x uses this in its fixed-length stochastic graph."
hardware:
  - "RTX 3090 (sm_86)"
  - any CUDA GPU
hardware_features: []
model_features:
  - QSA sparse attention indexer (top-512 of 4-token pooled key blocks)
  - MTP head drafting multiple steps
models:
  - Qwen4-35B-A3B
bottleneck: latency/launch
related:
  - sparse-indexer-tensor-core-scoring
  - sparse-indexer-topk-selection
  - qwen-sparse-attention-qsa
  - sparse-attention-tensor-core-prefill
  - cuda-graph-draft-loop
  - cooperative-single-launch-draft-steps
projects:
  - project: q4x
    status: default
    date: 2026-12-11
    result: "Implemented in the fixed-length stochastic MTP graph. A five-step sparse chain skips four indexer searches. Separate acceptance and latency deltas were not measured."
  - project: q4x
    status: planned
    date: 2026-12-03
    result: unmeasured
lineage:
  origin: "vLLM's Qwen4-35B-A3B recipe, which enables index_share_for_mtp_iteration: true in the model
    config. Not original to the project's projects."
  credit:
    - vLLM project
  confidence: high
  source_urls:
    - https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B.md
---

## What it does

Qwen4's QSA layers pick, for each query, the top 512 pooled key blocks (4 tokens each) with a small 4-head MQA
indexer, then run attention only over those blocks. With MTP drafting several tokens per step, the draft positions
are consecutive and share almost all of their context, so their block selections overlap heavily. Index sharing
reuses the selection computed at the first draft iteration for the later iterations, skipping their indexer
scoring and top-k.

## How it works

The vLLM Qwen4 recipe enables `index_share_for_mtp_iteration`. In q4x, the first draft query scores
the pooled keys, selects up to 512 complete blocks of four positions and includes the unpooled tail.
Keep that expanded list and its count on the GPU. On each subsequent single-token draft step append
the current position and increment the count. Attention reads the updated list without repeating the
pooled-key scan and radix selection.

## Why it fits the hardware and the model

At long context the scan grows with the number of pooled keys. Appending a position has constant cost.
For context, Volta attributed 99 ms of a 294 ms prefill step at 40K to its DeepSeek indexer. In qfnx,
moving the scorer to tensor cores reduced indexer time from 0.65 to 0.07 ms. Those measurements show
why the cost is worth profiling, but neither measures draft selection reuse.

The q4x graph uses one attention mode for its whole chain. If the first and last steps straddle the
dense-to-sparse threshold it falls back to ordinary drafting.

## Results

The December 11 implementation skips four of five searches in an eligible five-token chain.
The available timing also includes changes to graph capture and draft head precision, so the benefit
of selection reuse alone is unknown.

## Tradeoffs and pitfalls

A new query can change scores for every old block. Reuse approximates the draft proposal, and the
target must select independently. Check tokens accepted per step against a fresh search at each depth.
Reserve room for all selected positions, the initial partial block and every append. With 512 blocks,
three tail positions and six additional steps, that is 2,057 positions for a single chain. Reset the
count for each new chain and leave the dense sentinel untouched.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Qwen/Qwen4-35B-A3B — vLLM serving recipe](<https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B.md>)

## Related techniques

- [Sparse-attention indexer scoring on tensor cores](<./sparse-indexer-tensor-core-scoring.md>)
- [GPU top-k selection for the sparse-attention indexer](<./sparse-indexer-topk-selection.md>)
- [Qwen Sparse Attention (QSA): pooled-key indexer plus split-KV attention over selected cells](<../model-specific/qwen-sparse-attention-qsa.md>)
- [Tensor-core prefill attention over indexer-selected sparse KV rows](<./sparse-attention-tensor-core-prefill.md>)
- [CUDA-graph the draft model / MTP draft loop](<../speculative/cuda-graph-draft-loop.md>)
- [Single cooperative launch for all draft steps with atomic cross-SM argmax](<../launch-fusion/cooperative-single-launch-draft-steps.md>)

<!-- END GENERATED REFERENCES -->
