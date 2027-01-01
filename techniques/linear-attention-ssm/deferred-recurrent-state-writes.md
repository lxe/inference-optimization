---
id: deferred-recurrent-state-writes
name: Defer recurrent state writes with a ring of rank-one updates
category: linear-attention-ssm
secondary_categories:
  - speculative
  - offload-memory
summary: >-
  When writing a recurrent matrix stalls the next kernel, log each token's key, correction
  and decay instead. Replay the log on state tiles in registers and write the matrix back
  only after several tokens. A draft check commits by advancing the log length.
hardware:
  - Radeon 8060S (gfx1151)
hardware_features:
  - shared memory bandwidth between recurrent and expert kernels
model_features:
  - Gated DeltaNet with FP32 recurrent state
  - routed experts after recurrence
models:
  - Qwen4-35B-A3B UD-Q4_K_XL
bottleneck: memory bandwidth
related:
  - replay-ssm-verify-rollback
  - gdn-decode-persistent-prefetch
  - shared-verify-rows-across-requests
projects:
  - project: hipengine
    status: default
    date: 2026-12-30
    result: >-
      Qwen4-35B batch runner on gfx1151, eight requests with different text: recorded steps
      fell from 44.24 to 41.79 ms. Logits and hidden rows matched bit for bit in 40 random
      draft checks and 40 ordinary steps.
lineage:
  origin: >-
    DeltaLog describes deferred state materialization. hipEngine credits gufo's GdnChainWords
    at 7906f0e for the scheme and implements its own kernels and rounding order.
  credit:
    - DeltaLog authors
    - gufo contributors
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2608.15533
    - https://github.com/shisa-ai/hipEngine/commit/806496ae6d
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/runtime/qwen4_exp_batch_updates.py
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/kernels/hip_gfx1100/linear_attn/qwen4_exp_gdn.hip
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-qwen4-noted-state-updates-p37Lo9BbFbCv.md
---

## What it does

Look for the cost of a large state write in the **next** bandwidth-bound kernel. On Qwen4,
the expert projection following a recurrent layer took longer than the same projection
after attention. Suppressing the state write in a diagnostic run almost closed the gap.

[ReplaySSM](<./replay-ssm-verify-rollback.md>) postpones writes until a verifier knows which
tokens to keep. Here the log survives across ordinary decode steps too. The kernel still reads
the full state each step. Between full writes it stores about 24 KB per token, layer and
request instead of 2 MB.

## How it works

1. Keep a base matrix and a ring of updates per layer and request. Store the key `k`, decay
   `d` and **computed correction** `u`. Replaying `u` avoids recomputing the projection of the
   old state that produced it.
2. Load a state tile into registers. Apply committed records oldest first, preserving the
   [kernel's rounding order](https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/kernels/hip_gfx1100/linear_attn/qwen4_exp_gdn.hip):
   `S[i,j] = fma(u[j], k[i], S[i,j] * d)`. Once the log reaches its threshold, store this tile
   **before** applying any new, unverified rows. Retire the folded records.
3. Append new records beyond the committed prefix. Advance the count by the number of rows
   kept for that request. The next pass can overwrite rejected records without undoing them.

## Results

In the [eight-request trace](https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-qwen4-noted-state-updates-p37Lo9BbFbCv.md)
on gfx1151, the Q4_K gate/up projection took 393 µs after recurrence and 313 µs after attention.
Without state writes it took 299 and 296 µs. With the ring, a complete recorded step fell
from 44.24 to 41.79 ms, close to the no-write diagnostic at 41.35 ms.

## Tradeoffs and pitfalls

- Reserve room for pending updates plus the longest speculative chain. If the next pass
  would overwrite a record another wave still needs, fold pending updates into the base first.
- A snapshot needs the pending records or an up-to-date matrix. Clear the ring when replacing
  a slot's state. Test rejection, wraparound and slot reuse against a kernel that writes every step.
- Longer logs save writes but repeat more arithmetic. hipEngine folds at eight pending rows;
  waiting for 24 increased the measured eight-request step from 41.9 to 42.5 ms.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [DeltaLog: Deferred Materialization of Recurrent States for Linear Attention Decoding](<https://arxiv.org/abs/2608.15533>)
- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/commit/806496ae6d>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/runtime/qwen4_exp_batch_updates.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/kernels/hip_gfx1100/linear_attn/qwen4_exp_gdn.hip>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-qwen4-noted-state-updates-p37Lo9BbFbCv.md>)

## Related techniques

- [ReplaySSM: read-only recurrent state during verify, replay accepted tokens](<./replay-ssm-verify-rollback.md>)
- [Persistent prefetching GDN decode kernel](<./gdn-decode-persistent-prefetch.md>)
- [Allocating one draft check across several requests](<../speculative/shared-verify-rows-across-requests.md>)

<!-- END GENERATED REFERENCES -->
