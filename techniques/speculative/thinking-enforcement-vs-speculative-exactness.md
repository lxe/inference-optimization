---
id: thinking-enforcement-vs-speculative-exactness
name: Greedy speculative decoding with optional reasoning limits
category: speculative
secondary_categories:
  - serving-system
  - sampling
summary: "A verifier that compares raw argmax tokens cannot enforce a sampler that biases or forces
  a reasoning delimiter. Keep optional hints in the prompt and route hard limits to a decoder that
  enforces them."
hardware:
  - AMD Radeon 8060S / Strix Halo (gfx1151)
hardware_features:
  - raw-argmax MTP proposer/verifier
  - blocking and SSE HTTP serving
  - request coalescing and batching
model_features:
  - Qwen4Exp / Qwen3.8-Flash-Next with reasoning budget and MTP sidecar
  - prompt-hint-only and hard thinking policies
models:
  - Qwen4-35B-A3B
  - Qwen3.8-27B
  - Qwen4Exp / Qwen3.8-Flash-Next (UD-Q4_K_XL)
bottleneck: quality
related:
  - exact-speculative-rejection-sampling
  - reasoning-effort-mapping-and-prompt-parity
  - capability-vs-evidence-speculative-admission
  - width-aware-adaptive-mtp-policy
  - batched-resident-mtp-paged-state
  - gate-arm-distinctness-and-route-engagement
projects:
  - project: hipengine
    status: default
    date: 2026-10-17
    result: "Qwen4 on gfx1151, production BF16 KV, depth 3: all 29 HTTP cases passed. With hard
      limits, all seven AR and fallback pairs matched token IDs and all 14 blocking and streaming
      pairs agreed."
  - project: hipengine
    status: default
    date: 2026-10-17
    result: "The explicit MTP batcher had relaxed hard limits. Preserving the request policy
      restored the forced close and reasoning-token accounting."
  - project: hipengine
    status: default
    date: 2026-12-22
    result: >-
      gfx1151 Flash-Next: a greedy request exhausted 8,192 tokens on reasoning and
      returned no answer in 311 s. With a verifier enforcing the cap, reasoning closed
      at 4,096 and the request answered in 172 s. No consistent below-cap speedup.
lineage:
  origin: "Built in hipEngine after raw-argmax MTP was found inexact under host-sampler thinking
    controls and an explicit-MTP batcher relaxed hard policy during queueing."
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/commit/7e46c554fd
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/results/2026-12-22-gfx1151-mtp-thinking-policy.json
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/API.md
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/scripts/qwen4exp_thinking_http_gate.py
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/server/api.py
---

## What it does

A greedy verifier that takes the highest raw logit can disagree with a sampler that
suppresses EOS, biases the end of reasoning or forces a closing sequence. For a hard
budget, the verifier must apply the same controls before choosing a token. Otherwise
use a compatible sampling or autoregressive path, or return a capability error.
A prompt hint leaves the logits alone and cannot enforce a cap.

## How it works

- **Separate prompt hint from host enforcement.** `hint` keeps reasoning hints in the rendered
  prompt and relaxes host-sampler controls; responses that realize MTP report `thinking_policy`
  and `thinking_controls="prompt_hint_only"`. `hard` keeps the budget as a hard blocker for
  raw-argmax MTP: automatic selection may choose AR, while an explicit MTP request returns a named
  capability error such as `unsupported_sampling_k0` / `thinking_budget`.
- **Check the loaded verifier.** The [automatic policy](https://github.com/shisa-ai/hipEngine/commit/7e46c554fd)
  selects hard enforcement when the provider verifies `thinking_budget`, and a prompt
  hint otherwise. A greedy budget-only request can use `processed_argmax`: apply the
  control before selecting each target token. Explicit policies still take precedence.
- **Apply controls per row in sampled MTP.** Track each row's reasoning phase, EOS
  suppression and soft-close bias. Queue the closing sequence in the cycle that
  reaches that row's cap.
- **Make policy request-owned.** Carry `mtp_thinking_policy` from HTTP resolution through queued
  generation, submit/stream methods and batch execution. Include it in the coalescing key so a
  hard request and a hint request cannot inherit each other's policy.
- **Expose the active policy.** Report the server policy in the capabilities manifest as
  `sampling.speculative_mtp.thinking_policy`, and allow per-request override with
  `"speculative_mtp": {"enabled": true, "thinking": "hint" | "hard"}`.
- **Check the close position.** A response can contain reasoning and match the schema
  even when the cap was ignored. Check the reasoning count, the transition to the
  answer phase and whether the model produced any answer tokens.

## Why it fits the hardware and the model

Qwen4Exp / Qwen3.8-Flash-Next serves with an MTP sidecar and a reasoning budget; the raw-argmax
MTP route is fast and token-exact for greedy decoding, but its correctness depends on target
argmax. On gfx1151, the live HTTP qualification exercised blocking and SSE requests across zero,
small, max-only, reserve-only, custom-close and JSON budgets with `opt_in` + `hard`. The explicit
MTP batcher's silent relaxation showed why the policy must be attached to the request rather than
inferred at execution time: generic and explicit MTP paths could otherwise produce different
reasoning lengths and counters for the same request.

## Results

In the December 22 test, Flash-Next used all 8,192 tokens for reasoning and returned
no answer in 311 s. Enforcing the cap at 4,096 let it answer in 172 s. The two requests
generated different amounts of text. Below the cap, the same tokens and drafts were
accepted at unchanged throughput. Qwen3.8-27B
with host enforcement instead lost 16–36% under hard limits, so its automatic choice
remained a hint. The earlier HTTP checks below exercised a raw-argmax verifier.

| Check | Result |
| --- | --- |
| Live HTTP qualification, gfx1151, Unsloth UD-Q4_K_XL, Q8_0 MTP sidecar, production, BF16 KV, 8,192 context, one slot, B3, `opt_in` + `hard` | 29/29 HTTP cases passed; seven configurations each ran blocking/SSE x AR/hard-MTP-request plus hint override; all seven AR/fallback ID pairs matched; all 14 blocking/SSE pairs matched reasoning text, content, finish details and usage; JSON parsed to requested object |
| Cap behavior | cap 4 produced four reasoning IDs, close ID, visible answer and EOS; metadata counted five reasoning tokens including close; zero cap emitted close first; multi-token close suffixes fully consumed |
| Hard-policy MTP | reported `unsupported_sampling_k0` / `thinking_budget`, used no speculative tokens and executed the corrected AR path; explicit `hint` reported real MTP with nonzero proposal counts and `prompt_hint_only` |
| Batcher fix | explicit-MTP hard controls were relaxed unconditionally; fix added request-owned policy to queue/submit/stream/batch and coalescing key; 8 hard cases RED, 750 affected tests passed, default suite 8,970 passed with 24 skips |

## Tradeoffs and pitfalls

- **Do not infer thinking policy at execution time.** The same request must carry its policy
  through queueing and coalescing; otherwise a generic batcher can relax a hard request or a hard
  request can contaminate a hint batch.
- **Hard policy is not a raw-MTP feature.** Keep the budget as a blocker for raw-argmax MTP and
  use a capable processed verifier, sampled MTP or AR, or return a named capability
  error; never silently relax it.
- **Check close tokens and counters.** A weak verifier that only checks reasoning presence can
  miss an omitted close or wrong reasoning-token count; derive close IDs from the tokenizer and
  assert cap plus delimiter accounting.
- **This is functional qualification, not quality/speed promotion.** The live run proves routing
  and control behavior; it does not establish a numerical or throughput win.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/commit/7e46c554fd>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/results/2026-12-22-gfx1151-mtp-thinking-policy.json>), [Citation 3](<https://github.com/shisa-ai/hipEngine>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/API.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/scripts/qwen4exp_thinking_http_gate.py>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/server/api.py>)

## Related techniques

- [Exact speculative sampling (min(1,p/q) accept, residual resample)](<../sampling/exact-speculative-rejection-sampling.md>)
- [Reasoning-effort / thinking-budget control with reference-encoder prompt parity](<../serving-system/reasoning-effort-mapping-and-prompt-parity.md>)
- [Separate speculative decoding support from automatic selection](<../serving-system/capability-vs-evidence-speculative-admission.md>)
- [Width-aware adaptive MTP depth policy with batch synchronization and sticky AR fallback](<./width-aware-adaptive-mtp-policy.md>)
- [Batched resident MTP with paged KV, per-slot draft state, and hidden+MTP-KV prefix checkpoints](<./batched-resident-mtp-paged-state.md>)
- [Verify that benchmark variants run distinct code paths](<../methodology/gate-arm-distinctness-and-route-engagement.md>)

<!-- END GENERATED REFERENCES -->
