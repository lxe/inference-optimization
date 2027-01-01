---
id: dflash-greedy-verify-tap-handoff
name: Device-side greedy verification and staged target-tap handoff for DFlash2
category: speculative
secondary_categories:
  - launch-fusion
  - serving-system
summary: In a DFlash2 speculative loop, compute greedy verify argmax on device and copy back only
  token picks, stage the target's tapped hidden features directly into the drafter's bounded
  injection buffer, and inject only the committed prefix (pending root plus accepted proposals).
  On W7900 Muse Glimmer 1.5 the verify/injection staging chain raised median throughput from
  74.94 to 76.30 transitions/s with matching greedy IDs and tap bytes.
hardware:
  - Radeon 8060S (gfx1151)
  - Radeon Pro W7900 (gfx1100, 48 GB)
hardware_features:
  - HIP graph verify with device-side argmax
  - device-to-device tap concatenation
  - bounded drafter injection buffer
  - small D2H token-pick readback
model_features:
  - DFlash2 five-layer drafter tapping selected target layers
  - greedy verification of 1-16 rows
  - target-tap KV injection into a sliding-window draft cache
  - pending-root correction and bonus token handling
  - request-local prompt lookup fallback
models:
  - Qwen3.8-27B Q4_K_M + z-lab DFlash2
  - Muse Glimmer 1.5 30B (UD-Q4_K_XL) + DFlash2 assistant
  - Qwen4-35B-A3B (provider comparison)
bottleneck: latency/launch
related:
  - target-aligned-chunked-drafter-prefill
  - reusable-target-verify-graph-device-accept-commit
  - on-device-single-graph-spec-accept
  - overlapped-side-stream-dflash-context-commit
  - dflash-block-diffusion-drafter
  - greedy-accept-sync-elimination
  - prompt-lookup-ngram-drafting
  - compacted-sliding-window-draft-kv-logical-start
projects:
  - project: hipengine
    status: default
    date: 2026-12-20
    result: "W7900 gfx1100 Muse Glimmer 1.5 UD-Q4_K_XL + DFlash2, five prompts x 96 greedy tokens, three alternating runs: verify/injection staging chain median 74.94 -> 75.72 -> 76.20 -> 76.30 transitions/s; greedy IDs and tap bytes matched; live DFlash2 and replay tests passed (13 passed, one gfx1151 skip)"
  - project: hipengine
    status: default
    date: 2026-12-23
    result: >-
      Qwen3.8 on gfx1151: moving tap projection and draft KV append to the device cut
      append from 57 to 3.0 ms/cycle. A separate tap-decode comparison (three prompts,
      48 tokens) improved from 19.12 to 25.00 tok/s.
lineage:
  origin: Built in hipEngine's Muse Glimmer 1.5 DFlash2 provider to keep verification results and target tap handoff on device. The target verify graph computes greedy argmax in place, concatenates tap layers into the drafter's bounded injection buffer, and injects only the committed prefix; only verified proposals and the pending root are copied into bounded draft storage.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/commit/ef177e7f2a
    - https://github.com/shisa-ai/hipEngine/commit/c8eceb0c81
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/generation/muse_glimmer_dflash.py
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/docs/campaigns/GFX1100-GLIMMER-CITRI.md
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-glimmer-draft-kv-both-N0g8PTgShkpx.md
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-glimmer-draft-kv-batch-DynQ5eTL2Ciy.md
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/runtime/muse_glimmer.py
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/generation/muse_glimmer_dflash.py
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/runtime/muse_glimmer_dflash.py
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/tests/test_live_muse_glimmer_dflash2.py
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/benchmarks/EXPERIMENTS.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-22-dflash2-qwen38-provider-eNlqSlX3tiQE.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-gfx1100-default-drafter-In107R8E7ORx.md
---

## What it does

A DFlash2 verify step returns two things: target logits for the verified rows, and tapped hidden
features from several target layers that the drafter consumes as context. Copying the full
`[rows, vocab]` logits tensor back to the host just to take a greedy argmax, transposing and copying
the taps, then injecting all verified rows into the drafter wastes host bandwidth and can inject
rejected rows. The same loop also has to reserve room for the correction or bonus token that follows
verification and handle a pending root from the previous cycle.

This technique keeps the greedy decision and the tap handoff on device: the verify graph computes
argmax into a device buffer and copies back only token picks, the taps are concatenated directly
into the drafter's bounded injection buffer, and the drafter injects only the contiguous committed
prefix (`root_rows + accepted`). Prompt lookup is checked before drafting, with a complete-proposal
requirement and fallback to DFlash.

## How it works

- **Greedy argmax on device.** In the graph path, after the LM head writes FP32 logits,
  `argmax_f32_rows_i32` computes one pick per row into a device result buffer; the host copies back
  only the `rows` int32 picks instead of the full logits matrix. The eager path takes the same picks
  with `np.argmax`. The verifier exposes `verify_greedy_with_taps` for this path and keeps the
  logits-returning `verify_with_taps` for callers that need distributions.
- **Staged target-tap handoff.** For 1-5 tap layers, the verify graph runs `dspine_concat_taps` to
  write the tapped hidden features directly into the drafter's bounded injection scratch
  (`tap_destination`). The drafter then calls `inject_staged(kept, length)`, which projects from that
  device buffer without a host tap copy or transpose. If no tap destination is supplied, the older
  host-tap path still returns a host array.
- **Inject only the committed prefix.** The pending root from the previous cycle plus accepted draft
  rows form a contiguous prefix; the next root is not part of it and rejected rows are not either.
  The provider sets `kept = root_rows + accepted` and injects exactly that prefix. Rejected rows can
  still sit in the target's verify KV until `truncate`, but they never enter the drafter's context.
- **Reserve room for correction and bonus.** The loop reserves one slot for the correction or bonus
  token: `room = max_context - length - root_rows`, and drafts
  `n_draft = min(depth_controller.begin_cycle(), room - 1)`. If `room == 1`, it verifies the pending
  root alone, injects its tap, appends the pick and stops instead of drafting a block that cannot be
  verified.
- **Lookup before DFlash.** Once the generated answer reaches the lookup minimum, the provider asks
  the request-local lookup for a proposal from committed tokens only. It accepts the lookup draft
  only when a complete proposal is returned; otherwise it runs the DFlash block draft. Lookup
  accepted counts are tracked separately in the cycle counters.
- **Batch projections across draft layers.** Glimmer's five layers consume the same normalized
  features. Project all ten K/V matrices together, write V into the reserved cache rows, then
  normalize and rotate K in a second launch. After a cache slide, address the cache by physical
  row but the rotary table by absolute position.

## Why it fits the hardware and the model

On W7900 at batch 1, the target verify pass is the dominant GPU work and the host-side glue between
verify, acceptance, and the next draft is visible because the DFlash2 drafter is small. The full
logits readback is one of the largest remaining D2H transfers per cycle, while greedy decoding needs
only one int32 per row. Similarly, the tapped features are already on device and the drafter's
projection reads them on device; staging them directly avoids a D2H/D2H transpose plus H2D upload.

The pending-root and room-reservation rules make the staging safe at the context boundary: the root
from the previous cycle is verified as row 0, and a full draft is never launched if it would leave no
slot for the correction or bonus. Injecting only the committed prefix preserves the drafter's
absolute position contract and keeps the bounded draft KV consistent with the target's accepted
history.

## Results

**Muse Glimmer handoff, W7900.**

W7900 (`gfx1100`), Muse Glimmer 1.5 UD-Q4_K_XL with DFlash2 assistant, five prompts x 96 greedy
tokens, three alternating runs per arm:

| Stage in the measured verify/injection chain | Median transitions/s |
|---|---:|
| 1 | 74.94 |
| 2 | 75.72 |
| 3 | 76.20 |
| 4 | 76.30 |

Greedy token IDs and tap bytes matched the logits path. Adding [committed-token lookup](<./prompt-lookup-ngram-drafting.md>)
raised the median to 78.81 transitions/s. Only sequence and tool prompts used lookup.
All 100 runs including warmups and intermediates matched greedy. The live DFlash2 and
replay tests passed (13 passed, one `gfx1151` skip).

[Batching K/V alone](https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-glimmer-draft-kv-batch-DynQ5eTL2Ciy.md)
cut projection through rotation from 186.5 to 69.3 µs in a trace, but the generation gain
fell below the 0.30% threshold. [Combining it with a BF16 candidate scan](https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-glimmer-draft-kv-both-N0g8PTgShkpx.md)
cut wall time from 43.977 to 43.803 s with all 42 outputs and 1,179 rounds unchanged.

### Provider comparisons, not isolated tap timings

**Qwen3.8 provider comparison, gfx1151.** Ten prompts × 128 tokens, three rotating repeats:
AR 12.35, MTP K3 27.93, DFlash2 30.61 tok/s. DFlash2/MTP by category: code 39.51/30.03,
mixed 43.88/32.16, Japanese 23.31/24.21, English 21.26/24.98. This includes BF16 tap
decoding and eight-row graph verification, so the provider difference cannot be attributed
to append alone. See [draft quantization](<../quant-weights/quantized-draft-model.md>) and
[prefix state](<../kv-cache/speculative-state-in-prefix-cache.md>) for separate changes.

**Provider choice is workload-specific.** On W7900, replacing Qwen4's MTP head with
DFlash2 changed release medians from 142.7 to 137.6 tok/s on UD-Q4_K_XL and from
142.7 to 143.9 on UD-IQ3_XXS. hipEngine kept the head as default. This tests a different
model and provider choice, not the tap implementation.

**Check the serving route separately.** On gfx1151 the [Muse Glimmer server](https://github.com/shisa-ai/hipEngine/commit/ef177e7f2a)
recognized a sidecar loaded automatically as well as one named explicitly. For
one greedy text request at a time (200 outputs), enabling the available drafter moved
code from 12.7 to 28.2 tok/s, prose from 12.9 to 18.2 and a tool call from 11.2 to 22.4,
with matching text. These compare provider admission, not tap-copy kernels. Image
requests were excluded. The change was not measured on gfx1100.

## Tradeoffs and pitfalls

- **Greedy-only readback.** Copying only argmax picks is valid for greedy verification; sampled
  verification needs the logits or sampled probabilities.
- **Test the last sampled token.** A [27B check without drafts](https://github.com/shisa-ai/hipEngine/commit/c8eceb0c81)
  bypassed the multirow graph. The eager verifier still had to return device logits for
  sampling. A two-token answer exercises this case.
- **Tap staging needs a bounded destination.** Direct tap concatenation is used for 1-5 tap layers;
  other configurations fall back to host taps. Keep the destination sized for the maximum verify
  rows and tap count.
- **Do not inject uncommitted rows.** The drafter must see only the pending root plus accepted
  drafts; injecting all verify rows lets rejected proposals leak into the next draft. Truncate the
  target session to the accepted length before the next cycle.
- **Reserve the correction/bonus slot.** A draft that fills the remaining context leaves no room to
  verify its bonus or correction; handle `room == 1` explicitly and stop cleanly.
- **Limit cache reuse.** Exact verification can retain returned tokens but no rows beyond
  EOS or the output limit. Glimmer's INT8 verifier retains at most the prompt, so it can
  skip the final draft cache update when no later draft will consume it. See the
  [sliding-window truncation rules](<../kv-cache/compacted-sliding-window-draft-kv-logical-start.md>).
- **Lookup is opportunistic.** Require a complete lookup proposal before replacing the DFlash draft,
  and keep the lookup request-local; a partial or cross-request proposal can displace a good draft.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/commit/ef177e7f2a>), [Citation 2](<https://github.com/shisa-ai/hipEngine/commit/c8eceb0c81>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/generation/muse_glimmer_dflash.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/docs/campaigns/GFX1100-GLIMMER-CITRI.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-glimmer-draft-kv-both-N0g8PTgShkpx.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-glimmer-draft-kv-batch-DynQ5eTL2Ciy.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine>), [Citation 8](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/runtime/muse_glimmer.py>), [Citation 9](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/generation/muse_glimmer_dflash.py>), [Citation 10](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/runtime/muse_glimmer_dflash.py>), [Citation 11](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/tests/test_live_muse_glimmer_dflash2.py>), [Citation 12](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/benchmarks/EXPERIMENTS.md>), [Citation 13](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-22-dflash2-qwen38-provider-eNlqSlX3tiQE.md>), [Citation 14](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-gfx1100-default-drafter-In107R8E7ORx.md>)

## Related techniques

- [Match drafter prompt appends to target prefill chunks](<./target-aligned-chunked-drafter-prefill.md>)
- [Reusable target-verification graph with device-side accept and selected-state commit](<./reusable-target-verify-graph-device-accept-commit.md>)
- [Single-CUDA-graph full speculative step with on-device lossless rejection sampling and KV injection](<./on-device-single-graph-spec-accept.md>)
- [Overlapped side-stream DFlash-2 context commit inside the M=16 verify CUDA graph](<./overlapped-side-stream-dflash-context-commit.md>)
- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [Remove per-step host sync and broadcast of greedy accept results](<./greedy-accept-sync-elimination.md>)
- [Prompt-lookup (n-gram) speculative drafting](<./prompt-lookup-ngram-drafting.md>)
- [Bounded sliding-window draft KV compacted in place with a logical absolute start](<../kv-cache/compacted-sliding-window-draft-kv-logical-start.md>)

<!-- END GENERATED REFERENCES -->
