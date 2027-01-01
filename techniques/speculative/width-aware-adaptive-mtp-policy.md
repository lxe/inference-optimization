---
id: width-aware-adaptive-mtp-policy
name: Width-aware adaptive MTP depth policy with batch synchronization and sticky AR fallback
category: speculative
secondary_categories:
  - serving-system
summary: >-
  Set draft depth from acceptance and the free rows in a verification pass. As concurrency
  grows, shorten drafts or switch to plain decoding before an extra pass costs more than
  the accepted tokens save.
hardware:
  - Radeon Pro W7900 (gfx1100)
  - AMD Radeon 8060S / Strix Halo (gfx1151, 120 GiB unified memory)
hardware_features:
  - resident multi-slot batch runner with per-slot MTP state
  - paged KV cache with shared prefixes
  - device-side greedy argmax and batched draft/verify
model_features:
  - NemoChonk hybrid GDP linear-attention and sparse-MQA MoE decoder
  - checkpoint MTP head depth 3
  - batched AR and speculative rows sharing weight passes
  - mixed-acceptance resident batches at widths 1-8
models:
  - Qwen3.8-27B Q4_K_M
  - Qwen3.6-35B-A3B UD-Q4_K_M (single-slot comparison)
  - NemoChonk Flash 422B-A24B
  - NemoChonk Nano 95B-A7B (Mistral Large 5)
bottleneck: latency/launch
related:
  - confidence-early-stop-drafting
  - speculation-on-off-governor
  - verify-window-by-batch-size
  - cost-model-per-step-draft-length
  - native-mtp-chained-self-speculation
  - cuda-graph-draft-loop
  - greedy-accept-sync-elimination
  - budget-aware-multirequest-prefill-batching
  - shared-verify-rows-across-requests
projects:
  - project: hipengine
    status: default
    date: 2026-12-19
    result: "gfx1151 NemoChonk W8/FP8 default, single-request 24-token greedy bench at default 8192 context: adaptive MTP 0.8243 -> 0.7789 s (29.12 -> 30.81 tok/s), token-identical to AR; fixed depths 1/2/3 0.7814/0.8267/0.8865 s"
  - project: hipengine
    status: default
    date: 2026-12-19
    result: "gfx1151 NemoChonk serving evidence, context 4096, 64-token prompts, 32 decode tokens, capacity 8: all-accepted widths 1-8 1.10-1.71x AR; distinct widths 3/4/8 1.04/1.00/1.00x AR and widths 5-7 0.89-0.92x; paired same-process A/B distinct width 3/4/8 52.1 -> 55.9, 60.7 -> 61.9, 68.6 -> 70.4 tok/s"
  - project: hipengine
    status: default
    date: 2026-12-19
    result: "sticky target-only AR fallback for widths 4-7 after two depth-1 cycles below 90% acceptance: distinct widths 4/5/6/7 MTP/AR ratio 0.938/0.917/0.916/0.891 -> 0.967/0.972/0.967/0.957 and aggregate 62.5/59.4/63.1/64.3 -> 64.5/62.9/66.7/69.2 tok/s; all-accepted widths 4-7 1.185/1.124/1.138/1.038 preserved; AR/MTP token IDs match at every width"
  - project: hipengine
    status: default
    date: 2026-12-25
    result: >-
      Qwen3.8 Q4_K_M gfx1151, automatic
      width 2-4 at capacity 4: 2 rows 14.4 -> 19.2, 3 17.5 -> 19.5, 4 19.1 -> 22.5 tok/s,
      lone unchanged. 24 distinct prompts with 64-token replies.
  - project: hipengine
    status: default
    date: 2026-12-26
    result: >-
      W7900 NemoChonk Nano with spilled expert banks, three alternating runs:
      AR 17.02, depth 3 16.81, depth 1 14.35 ms/committed token. Held-out prompts
      17.20/16.89/14.27. Explicit depth overrides remain available.
  - project: hipengine
    status: opt-in
    date: 2026-12-29
    result: >-
      gfx1151 Qwen3.6 one-slot MoE MTP: shared NextN adapter plus bulk verify attention
      below 1,024 positions. After a cached 60,000-token prompt, 128 outputs took 3.4 s
      instead of 15.9 s but plain decode took 2.9 s. Single runs, still explicit-only.
  - project: hipengine
    status: default
    date: 2026-12-30
    result: >-
      Radeon 8060S NemoChonk: a lone request chooses its depth from draft probability,
      24.99 -> 26.32 tok/s on Flash and 59.74 -> 62.77 on Nano against fixed depth three.
lineage:
  origin: "Built in hipEngine for NemoChonk after the earlier depth-3/depth-1 hysteresis controller took up to eight cycles to downshift and let resident rows start solo cycles as soon as one row's pending queue emptied; the policy and fallback were tuned from resident serving evidence on gfx1151."
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-nemochonk-concurrent-lKJyGaJPG6HK.md
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/generation/nemochonk.py
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/docs/MTP-SERVING.md
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-nemochonk-one-shared-check-uz7RxMBoSZA7.md
    - https://github.com/shisa-ai/hipEngine/commit/f9189fa8fb
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-29-gfx1151-moe-one-slot-mtp-n7t7Gk1nOR9E.md
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/generation/nemochonk.py
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/tests/test_unit_nemochonk.py
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/tests/test_gpu_nemochonk.py
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-28-gfx1151-mtp-capacity-limit-bRFcW8OruXsx.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-nemochonk-spill-depth-dMI2wJaQP2ov.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-29-nemochonk-adaptive-depth-Cx514deUrCOY.md
    - https://github.com/shisa-ai/hipEngine/commit/958e1f4e61
    - https://github.com/shisa-ai/hipEngine/commit/76e8266f1a
    - https://github.com/shisa-ai/hipEngine/commit/1421c54c23
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-nemochonk-draft-probability-WZ4PjTwUvRZZ.md
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-nemochonk-two-unasked-drafts-served-HZMG3ujCARsq.md
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-nemochonk-unasked-drafts-w8Jd5TnGq3Ra.md
---

## What it does

As more requests share a batch, ordinary decoding already spreads weight reads over more
tokens. Extra draft rows must earn back their cost at that batch width.

A common depth keeps rows together but can force another weight pass. Three requests with
three drafts each need twelve rows including their roots. NemoChonk Nano's eight-row verifier
instead reserves the three roots and [shares the remaining rows](<./shared-verify-rows-across-requests.md>)
according to predicted acceptance.

## How it works

Count occupied slots to decide [whether automatic drafting should pause](<./batched-resident-mtp-paged-state.md>).
Count only the requests actually drafting to set depth. In [NemoChonk](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/generation/nemochonk.py),
when every head reports confidence, the shared check can give requests different
numbers of rows. Otherwise, three or more adaptive drafters share depth one for
that check. A pinned depth disables this shortcut.

The earlier fixed-width controller used these rules when all requests had to draft at the same depth:

- **Per-row acceptance controller.** Each row starts at the checkpoint depth (3 for NemoChonk). The controller averages accepted drafts over a three-cycle window at widths 1-2 and a one-cycle window at width 3 and above. `_threshold` sets `base = 0.68 if max_depth >= 3 else 0.60`, then width 2 = `base + 0.02`, width 3 = `base + 0.22`, width >=4 = 1.0; for a depth-3 head that is 0.68/0.70/0.90/1.0, and for a shallower head 0.60/0.62/0.82/1.0. A rate below the threshold selects depth 1; a rate at or above it selects the checkpoint depth. A downshift at width 3 or above locks the row at depth 1 so it does not oscillate back.
- **One group depth for the resident batch.** The runner takes the minimum depth across active speculative rows so every row shares the same draft and verify shape. If all active rows are adaptive and there are eight of them, the group depth is forced to 1: at full capacity depth 1 already amortizes the weight passes and matches or beats depth 3 even with perfect acceptance.
- **Explicit candidate budgets on NemoChonk.** With adaptation disabled, `_mtp_depth_controller` clamps an explicit candidate budget to `max(1, min(mtp.depth, explicit))` and sets `adaptive=False`; it does not raise or enforce a search-bounds range. The separate DFlash `AdaptiveDepthController` fixed-budget behavior lives in [dflash-fixed-budget-outside-adaptive-range](<./dflash-fixed-budget-outside-adaptive-range.md>).
- **Drain pending tokens together.** Wait for every row to emit its verified tokens before
  starting another shared cycle. Otherwise a row that accepted fewer drafts runs alone.
- **Stop when even depth one loses.** At widths 4–7, if a row's last two depth-one cycles
  averaged below 90% acceptance, the entire batch switched to plain decode. Staying there
  avoided rebuilding draft state after a gap.

## Results

- **Batch width.** [Qwen3.8 at capacity four](https://github.com/shisa-ai/hipEngine/commit/958e1f4e61)
  allowed two to four automatic greedy requests to share a cycle. Groups containing a long
  prompt were about even. A lone request did not change.
- **Proposal depth.** For [one greedy Qwen3.8 request](https://github.com/shisa-ai/hipEngine/commit/76e8266f1a),
  the controller extended three drafts by two when chain probability reached 0.6.
  Throughput rose from 27.92 to 29.18 tok/s on ten prompts and 27.42 to 28.19 on
  eight held-out prompts. English prose lost 4%. On NemoChonk Flash, fixed depth
  three beat this acceptance-based controller on four prompts (11.72 vs 10.99 tok/s). On
  two others, the controller won one (12.83 vs 12.33) and lost one (12.29 vs 12.45). Nano
  with spilled banks ran fastest at fixed depth one.
- **Use draft probability for a single request.** The [replacement rule](https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-nemochonk-draft-probability-WZ4PjTwUvRZZ.md)
  keeps drafting while the product of the draft head's probabilities is at least 0.5, up to
  five drafts. It beat fixed depth three on both models: Flash 24.99 → 26.32 tok/s (12
  prompts × 256 tokens) and Nano 59.74 → 62.77 (six × 128). See
  [confidence-early-stop-drafting](<./confidence-early-stop-drafting.md>). Explicit depths bypass this rule. For concurrent
  requests, allocate rows across the group.
- **Verifier capacity.** [Bounding verification by session capacity](https://github.com/shisa-ai/hipEngine/commit/1421c54c23)
  removed a 65,544-position cutoff on gfx1151. Dense Qwen3.8 took 55.4 → 35.4 s at
  65,400+320 tokens and 25.4 → 12.8 s at 66,000+128 (one run each). Explicit MoE MTP at
  66,000+128 completed 57 cycles where verification had previously failed.

NemoChonk on gfx1151, W8/FP8 default, real checkpoint. Single-request bench with 24 greedy tokens, three repeats, default 8192 context:

| Path | Time (24 tokens) | Rate |
| --- | ---: | ---: |
| Autoregressive | 0.8811 s | 27.24 tok/s |
| Fixed MTP depth 1 | 0.7814 s | 30.71 tok/s |
| Fixed MTP depth 2 | 0.8267 s | 29.03 tok/s |
| Fixed MTP depth 3 | 0.8865 s | 27.07 tok/s |
| Adaptive MTP | 0.7789 s | 30.81 tok/s |

All paths were token-identical to AR. Adaptive MTP improved from 0.8243 s (29.12 tok/s) before the policy rework and matched fixed depth 1 on this prompt while retaining depth 3 for high-acceptance prompts.

Resident serving evidence at context 4096, capacity 8, 64-token prompts and 32 decode tokens (`nemochonk_mtp_serving_evidence`):

| Scenario | Widths | Adaptive MTP / AR |
| --- | --- | --- |
| All drafts accepted | 1-8 | 1.10-1.71x AR |
| Distinct prompts | 3 / 4 / 5 / 6 / 7 / 8 | 1.04 / 1.00 / 0.91 / 0.92 / 0.89 / 1.00x AR |

At width 8 with distinct prompts, adaptive MTP measured 73.7 tok/s against 73.6 tok/s AR at 94.0% acceptance; the earlier artifact measured 60.0 against 74.5 tok/s at 84.0%. A paired same-process A/B against the old controller with synchronization measured distinct-prompt width 3 52.1 -> 55.9 tok/s, width 4 60.7 -> 61.9 tok/s and width 8 68.6 -> 70.4 tok/s.

With the sticky AR fallback, distinct-prompt widths 4-7 improved while all-accepted results were preserved:

| Distinct width | MTP/AR before | MTP/AR after | Aggregate before -> after |
| ---: | ---: | ---: | ---: |
| 4 | 0.938 | 0.967 | 62.5 -> 64.5 tok/s |
| 5 | 0.917 | 0.972 | 59.4 -> 62.9 tok/s |
| 6 | 0.916 | 0.967 | 63.1 -> 66.7 tok/s |
| 7 | 0.891 | 0.957 | 64.3 -> 69.2 tok/s |

All-accepted widths 4-7 stayed at 1.185 / 1.124 / 1.138 / 1.038x AR, and AR/MTP token IDs matched at every width. The policy change passed 122 NemoChonk unit, parity and GPU tests; the fallback change passed 117.

## Tradeoffs and pitfalls

- **Retest admission after changing the verifier.** An earlier direct test at three requests
  favored plain decoding on Nano (103.0 versus 74.5 tok/s). With [one shared pass](https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-nemochonk-one-shared-check-uz7RxMBoSZA7.md),
  steady prose at three favored drafting (98.4 versus 90.7); four did not (104.1 versus
  106.0). Nano's automatic limit rose to three. These were different workloads.
- **Set the limit per model.** With [one draft per request](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-nemochonk-concurrent-lKJyGaJPG6HK.md) and 64 greedy
  tokens, automatic drafting on ternary Flash beat plain decoding at three requests
  (19.60 versus 16.94 tok/s) and four (22.11 versus 19.04). Explicit drafting on Nano
  lost at both (50.62 versus 51.30 and 52.18 versus 54.13). This predates the shared pass.
- **Test near ties.** In the [two-request comparison](https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-nemochonk-two-unasked-drafts-served-HZMG3ujCARsq.md),
  Flash changed text in two of ten paired runs. Nano matched in all ten.
- **Synchronization trades per-row latency for batch shape.** A row that has drained its pending tokens waits for the others before the next cycle. That avoids solo tail cycles and keeps shared weight passes batched, but a short row can wait behind a slower row.
- **The thresholds are measured heuristics, not a cost model.** They come from NemoChonk on gfx1151 with a depth-3 head and capacity eight. Re-tune on serving evidence for another model, head depth, quantization or hardware. The fixed-budget rules for the DFlash controller are separate; do not conflate them with this NemoChonk policy.
- **Rejected alternatives.** An early form of draft-confidence gating, using the fused W8 draft-head top-1 logit rather than a probability, was slightly slower overall (serial adaptive 29.12 -> 28.94 tok/s, -0.6%; serving distinct widths 2-3 lost 1.5-2.3% and widths 4-8 were neutral) and was reverted. Context-length-only depth thresholds showed no monotonic rule from 4K to 32K and trailed depth 3 by 7% at 16K on diverse prompts. Probing depths 4-5 was slower and failed token parity against AR at the capital prompt; tree speculation would need tree-mask attention/indexer and rollback support not present in this path.
- **Telemetry must separate AR fallback tokens.** Post-fallback tokens are emitted by plain AR and are excluded from `mtp_output_tokens`, while MTP telemetry stays on the transitioned row for diagnosis. Mixing the two makes MTP throughput look better than it is.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-nemochonk-concurrent-lKJyGaJPG6HK.md>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/generation/nemochonk.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/docs/MTP-SERVING.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-nemochonk-one-shared-check-uz7RxMBoSZA7.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/commit/f9189fa8fb>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-29-gfx1151-moe-one-slot-mtp-n7t7Gk1nOR9E.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine>), [Citation 8](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/generation/nemochonk.py>), [Citation 9](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/tests/test_unit_nemochonk.py>), [Citation 10](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/tests/test_gpu_nemochonk.py>), [Citation 11](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-28-gfx1151-mtp-capacity-limit-bRFcW8OruXsx.md>), [Citation 12](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-nemochonk-spill-depth-dMI2wJaQP2ov.md>), [Citation 13](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-29-nemochonk-adaptive-depth-Cx514deUrCOY.md>), [Citation 14](<https://github.com/shisa-ai/hipEngine/commit/958e1f4e61>), [Citation 15](<https://github.com/shisa-ai/hipEngine/commit/76e8266f1a>), [Citation 16](<https://github.com/shisa-ai/hipEngine/commit/1421c54c23>), [Citation 17](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-nemochonk-draft-probability-WZ4PjTwUvRZZ.md>), [Citation 18](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-nemochonk-two-unasked-drafts-served-HZMG3ujCARsq.md>), [Citation 19](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-nemochonk-unasked-drafts-w8Jd5TnGq3Ra.md>)

## Related techniques

- [Confidence-based early stop of drafting](<./confidence-early-stop-drafting.md>)
- [Measured speculation governor (on/off by cost and acceptance)](<./speculation-on-off-governor.md>)
- [Verify block width chosen by running batch size](<./verify-window-by-batch-size.md>)
- [Per-step draft/verify length from acceptance estimate and profiled cost curve](<./cost-model-per-step-draft-length.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<./native-mtp-chained-self-speculation.md>)
- [CUDA-graph the draft model / MTP draft loop](<./cuda-graph-draft-loop.md>)
- [Remove per-step host sync and broadcast of greedy accept results](<./greedy-accept-sync-elimination.md>)
- [Budget-aware multi-request prefill batching with per-segment hidden and logit selection](<../prefill-batching/budget-aware-multirequest-prefill-batching.md>)
- [Allocating one draft check across several requests](<./shared-verify-rows-across-requests.md>)

<!-- END GENERATED REFERENCES -->
