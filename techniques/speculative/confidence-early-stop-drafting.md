---
id: confidence-early-stop-drafting
name: Confidence-based early stop of drafting
category: speculative
secondary_categories:
  - sampling
summary: Stop drafting (or truncate the verify block) once the running product of draft top-1
  probabilities, or the recent per-draft acceptance raised to the j-th power, falls below a
  threshold, so verify width follows how predictable the text is.
hardware:
  - Radeon Pro W7900 (gfx1100)
  - Radeon 8060S (gfx1151)
  - Radeon RX 7900 XTX (gfx1100, 24 GB)
  - 2x RTX 3090 (sm_86)
  - 8x V100-SXM2-32GB (sm_70), DGX-1 NVLink2
  - 8x H200 SXM (sm_90a)
hardware_features:
  - single-pass online softmax + argmax on GPU
  - 8-byte pinned device-to-host copy
model_features:
  - MTP head
  - DSpark draft
  - DFlash2 block drafter
models:
  - NemoChonk Flash 422B-A24B
  - NemoChonk Nano 95B-A7B
  - Gemma 4 26B-A4B UD-Q4_K_XL
  - Qwen3.8-27B Q4_K_M + DFlash2
  - Qwen4-35B-A3B
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: memory bandwidth
related:
  - cost-model-per-step-draft-length
  - in-graph-verify-truncation-moe-masking
  - temperature-matched-stochastic-drafting
  - speculation-on-off-governor
  - native-mtp-chained-self-speculation
  - verify-window-by-batch-size
  - shared-verify-rows-across-requests
projects:
  - project: q4x
    status: default
    date: 2026-12-07
    result: part of the MTP-1207 hardening that beat the DFlash2 path by +16% on a 4-sequence average;
      not measured alone
  - project: volta
    status: default
    date: 2026-10-22
    result: "64 sessions, k<=5: code 25.2 tok/s/session (best fixed k 26.0), prose 17.6 (best fixed
      17.9, no drafts 17.5); one setting serves both"
  - project: muse-serving
    status: rejected
    date: 2026-11-13
    result: "oracle +6%, realistic +2-3% before costs; FA3 fallback for ragged rows cost +2.4 ms/cycle
      at 32 users: closed"
  - project: muse-serving
    status: rejected
    date: 2026-11-13
    result: "4-user cycle 16.46 ms vs 15.89 ms maximum; 1-user gain 1.98% vs a 2% bar: killed"
  - project: hipengine
    status: default
    date: 2026-12-27
    result: >-
      RX 7900 XTX Qwen4 UD-IQ3_XXS: choosing 1–7 DFlash2 drafts per cycle, changing
      the verifier kernels and adding replay raised decode at 8K from 148 to 176 tok/s
      for conversation, 228 to 366 for structured output and 129 to 130 for prose.
      At 262,144 tokens the rates were 150, 362 and 134 tok/s respectively. The
      comparison included a fused kernel that hipEngine subsequently removed.
  - project: hipengine
    status: default
    date: 2026-12-29
    result: >-
      Radeon 8060S, one request: MTP depth from cumulative draft probability instead of a
      fixed depth. NemoChonk Flash 24.99 -> 26.32 tok/s, Nano 59.74 -> 62.77, Qwen4-35B 68.5
      -> 74.7, Qwen3.8-Flash-Next 40.8 -> 44.0 and Gemma 4 67.5 -> 73.0. Some code and math
      prompts slowed down.
  - project: hipengine
    status: default
    date: 2027-01-01
    result: >-
      W7900, NemoChonk Nano, four chats × 96 tokens, median of three rounds: direct
      calls using confidence instead of three fixed drafts rose from 140.9 to 156.1
      tok/s on the full card and 98.6 to 111.4 at 23.6 GiB. Token IDs matched.
lineage:
  origin: "q4x's cumulative-probability cutoff and volta's p^j rule are original to those projects (no
    outside source cited; volta's was inspired by DeepSeek DeepInfer's confidence-scheduled
    verification). D-Cut is arXiv 2607.14647; compact verify is SGLang PR #46190."
  credit:
    - project contributors (volta, q4x)
    - DeepSeek (DeepInfer, inspiration)
    - D-Cut authors (arXiv 2607.14647)
    - "SGLang #46190 author(s)"
  confidence: medium
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-nemochonk-direct-confident-depth-94CMTCvYtDfd.md
    - https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-nemochonk-chain-thresholds-JgPf9l25QQll.md
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/generation/qwen4_exp_mtp.py
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-qwen4-mtp-depth-wC1vaQs8mMfx.md
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-qwen4-mtp-draft-time-AFsnJfXcuBv8.md
    - https://github.com/shisa-ai/hipEngine/blob/dca28b609b3de3ae27612682649537a7902b02a4/benchmarks/experiments/2027-01-01-qwen4-w7900-depth-DuzOT4vn5p1a.md
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-qwen4-mtp-thresholds-92fr5gZ8ox10.md
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-gemma4-mtp-thresholds-R1LLgFzLBpPF.md
    - https://arxiv.org/abs/2607.14647
    - https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md
    - https://github.com/sgl-project/sglang/pull/46190
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-23-dflash2-verify-width-77b9PWuQNGPr.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-draft-confidence-width-91ABlvAL5Lvb.md
    - https://github.com/shisa-ai/hipEngine/commit/38a8072fc7
    - https://github.com/shisa-ai/hipEngine/commit/3cd1d3f46
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-nemochonk-draft-probability-WZ4PjTwUvRZZ.md
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-qwen4exp-draft-confidence-p3Hn8vZs5LyB.md
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-gemma4-copies-and-confidence-m5Xr3KpWb8Yd.md
---

## What it does

A drafter proposes K tokens, but the chance that the target accepts draft j falls roughly geometrically with j, and
much faster on prose than on code. Verifying all K every step wastes verify rows on prose; capping K low wastes
acceptance on code. Confidence early stop picks the cut per step from a cheap signal: either the drafter's own
top-1 probabilities (q4x) or the session's recent acceptance rate (volta). The verify block shrinks when the text
is unpredictable and grows to K when it is not.

## How it works

**Cumulative draft probability (q4x MTP).** The autoregressive MTP chain drafts one token at a time. After each
draft step, the GPU kernel `sampler_argmax_conf_p1/p2` computes argmax and the maximum softmax probability in one
pass with an online softmax, and returns `(token, p_max)` in a single 8-byte pinned device-to-host copy. The host
keeps `cum_p *= p_max` and continues drafting while `cum_p >= Q4X_MTP_TAU` (0.25) and `k < Q4X_MTP_K` (5, clamped
to 1..7). Confident code and math run to K=5; uncertain prose stops after one or two drafts, saving both the draft
steps and the verify width. A separate `Q4X_MTP_STOCH_TAU` applies the same rule to stochastic (T>0) drafting from
step 1 on; it defaults to 0 (off).

**Recent acceptance power rule (volta DSpark).** Each session keeps an exponentially weighted per-draft acceptance
rate p. The number of drafts verified is the largest j <= k with p^j >= theta (theta 0.35, k 5). p^j is the
probability that all j drafts are accepted under an independence assumption, so the rule stops where the expected
marginal gain of one more row falls below theta. Volta then equalizes the verify count across its 8 GPUs (the
busiest GPU's count rounded up to a multiple of 8) and hands the spare slots to the sessions likeliest to accept
one more draft, so the step shapes stay inside CUDA graphs.

**DFlash2 VL1 cut (q4x).** The same cumulative product runs inside the DFlash2 selector walk kernel
(`vl1_tau`, `vl1_min_draft`): the kernel writes a verify length after the 8 drafted tokens and the fixed-width
graph masks the rest. That variant is described in [in-graph-verify-truncation-moe-masking](<./in-graph-verify-truncation-moe-masking.md>).

**Compact verify and D-Cut (Muse serving, rejected).** SGLang [#46190](<https://github.com/sgl-project/sglang/pull/46190>) drops draft rows past the predicted accept
length from the verify batch; D-Cut (arXiv [2607.14647](<https://arxiv.org/abs/2607.14647>)) prunes draft tokens jointly across the batch by drafter
confidence and a runtime cost model. Both make the verify batch ragged.

## Why it fits the hardware and the model

The rule pays when verify cost grows with the number of rows. On the 2x3090 q4x rig each extra MoE row pulls in
new experts; on volta at 64 sessions a step with 6 tokens per session costs about 157 ms against about 55 ms for 1.
When verify is nearly free up to some width (a weight-bound regime with spare compute, see
`verify-rows-in-weight-bound-regime`), stopping early saves little, and the cut can even lose acceptance. It also
needs a calibrated signal: MTP top-1 probability is a usable proxy for acceptance under greedy verify, while
DSpark's raw confidence head scores run overconfident (dsx had to calibrate them per position, see
`dspark-builtin-block-draft-layers`).

## Results

On Qwen3.8-27B Q4_K_M with DFlash2 (gfx1151), the drafter still produced a full block.
Verification kept at least one proposal and stopped when cumulative selector confidence
fell below 0.25. Across 18 prompts × 96 tokens × three alternating repeats, median rate
rose from 28.74 to 30.08 tok/s with 54/54 matching greedy outputs. This differs from the
Qwen4 test, which changed both verification width and the kernels used to verify.

On [Qwen4 with DFlash2](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-draft-confidence-width-91ABlvAL5Lvb.md),
the controller chose one to seven drafts to maximize expected committed tokens per
unit of time. Selector probabilities above 0.99 corresponded to 0.99 acceptance;
the 0.90–0.97 range saw 0.89. The geometric mean was 176 tok/s over 14 prompts.

| Verification rows | Before (ms) | Width, kernel and replay changes (ms) |
|---:|---:|---:|
| 2 | 16.0 | 12.0 |
| 3 | 12.7 | 12.9 |
| 4 | 13.8 | 13.8 |
| 5 | 18.5 | 14.3 |
| 6 | 18.9 | 15.5 |
| 8 | 20.6 | 17.8 |

At seven rows the fused read hung: the runtime reported space for 14 blocks but
only 12 fit. The experiment capped the grid. That cap could not reserve slots
against another process. [Claiming work from counters](<../launch-fusion/phase-counters-with-weight-prefetch.md>)
avoids the dependency on unstarted groups. hipEngine [removed the fused read](https://github.com/shisa-ai/hipEngine/commit/3cd1d3f46)
and [extended the separate residual kernel](https://github.com/shisa-ai/hipEngine/commit/38a8072fc7)
to eight rows. The table describes the earlier experiment.

### MTP depth from draft probability

In the initial Radeon 8060S tests, hipEngine kept drafting while
the product of the head's probabilities was at least the first threshold, up to five drafts.
It dropped the draft that took the product below the second threshold. All tests used
greedy decoding with one request.

| Model | Thresholds | Test | Fixed depth (tok/s) | Probability rule (tok/s) |
|---|---|---|---:|---:|
| [NemoChonk Flash](https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-nemochonk-draft-probability-WZ4PjTwUvRZZ.md) | 0.5 / 0.3 | 12 prompts × 256 | 24.99 (3 drafts) | 26.32 |
| NemoChonk Nano | 0.5 / 0.3 | 6 × 128 | 59.74 (3) | 62.77 |
| [Qwen4-35B](https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-qwen4exp-draft-confidence-p3Hn8vZs5LyB.md) | 0.6 / 0.4 | 6 × 160, not used for tuning | 68.5 (4) | 74.7 |
| Qwen3.8-Flash-Next | 0.6 / 0.4 | same 6 × 160 | 40.8 (4) | 44.0 |
| [Gemma 4 26B-A4B](https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-gemma4-copies-and-confidence-m5Xr3KpWb8Yd.md) | 0.7 / 0.5 | 9 × 144 | 67.5 (4) | 73.0 |

On Qwen4-35B and Gemma, prose gained most. Gemma's story prompt rose from 44.9 to 57.2 tok/s. Some
predictable text slowed down: Flash arithmetic fell from 30.66 to 29.82, Gemma's Rust
prompt from 85.8 to 83.0, and Qwen4-35B math from 102.1 to 95.9 in a separate final run.

The probability tracked acceptance on Flash. Over 2,974 drafts, those below 0.2 were right
11% of the time and those above 0.97 were right 97% of the time. NemoChonk's greedy tokens
matched in every run. Qwen4's could differ because each check width rounds differently.

**Calibrate against accepted chains.** [Qwen4](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-qwen4-mtp-thresholds-92fr5gZ8ox10.md) estimated confidence from vocabulary
block maxima. Only 47% of chains scored at 0.85 were correct. A full softmax closed
less than half the gap. Qwen4 and Flash-Next raised the two thresholds to 0.8 / 0.6;
[Gemma](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-gemma4-mtp-thresholds-R1LLgFzLBpPF.md) used 0.85 / 0.7. Tune both against time per emitted token. The new
thresholds gave Qwen4 64.2 tok/s against 59.6 before and 59.8 at fixed depth four, with
time estimated from measured cycle costs. Gemma, timed directly, reached 45.9 against
45.3 and 42.9.

**Recalibrate after changing the draft head.** [Using a shortlist and faster kernels](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-qwen4-mtp-draft-time-AFsnJfXcuBv8.md)
cut a five-draft Qwen4 chain from 10.3 to 5.4 ms. The [new policy](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/generation/qwen4_exp_mtp.py) continues at
0.75 and checks down to 0.45. Of chains scored at 0.75, only 60% were correct.
[Extending the cap](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-qwen4-mtp-depth-wC1vaQs8mMfx.md) from five to seven helped single-request code (121.6 to 127.0
tok/s), but not two-request documents (83.3 to 82.0) in two 192-token runs each.

**Check which loop chooses the depth.** In [direct NemoChonk calls](https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-nemochonk-direct-confident-depth-94CMTCvYtDfd.md), 97% of checks
had four rows: the root and three fixed drafts. The server already varied depth by
confidence. Using its rule in `LLM.generate()` allowed up to five drafts unless the
caller specified a depth. Log the widths for both interfaces before tuning thresholds.

[Retuning Nano's thresholds](https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-nemochonk-chain-thresholds-JgPf9l25QQll.md) from 0.5 / 0.3 to 0.8 / 0.4 looked better in replay:
a projected 6% gain at 23.6 GiB and 2% on the full W7900. On 22 prompts × 128 tokens
in three alternating rounds, rates rose from 94.1 to 95.7 and 130.7 to 132.5 tok/s.
The capped result was within noise. hipEngine kept the original thresholds.

**Do not carry the rule to another GPU untested.** For Qwen4 on a W7900, letting confidence override the
scheduler's two or three drafts was [slower on the release prompts](https://github.com/shisa-ai/hipEngine/blob/dca28b609b3de3ae27612682649537a7902b02a4/benchmarks/experiments/2027-01-01-qwen4-w7900-depth-DuzOT4vn5p1a.md).
Restoring the scheduler's depth, with a faster draft prefill, raised median decode from
133.6 to 140.5 tok/s on Q4_K_XL and from 129.7 to 141.4 on IQ3_XXS. Six held-out prompts
were mixed: Q4 decode fell from 151.2 to 141.0 while total time stayed flat (5.800 and
5.772 s), and IQ3 total time fell from 5.968 to 5.618 s.

### Earlier measurements

| Project | Setting | Measurement |
|---|---|---|
| volta, 8x V100, DeepSeek-V4.1-Flash DSpark, 64 sessions, greedy | adaptive k<=5, theta 0.35 | code 25.2 tok/s/session vs best fixed k 26.0; prose 17.6 vs best fixed 17.9 and 17.5 with no drafts; after tensor-core attention 27.2 / 18.2 |
| volta, same | theta 0.2 vs 0.35, A/B/B/A, 2026-10-24 | +3.88% / +2.45% primary, failed the 5% promotion gate; 0.35 kept |
| volta, same | 5 vs 4 drafts | 87/81 vs 78/83 tok/s per request, same within noise |
| q4x, 2x3090, Qwen4-35B-A3B | tau 0.25, K up to 5 | shipped as part of MTP-1207 (+16% over DFlash2 on a 4-sequence average); not isolated |
| Muse serving, 8x H200, Muse Spark + DFlash2 | compact verify ([#46190](<https://github.com/sgl-project/sglang/pull/46190>)) | oracle +6%, realistic +2-3% before costs; FA3 fallback for irregular rows +2.4 ms/cycle at 32 users; closed |
| Muse serving, same | D-Cut | 16.46 ms 4-user cycle vs 15.89 ms maximum allowed; 1-user estimate +1.98% vs a 2% bar; killed |
| Muse serving, same | reduced DFlash drafter (smaller projection/convolution, tested alongside) | 905.0 us vs 90.3 us stock for the 8-row component, outputs differed from reference; killed |
| Muse serving, same | drafter TP-split / transposed step 1 | saved 39-40 us vs a 70 us bar; killed |

The adaptive rule's value is that one setting comes within a few percent of the best fixed k on both code and
prose, not that it beats the best fixed k for either.

## Tradeoffs and pitfalls

- Greedy-confidence early stop is not distribution-preserving at T>0 if it stops based on the sampled token's
  probability under a different temperature; q4x handles T>0 with a separate stochastic tau and
  temperature-matched drafting ([temperature-matched-stochastic-drafting](<../sampling/temperature-matched-stochastic-drafting.md>)).
- Ragged verify (dropping rows per request) needs attention kernels that accept irregular rows. On the Muse stack
  the fallback to FA3 for ragged rows cost more (+2.4 ms/cycle at 32 users) than compact verify saved.
- Small-percentage gains need a promotion bar and an A/B/B/A protocol: volta's theta 0.2 looked +3.88% and still
  failed its 5% gate; Muse's D-Cut fell 0.02 points short of its 2% bar.
- A cut that changes the number of verify rows per step multiplies CUDA graph shapes; volta pads to multiples of 8
  and equalizes across GPUs, q4x keeps one fixed-width graph and masks.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-nemochonk-direct-confident-depth-94CMTCvYtDfd.md>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-nemochonk-chain-thresholds-JgPf9l25QQll.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/generation/qwen4_exp_mtp.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-qwen4-mtp-depth-wC1vaQs8mMfx.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-qwen4-mtp-draft-time-AFsnJfXcuBv8.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/dca28b609b3de3ae27612682649537a7902b02a4/benchmarks/experiments/2027-01-01-qwen4-w7900-depth-DuzOT4vn5p1a.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-qwen4-mtp-thresholds-92fr5gZ8ox10.md>), [Citation 8](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-gemma4-mtp-thresholds-R1LLgFzLBpPF.md>), [Citation 9](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-23-dflash2-verify-width-77b9PWuQNGPr.md>), [Citation 10](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-draft-confidence-width-91ABlvAL5Lvb.md>), [Citation 11](<https://github.com/shisa-ai/hipEngine/commit/38a8072fc7>), [Citation 12](<https://github.com/shisa-ai/hipEngine/commit/3cd1d3f46>), [Citation 13](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-nemochonk-draft-probability-WZ4PjTwUvRZZ.md>), [Citation 14](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-qwen4exp-draft-confidence-p3Hn8vZs5LyB.md>), [Citation 15](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-gemma4-copies-and-confidence-m5Xr3KpWb8Yd.md>)
- [D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding](<https://arxiv.org/abs/2607.14647>)
- [deepseek-ai/DeepInfer](<https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md>)
- [\[Feat\] spec: confidence-scheduled compact verify for DFLASH](<https://github.com/sgl-project/sglang/pull/46190>)

## Related techniques

- [Per-step draft/verify length from acceptance estimate and profiled cost curve](<./cost-model-per-step-draft-length.md>)
- [Adaptive verify truncation inside a fixed-width CUDA graph via MoE routing masking](<./in-graph-verify-truncation-moe-masking.md>)
- [Temperature-matched probabilistic draft sampling](<../sampling/temperature-matched-stochastic-drafting.md>)
- [Measured speculation governor (on/off by cost and acceptance)](<./speculation-on-off-governor.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<./native-mtp-chained-self-speculation.md>)
- [Verify block width chosen by running batch size](<./verify-window-by-batch-size.md>)
- [Allocating one draft check across several requests](<./shared-verify-rows-across-requests.md>)

<!-- END GENERATED REFERENCES -->
