---
id: verify-on-multitoken-decode-kernels
name: Speculative verify through multi-token decode kernels with a cost gate
category: speculative
secondary_categories:
  - gemm-gemv
  - methodology
summary: Run a 2-8 token speculative verify through the decode GEMV kernels (which already accept up
  to 8 tokens) and a single LM-head pass instead of reusing prefill's f16 GEMMs, and decide whether
  to build drafting at all by a precomputed gate (verify must cost at most ~1.3 decode steps at ~60%
  acceptance); in dsx on 2x RTX 3090 with CPU experts the 2-token verify fell from 101 to 55 ms
  against a 35 ms decode step, still above the 47 ms gate, so drafting was stopped on that box.
  For recurrent layers, batch independent projections but update state in token order.
hardware:
  - Radeon 8060S (gfx1151)
  - 2x RTX 3090 (sm_86) + host RAM with CPU-computed experts (dsx the test machine box)
hardware_features:
  - decode GEMV kernels taking up to 8 token rows
  - non-blocking per-layer uploads
model_features:
  - MoE where extra tokens touch more distinct experts (~1.8x for 2 tokens)
  - CPU-resident experts
  - DSpark draft layers
  - Engram n-gram embedding rows
models:
  - Qwen3.6-35B-A3B UD-Q4_K_M
  - Qwen4-35B-A3B UD-Q4_K_XL
  - DeepSeek-V4.1-Flash-1017 (2-bit GSQ quant)
bottleneck: host RAM
related:
  - verify-rows-in-weight-bound-regime
  - speculation-on-off-governor
  - dspark-builtin-block-draft-layers
  - int8-mma-small-batch-verify-gemm
  - verify-pass-expert-gemv-tuning
  - mixed-verify-prefill-step
  - cost-model-per-step-draft-length
projects:
  - project: dsx
    status: default
    date: 2026-10-20
    result: 2-token verify 101 -> 71 -> 55 ms (2.9 -> 1.5 decode steps of ~35 ms); 3-token 109 -> 87 ->
      ~70 ms; gate ~47 ms (1.3 steps) missed; estimated +0-5% greedy, so DSpark drafting stopped on
      2x RTX 3090 while the verify fixes were kept; plain decode unchanged at 29 tok/s
  - project: hipengine
    status: default
    date: 2026-12-29
    result: >-
      Qwen3.6 MoE on gfx1151 with BF16 KV and FP32 recurrence, 1,511-token context:
      batching projections around ordered state updates cut three-row verification from
      54.772 to 41.796 ms. Eight rows were diagnostic only.
  - project: hipengine
    status: default
    date: 2026-12-30
    result: >-
      Qwen4 on gfx1151, four requests with three drafts each: one wide Q8 projection per
      eligible matrix instead of two eight-row launches cut the check from 62.8 to 57.5 ms.
lineage:
  origin: The verify-path work and the cost gate are original to dsx; the motivation was DeepSeek's
    DeepInfer, whose confidence-scheduled verification decides how many draft tokens to verify.
    Strata and Project Maya also run verify windows through their decode MoE path.
  credit:
    - shisa-ai/hipEngine contributors (ordered updates and shape dispatch)
    - dsx Claude session (the project's deepseek-quant / dsx work)
    - DeepSeek (DeepInfer, DSpark)
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-31-gemma4-shared-check-profile-pfRTBcKEsp5g.md
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-nemochonk-flash-exact-pOro2PJ6yKrE.md
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-qwen4-passes-of-17-to-56-rows-16fTmObXU46V.md
    - https://github.com/shisa-ai/hipEngine/commit/68578a5f59
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-29-moe-verify-iOpWWt8aEczw.md
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-qwen4-wide-projections-9-to-16-rows-BHQOC0kA01aA.md
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-qwen4-wide-shared-checks-Vwd8se6YjsAq.md
    - https://github.com/deepseek-ai/DeepInfer
---

## What it does

A speculative verify pass feeds the last committed token plus K drafts (2-8 tokens) through the target model. That
is a tiny batch. Engines often run it through the prefill path because prefill already handles many tokens, but
prefill kernels are built for hundreds or thousands of rows (f16 GEMMs, chunk setup, full logits), and at 2-8 rows
they cost several decode steps. Decode kernels, by contrast, are GEMVs that stream each weight once; if they are
written to accept up to 8 activation rows, a verify pass costs little more than one decode step on the dense part.

The second half of the technique is deciding up front whether drafting can ever pay, from a cost gate derived from
the expected acceptance, so the drafter is not built on a machine where it cannot win.

## How it works

**Decode-path verify.** dsx's decode kernels already took up to 8 token rows. The verify path was changed so that:

- dense weights and the output projection go through the decode GEMV kernels instead of prefill's f16 GEMMs;
- the LM head runs once for all verified tokens instead of per token;
- per-layer uploads (activations to the CPU expert workers and back) no longer block the host.

Attention and the sparse-attention indexer stayed on the prefill path (34 ms for the verify against 11 ms in a
decode step), which was the next lever: the agent estimated a decode-style multi-token attention would cut that
to about 12-14 ms (about half a day of work), and porting the DSpark draft stack with 2-bit draft experts at about a
day.

**Correctness check.** A verify-vs-decode check compares the verify pass's top token at each position with what
plain decode produces from the same state; after the change "the verify pass still picks the same top token as
plain decode on every tested position". `ds41 gen --bench-verify T` decodes, then times six T-token verify passes on
the same state and prints median ms per pass against ms per decoded token.

**The gate.** With greedy acceptance of the first draft around 60% for the 2-bit model, a 2-token pass yields about
1.6 tokens. Drafting wins only if the pass (plus draft compute) costs under about 1.3 decode steps. With a ~35 ms
decode step that gate is about 47 ms for 2 tokens.

### Batch projections without reordering state updates

Project all available rows together, then advance attention and recurrence in token order.
Give each row its own causal limit. Keep a journal so a partial acceptance commits only the
accepted prefix. Preserve the decode reduction order where exact agreement is required.

Test both sides of a dispatch boundary. In [Qwen3.6 MoE](https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-29-moe-verify-iOpWWt8aEczw.md),
eight diagnostic rows took 88.339 → 89.738 ms at 1,015 context tokens but 196.233 → 96.279 ms
at 1,016, where split-K began. At the serving maximum of three rows, the improvement at
1,511 tokens was 54.772 → 41.796 ms.

Choose by matrix shape too. For [9–16 Qwen4 rows](https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-qwen4-wide-projections-9-to-16-rows-BHQOC0kA01aA.md),
one FP16 matrix launch beat two row launches when both dimensions were at least 2,048.
At 16 rows, 2,048 × 8,192 took 180 → 97 µs, but 2,048 × 512 took 22 → 30 µs.
Strict kept the row kernels. Above 16 rows, the shared pass uses wide projections and
experts but still processes the screened output head in groups of 16.

Very wide launches can waste reads on small matrices. In [9–56 row passes](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-qwen4-passes-of-17-to-56-rows-16fTmObXU46V.md),
Qwen4 runs matrices of up to 3 MB eight rows at a time because they stay in cache between
launches. Together with expert kernels extended from 16 to 56 rows, this cut a check of four requests with
eight rows each from 80.5 to 71.0 ms.

### Price exact agreement

Prefill kernels can be faster for verification but round differently from decode:

- **Gemma 4, gfx1151.** Letting the production profile [check with prefill kernels](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-31-gemma4-shared-check-profile-pfRTBcKEsp5g.md)
  raised three prompts from 86.3 / 122.2 / 121.4 to 103.8 / 157.9 / 157.0 tok/s. Their text
  did not change, but 12 of 24 other answers left the plain decoding path, mostly at
  near ties. In two, the drafted word led 0.68 to 0.32. With exact rows all 24 matched.
- **NemoChonk Flash, gfx1151.** Above eight rows, [decode kernels in tiles of eight](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-nemochonk-flash-exact-pOro2PJ6yKrE.md)
  replaced the prefill kernel. Logits identical to plain decoding went from 0 of 27 to 33 of 33
  at three requests, and a short batch slowed from 1,623 to 1,835 ms.

Offer the exact path as a profile, and check that the serving loop uses the profile's
kernels. Gemma's loop had ignored it.

## Why it fits the hardware and the model

On a GPU-resident dense or MoE model, a verify of a few rows reads the same weights as one decode step, so moving
verify to decode-style kernels nearly removes its cost. dsx's box is different: two RTX 3090s with most DeepSeek
V4.1 experts computed on the CPU at host RAM bandwidth. Two tokens touch about 1.8x as many distinct experts as one
(the plan priced 1.9x), and the CPU computed about 30% of them at the RAM ceiling: about 30 ms of the 55 ms verify.
Prefetching Engram rows could save about 3 ms more, so the floor was about 1.4 steps, above the 1.3 gate. Adding the
DSpark draft layers would also take about 3.6 GB of VRAM from the expert cache, slowing every step about 5%.

## Results

dsx, DeepSeek-V4.1-Flash-1017 2-bit GSQ quant, 2x RTX 3090 + CPU experts on the test machine, 2026-10-20:

| Verify cost | 2 tokens | 3 tokens |
|---|---:|---:|
| Before (prefill path) | 101 ms (2.9 steps) | 109 ms |
| After memory fix and first decode-path changes | 71 ms (about 2 steps) | 87 ms |
| After LM head once, non-blocking uploads | 55 ms (1.5 steps) | ~70 ms (1.9 steps) |
| Gate | ~47 ms (1.3 steps) | |

Plain decode stayed at 29 tok/s. The payoff estimate at 55 ms: +0-5% on greedy decode, about the same for 3 tokens,
zero or negative at temperature 1.0. The recommendation, accepted, was to stop DSpark on the 2x3090 runner and keep
the verify fixes. The same analysis noted where drafting does pay: dsx's MI325X build with every expert in GPU
memory measured 1.2-1.7x on code and math.

## Tradeoffs and pitfalls

- **Multi-token verify exposed a latent memory bug.** GPU0's expert output buffer held one token. Every multi-token
  verify wrote past it: at 2-4 tokens it silently corrupted neighbouring GPU memory, and at 6 tokens it crashed on
  the v4/v4b quants. `compute-sanitizer` memcheck found it. Any buffer sized for decode needs resizing for
  the maximum verify width.
- **Set the gate before building the drafter.** The gate turned "port the draft stack" (about a day) into a
  measured no on this machine. Cost of the verify, not quality of the drafter, decided it.
- **CPU experts dominate verify cost on offloaded MoE.** Making the GPU side of verify cheap does not help once the
  remaining time is distinct experts computed at host RAM speed; see [speculation-on-off-governor](<./speculation-on-off-governor.md>) for the per-machine
  calibration rule dsx adopted afterwards.
- **Draft experts compete for VRAM.** A 2-bit copy of DSpark's experts (~3.6 GB) comes out of the expert cache and
  slows every decode step.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-31-gemma4-shared-check-profile-pfRTBcKEsp5g.md>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-nemochonk-flash-exact-pOro2PJ6yKrE.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-qwen4-passes-of-17-to-56-rows-16fTmObXU46V.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/commit/68578a5f59>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-29-moe-verify-iOpWWt8aEczw.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-qwen4-wide-projections-9-to-16-rows-BHQOC0kA01aA.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-qwen4-wide-shared-checks-Vwd8se6YjsAq.md>)
- [deepseek-ai/DeepInfer](<https://github.com/deepseek-ai/DeepInfer>)

## Related techniques

- [Spend spare weight-bound step capacity on verify rows](<./verify-rows-in-weight-bound-regime.md>)
- [Measured speculation governor (on/off by cost and acceptance)](<./speculation-on-off-governor.md>)
- [DeepSeek DSpark built-in draft layers for speculative decoding](<./dspark-builtin-block-draft-layers.md>)
- [INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches](<../gemm-gemv/int8-mma-small-batch-verify-gemm.md>)
- [Multi-position expert GEMV prologue and occupancy tuning](<../moe/verify-pass-expert-gemv-tuning.md>)
- [Mixed step: speculative verify rows and prefill chunks in one forward](<./mixed-verify-prefill-step.md>)
- [Per-step draft/verify length from acceptance estimate and profiled cost curve](<./cost-model-per-step-draft-length.md>)

<!-- END GENERATED REFERENCES -->
