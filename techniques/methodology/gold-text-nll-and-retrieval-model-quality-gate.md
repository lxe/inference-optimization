---
id: gold-text-nll-and-retrieval-model-quality-gate
name: Gold-text NLL and retrieval model-quality gate calibrated against the gate's own round-off envelope
category: methodology
secondary_categories:
  - serving-system
summary: Judge an arithmetic-changing candidate by teacher-forcing both candidate and strict
  through committed hand-written gold answers, comparing mean and per-category delta NLL and
  long-retrieval answers, with determinism, finiteness and ownership checks separate and
  strict-relative KL/top-1 kept as diagnostics. Measure the gate's own one-ulp round-off envelope
  before setting absolute limits, because on deep hybrid MoE models a fixed KL/top-1 bar can sit
  below the reference's own reproducibility and reject every matrix-core kernel.
hardware:
  - Radeon Pro W7900 (gfx1100)
  - Radeon RX 7900 XTX (gfx1100)
  - Radeon 8060S (gfx1151)
hardware_features:
  - BF16 strict reference path and production matrix-core paths
  - full-vocabulary logits and live KV hashing
model_features:
  - hybrid MoE, GDN/linear-attention and sparse-attention models
  - long-context retrieval
models:
  - Hy4 Flash GGUF
  - Hy4.1 Flash INT4
  - Qwen4-35B-A3B
  - NemoChonk
  - Muse-Glimmer-1.5-30B
  - Qwen3.8-27B
bottleneck: quality
related:
  - teacher-logit-kl-quality-gate
  - golden-reference-kernel-parity-gates
  - teacher-forced-reference-accuracy
  - teacher-forced-ab-decode-timing
  - batch-invariance-score-test
  - position-bucketed-long-context-kl
  - lossless-codec-exactness-gates
  - duodiscover-gap-ranked-optimization-loop
  - cross-publisher-eval-scale-normalization
projects:
  - project: hipengine
    status: default
    date: 2026-12-11
    result: "Replaced a strict-relative mean KL <= 1e-3 / top-1 >= 99% gate that a 2.9e-7 FP32
      reorder failed with 9.6-nat max KL; a one-ulp prompt-embedding control moved strict by mean
      KL 7.3e-3-1.12e-2 on the short suite and 9.1e-3-1.54e-2 on long rows, above the old limits.
      Qwen4-35B-A3B production passed with delta NLL +0.0009 and 16/16 retrieval; NemoChonk W8/FP8
      passed with delta NLL +0.00163 over 3,267 gold tokens and 16/16 retrieval"
  - project: hipengine
    status: default
    date: 2026-12-27
    result: >-
      The 52-text gate reports mean ΔNLL with 95% margins. On the W7900, Qwen4
      UD-Q4_K_XL with BF16 KV failed the 0.005 nats/token mean limit at +0.0054 ±
      0.0040 despite 16/16 retrieval. Turning off FP16 unpacking of dense
      weights gave +0.0014. A more precise split-BF16 product did not help. On
      gfx1151, Hy4 Flash passed after the mixed-language
      sample grew from two texts to 16, with no kernel change.
lineage:
  origin: "hipEngine production quality gate rewrite (docs/EXECUTION-PROFILES.md, 2026-12-11) and
    scripts/quality_gate.py, with the Qwen4 round-off envelope study of 2026-12-10"
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/docs/EXECUTION-PROFILES.md
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/benchmark/evals/report.py
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/EXECUTION-PROFILES.md
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/scripts/quality_gate.py
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-dense-unpack-precision-7mCsRcicX1kL.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-nemochonk-residual-vectors-retest-OYfLf54VFmbu.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-35b-dense-f16-retest-4IvZDW6w8gu5.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-check-replay-ihQTr9oPWOOs.md
    - https://github.com/shisa-ai/hipEngine/commit/e4ca6271e5
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/results/2026-12-27-gfx1100-qwen4-quality-52-texts/README.md
    - https://github.com/shisa-ai/hipEngine/commit/246ec1a8e8
    - https://github.com/shisa-ai/hipEngine/commit/28799cf2c
---

## What it does

A small rounding difference can change which experts or history rows a model selects.
The resulting logits may disagree even when both implementations predict the reference
text equally well. hipEngine scores the same fixed answers under the candidate and
`strict` profiles, then checks retrieval on long prompts and scores applicable tasks
separately. KL divergence, top-1 agreement and generated token IDs help locate differences.

## How it works

**Corpus and teacher forcing.** Gold text is hand-written answers to the canonical category suite
(`benchmarks/prompts/quality-gate-gold-v1.jsonl`), plus a long-retrieval suite
(`benchmarks/prompts/qwen4exp-long-retrieval-v1.jsonl`) for long-context models. Neither arm's
own output defines the gold. Each arm runs its real generator path: prefill the chat prompt, then
feed the previous gold token so each logit row predicts the next gold token. A model adapter can
size prefill/decode steps to the known gold length (for example so a graph budget sees the
remaining decode steps) and reuse the resident session where the model requires it.

**Expanded 52-text protocol.** The [expansion](https://github.com/shisa-ai/hipEngine/commit/246ec1a8e8)
adds 12 English and 12 Japanese texts, bringing each category to 14. Keep the original
category weights when pooling scores so extra examples do not dilute other categories.
Only the first gold file and retrieval suite run on every determinism repeat. The added
texts run once per arm.

The [gate implementation](https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/scripts/quality_gate.py)
reports a 95% half-width from variation across texts, not repeated runs of the same text.
Positive ΔNLL means the candidate assigns less likelihood to the gold tokens. An interval
that includes both zero and losses above the limit is inconclusive. Report that uncertainty
separately from whether the measured mean crosses the threshold.

**Binding checks.**

| Check | Requirement |
| --- | --- |
| Gold-text likelihood | Mean delta NLL (candidate minus strict) `<= 0.005` nats/token overall (about 0.5% perplexity) and `<= 0.02` in every category. An overall improvement does not excuse a category miss. |
| Task battery | Apply the paired retest below to each sampled task. Long retrieval must preserve or improve the count of correct gold answers. An answer counts only if the arm's argmax reproduces every token of its number. Exact contracts admit no misses. |
| Determinism and finiteness | Three identical repeats under the same schedule produce bit-identical logits. Logits and state must be finite. |
| Ownership | Request/slot/row maps, token ownership, positions, masks, KV metadata, stateful ownership, graph metadata, sampling accounting and lifecycle are exact under dynamic scenarios; this is checked separately, not by the NLL tool. |

**Set a stopping rule for [paired task retests](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/docs/EXECUTION-PROFILES.md).** Count strict-only successes minus
candidate-only successes per task. hipEngine allows the larger of one item or 2% of
that task's sample. If the loss exceeds that limit, inspect the changed answers and
freeze a second independent sample before scoring either
arm. Keep the settings and task mix fixed. Pass if the pooled loss is within the pooled
allowance. Fail if both samples exceed their own allowances and the pool fails too.
Otherwise [freeze a third set](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/benchmark/evals/report.py) and make the three-set pooled decision final. Never
replace earlier items or resample until the score passes.

Strict-relative KL, top-1 agreement and generated-ID equality are reported as diagnostics. A large
KL from a small operator error usually means a discrete choice flipped; that is expected on hybrid
MoE models and is not a quality loss unless NLL or tasks move. Do not reject a candidate on
cross-arm output differences during arithmetic-changing screens; require identity only for strict
reproducibility or an explicitly exact rewrite.

**Operator gate stays separate.** Every kernel change is first compared with a float64 CPU
reference on the same quantized inputs within its precision class (FP32 reorder `<= 1e-5`, F16
`<= 2e-3`, BF16 `<= 8e-3`, integer MMQ with declared activation quantization `<= 1e-5` relative
L2), with shapes at 1, 7, 33 and 4,096 rows plus tile boundaries and ragged tails. The operator
gate checks each variant before ranking; the model-quality gate runs at promotion.
For an FP32 accumulator stored as BF16, apply the final FP32 then BF16 rounding to the
reference only. Keep the tolerance for the input arithmetic. Report error against the
unrounded result too, so a correct store does not hide an inaccurate accumulator.

**Measure the gate's own envelope.** Feed the strict reference a controlled perturbation smaller
than a quantization step (for example one BF16 ulp in one element of one prompt embedding row),
repeat with several seeds, and record mean/p95/max KL and top-1 flips over the same suites. If the
proposed absolute limits sit below that envelope, they cannot be a promotion bar. Choose between
a model-relative criterion and a likelihood/task criterion based on that measurement rather than
on an inherited constant.

## Why it fits the hardware and the model

Deep MoE models with recurrent and sparse-attention layers have many near-tie discrete choices.
Matrix-core kernels, chunked recurrences and grouped MoE paths legitimately change reduction order,
so the production path differs from strict in intermediate values even when every kernel passes
its float64 operator bound. On Qwen4-35B-A3B, a pure-FP32 reorder with `2.9e-7` relative error
measured 9.6-nat max KL, and llama.cpp's own output agrees with hipEngine strict on only about 95%
of top-1 tokens. NLL over hand-written gold text and retrieval accuracy are far less sensitive to
which expert nearly tied, while still moving when a real arithmetic defect accumulates. Measuring
the one-ulp envelope showed the old fixed KL and top-1 limits were below the reference's own
reproducibility, so they rejected every arithmetic change by construction.

## Results

### Expanded suite, December 27

The [gfx1151 results](https://github.com/shisa-ai/hipEngine/commit/e4ca6271e5) and
[gfx1100 results](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/results/2026-12-27-gfx1100-qwen4-quality-52-texts/README.md)
compare production with `strict` on 52 texts. Positive values mean higher loss. The
limit is +0.005.

| Device | Model and configuration | ΔNLL ± 95% margin (nats/token) | Gate |
|---|---|---:|---|
| Radeon 8060S | Hy4 Flash Q4_K_M | +0.0014 ± 0.0027 | pass |
| Radeon 8060S | Hy4.1 Flash INT4 | −0.0005 ± 0.0020 | pass |
| Radeon 8060S | Qwen4 UD-Q4_K_XL | +0.0012 ± 0.0038 | pass |
| W7900 | Qwen4 UD-IQ3_XXS, BF16 KV | +0.0025 ± 0.0036 | pass |
| RX 7900 XTX | Qwen4 UD-IQ3_XXS, INT8 KV | +0.0028 ± 0.0041 | pass |
| W7900 | Qwen4 UD-Q4_K_XL, BF16 KV | +0.0054 ± 0.0040 | **fail** |

For Hy4 Flash, the mixed Japanese/English result changed from +0.0254 on two texts
to +0.0016 ± 0.0092 on 16. The original texts scored the same. Two previously
rejected changes also passed the expanded test: eight values per thread for Nano
residuals and FP16 dense products for Qwen4. Their earlier mixed-language losses
were +0.0276 and +0.0282 respectively.

The W7900 failure came from [FP16 unpacking of dense weights](<../quant-weights/iq-window-unpack-and-transient-fp16-prefill.md>)
on short prompts. With it off, UD-Q4_K_XL scored +0.0014. [Paired tests](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-dense-unpack-precision-7mCsRcicX1kL.md)
pooled two checkpoints, UD-Q4_K_XL on the W7900 and UD-IQ3_XXS on the RX 7900 XTX:

| Comparison | Difference in loss (nats/token) |
|---|---:|
| FP16 minus per-row kernels | +0.0018 ± 0.0017 |
| Split BF16 minus per-row kernels | +0.0022 ± 0.0021 |
| FP16 minus split BF16 | −0.0004 ± 0.0021 |

Extra precision did not lower the loss. hipEngine [kept FP16 unpacking](https://github.com/shisa-ai/hipEngine/commit/28799cf2c)
despite the failed gate because it reads prompts of 24 to 128 tokens two to three
times as fast.

A [separate Qwen4 verifier test](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-check-replay-ihQTr9oPWOOs.md)
on gfx1151 used 800 tokens and plain decode as its reference. Changing block scores
from FP16 to FP32 reduced excess loss from 0.005 to 0.003 nats/token.

### Earlier controls and model tests

- Qwen4-35B-A3B one-ulp control on gfx1151 (short suite: 18 prompts, 24 decode steps, 450 rows,
  five seeds; long suite: 100 rows): strict mean KL moved 7.3e-3 to 1.12e-2 on the short suite and
  9.1e-3 to 1.54e-2 on the long rows, with 11-17 of 450 and 2-6 of 100 top-1 tokens flipped. The
  previous fixed limits (mean KL `<= 1e-3`, top-1 `>= 99%`) were below that envelope.
- Qwen4-35B-A3B production vs strict: mean delta NLL +0.0009 nats/token, retrieval 16/16, two
  repeats bit-identical (reported on the model card). The routed-F16 candidate that had been
  rejected by the old gate was faster (4K prefill 546.6 to 705.9 tok/s, -22.6% wall) and sat just
  outside the control's worst short-suite mean KL, showing why the old rejection was not evidence
  of worse-than-round-off quality.
- NemoChonk W8/FP8 default vs BF16 strict on gfx1151: 3,267 combined gold tokens, delta NLL
  +0.00163 (limit +0.005), categories code -0.00026, general_en +0.00381, general_ja +0.00073,
  long_retrieval -0.00003, mixed_ja_en +0.00774 (limit +0.02); retrieval 16/16 on both arms;
  top-1 agreement 98.56% (diagnostic); all four structured-output/tool-schema probes returned
  named `NotImplementedError` refusals instead of silently running unconstrained.
- Muse-Glimmer-1.5-30B production vs strict on gfx1151: three repeats over 3,211 gold tokens with
  all live KV and full-vocabulary logit hashes matching strict, mean and per-category delta NLL
  zero, both arms 15/16 retrieval with the same missed span, 9,504 native and 87 HIP launches and
  no fallback.

## Tradeoffs and pitfalls

- The tool does not cover ownership or the full task battery; its report lists those under
  `not_covered`. Passing NLL and retrieval is not a complete production certificate.
- A `--limit` run is a harness smoke test, not a gate result.
- A candidate harness binding can silently run the wrong arm and report KL 0.0 (a long-context
  gate once lacked the candidate owner binding). Record candidate route engagement from inside the
  run and check that the intended route actually loaded.
- A comparator gap of more than 1% against llama.cpp on the same GGUF is a bug-hunt trigger, not a
  pass/fail gate.
- Re-run the model gate on the exact promotion candidate; a timing result alone cannot certify
  production quality, even if both outputs are identical.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/docs/EXECUTION-PROFILES.md>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/benchmark/evals/report.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/EXECUTION-PROFILES.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/scripts/quality_gate.py>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-dense-unpack-precision-7mCsRcicX1kL.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-nemochonk-residual-vectors-retest-OYfLf54VFmbu.md>), [Citation 8](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-35b-dense-f16-retest-4IvZDW6w8gu5.md>), [Citation 9](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-check-replay-ihQTr9oPWOOs.md>), [Citation 10](<https://github.com/shisa-ai/hipEngine/commit/e4ca6271e5>), [Citation 11](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/results/2026-12-27-gfx1100-qwen4-quality-52-texts/README.md>), [Citation 12](<https://github.com/shisa-ai/hipEngine/commit/246ec1a8e8>), [Citation 13](<https://github.com/shisa-ai/hipEngine/commit/28799cf2c>)

## Related techniques

- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<./teacher-logit-kl-quality-gate.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)
- [Teacher-forced accuracy against a reference implementation](<./teacher-forced-reference-accuracy.md>)
- [Teacher-forced, fixed-placement A/B for numerics-changing changes](<./teacher-forced-ab-decode-timing.md>)
- [Batching tests compare log-probs alone vs in a batch](<./batch-invariance-score-test.md>)
- [Per-position / long-window KL with domain breakdown and bootstrap CIs](<./position-bucketed-long-context-kl.md>)
- [Exactness gates for lossless weight codecs](<./lossless-codec-exactness-gates.md>)
- [Gap-ranked optimization loop with validated replay rankings (DUODISCOVER)](<./duodiscover-gap-ranked-optimization-loop.md>)
- [Cross-score published quants on one eval scale](<./cross-publisher-eval-scale-normalization.md>)

<!-- END GENERATED REFERENCES -->
