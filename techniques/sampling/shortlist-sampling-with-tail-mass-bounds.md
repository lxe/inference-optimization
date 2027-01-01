---
id: shortlist-sampling-with-tail-mass-bounds
name: Sample from a GPU shortlist with bounds on the omitted probability mass
category: sampling
secondary_categories:
  - serving-system
summary: >-
  Return high-scoring tokens and a range for the weight left off the list. If the same
  random draw selects the same token throughout that range, skip the full row transfer.
  The guarantee depends on how the range was computed.
hardware:
  - Radeon Pro W7900 (gfx1100)
  - Radeon 8060S (gfx1151)
hardware_features:
  - GPU row reductions and bounded host readback
model_features:
  - 248,320-token vocabulary
  - sampled decoding with optional grammar constraints
models:
  - NemoChonk Nano 95B-A7B
  - Qwen4-35B-A3B UD-Q4_K_XL
bottleneck: latency/launch
related:
  - screened-lm-head-exact-argmax
  - host-sampler-candidate-truncation
  - gpu-sampling-ids-only-readback
  - structured-output-grammar-masks-llguidance
  - sparse-penalties-logit-bias-single-pass
projects:
  - project: hipengine
    status: default
    date: 2026-12-30
    result: >-
      Qwen4-35B on gfx1151, eight concurrent prose requests over HTTP without drafts,
      temperature 0.7 and top_p 0.95: 125.6 to 144.9 tok/s. The draw matched a full sort in
      6,600 comparisons across 150 row configurations.
  - project: hipengine
    status: default
    date: 2027-01-01
    result: >-
      W7900 NemoChonk Nano, four chats × 96 outputs, temperature 0.7, top-p 0.95,
      no drafts: estimating the tail instead of evaluating the full head took decode
      from 88.8 to 123.7 tok/s. Strict still evaluates the full head.
lineage:
  origin: hipEngine's Qwen4 batch runner and host sampler for requests sharing a target pass.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/kernels/hip_gfx1100/quant/gguf_screened_head.py
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-nemochonk-sketched-draws-6B2bKMM8o8g8.md
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/generation/sampling.py
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/generation/row_scores.py
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/kernels/hip_gfx1100/sampling/shortlist.py
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-qwen4-draws-from-likely-tokens-HZZXsL6zcAOE.md
---

## What it does

Use this when the host enforces sampling rules but usually needs only a few scores. A fixed
cutoff discards probability mass. Instead, keep the full logits on the GPU until the host
can tell whether the missing mass matters for this particular random draw.

## How it works

1. On the GPU, reduce each row to its maximum and the sum of `exp((score - max) / T)` at
   temperature `T`. Return the IDs and scores above a weight threshold. hipEngine includes
   weights of at least `exp(-10)` and falls back if more than 2,048 qualify.
2. Process candidates in descending score order with the reference tie break. Subtract
   inspected weights from the total. Allow for reduction error. If a grammar might reject
   every unseen token, the unseen **allowed** weight ranges from zero to the remaining sum.
3. For an unrestricted draw `u` in `[0, 1)`, multiply `u` by both possible extremes of the
   allowed total. If both products land in the same known cumulative interval, return that
   token. For example, with known weights `6, 3` and at most `1` unseen, `u = 0.5` always
   selects the first token. At `u = 0.63`, the outcome depends on the tail. For top-p,
   require both extremes to select the same known nucleus boundary, then draw within it.
   For min-p, also bound the largest unseen weight against the cutoff.
4. If the decision is ambiguous, inspect more candidates or fetch the row. Reuse the same
   draw. Keep unresolved rows alive before another pass overwrites the device buffer.

**When full logits are expensive to compute too**, [NemoChonk](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/docs/KERNELS.md) uses a
[probabilistic screen](<./screened-lm-head-exact-argmax.md>). Simply summing the
estimates of discarded tokens underestimated their weight: low estimates made those
tokens more likely to be discarded. The GPU estimates the tail from a second sign
per weight, adjusts for logit variance and [widens the interval](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/kernels/hip_gfx1100/quant/gguf_screened_head.py) to allow for error.
Keep the head input alive to recompute the full row. The interval is statistical,
so agreement at both ends cannot guarantee the full head's token.

## Results

On [Qwen4-35B, gfx1151](https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-qwen4-draws-from-likely-tokens-HZZXsL6zcAOE.md),
eight concurrent prose requests without drafts rose from 125.6 to 144.9 tok/s over HTTP
at temperature 0.7 and top-p 0.95. The change included the host selection algorithm.
The full-sort comparison matched on 6,600 draws; test your own reduction near boundaries.

On [W7900](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-nemochonk-sketched-draws-6B2bKMM8o8g8.md), at most 4 of 512 draws in generated answers needed the full head
at temperatures up to 1. At 1.5, 208 did. A separate test on real and random text
matched the full head at all 31,104 positions, with 27% falling back.

## Tradeoffs and pitfalls

Penalties that only lower scores preserve the upper bound on unseen tokens. Re-sort the
listed scores, discard any that fell below the original cutoff and widen the mass interval
for unseen penalties. A positive bias can promote an omitted token. Use the full row for
that case, for requested log probabilities or when the list overflows. Renormalizing a
truncated list on overflow silently changes the distribution.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/kernels/hip_gfx1100/quant/gguf_screened_head.py>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/docs/KERNELS.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-nemochonk-sketched-draws-6B2bKMM8o8g8.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/generation/sampling.py>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/generation/row_scores.py>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/kernels/hip_gfx1100/sampling/shortlist.py>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-qwen4-draws-from-likely-tokens-HZZXsL6zcAOE.md>)

## Related techniques

- [Low-precision screened lm_head with exact rescoring of survivors (Q80P bit-planes, INT8 screen)](<./screened-lm-head-exact-argmax.md>)
- [Host sampler candidate truncation (partial selection, logits within 30 T-scaled units of max, one copy per step)](<./host-sampler-candidate-truncation.md>)
- [On-GPU sampling/argmax/top-k so only token ids or small candidate sets cross PCIe](<./gpu-sampling-ids-only-readback.md>)
- [Structured output via llguidance masks computed per row on CPU cores and applied on GPU](<./structured-output-grammar-masks-llguidance.md>)
- [Penalties, logit_bias and grammar masks applied sparsely in one logits pass](<./sparse-penalties-logit-bias-single-pass.md>)

<!-- END GENERATED REFERENCES -->
