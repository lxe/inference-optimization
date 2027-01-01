---
id: one-pass-verification-and-mask-drafting
name: Verify one proposal and draft the next with a row-selective adapter
category: speculative
secondary_categories:
  - prefill-batching
  - launch-fusion
summary: >-
  Combine verification and drafting in one target pass. Apply a low-rank adapter only to
  mask rows that predict future tokens. Keep those rows invisible to verification, then
  discard predictions for positions the target has already settled.
hardware:
  - Radeon 8060S (gfx1151)
hardware_features:
  - INT8 matrix products
  - fixed-width graph replay
model_features:
  - mask-token drafting with a trained LoRA adapter
  - tree attention with per-row positions
models:
  - Muse Glimmer 1.5 30B UD-Q4_K_XL
bottleneck: memory bandwidth
related:
  - token-tree-verification
  - dflash-block-diffusion-drafter
  - coarse-block-int8-activation-quant
  - drafter-choice-and-draft-depth
projects:
  - project: hipengine
    status: opt-in
    date: 2026-12-31
    result: >-
      Glimmer 1.5 on gfx1151, ten greedy chat prompts, 256 output tokens in fast mode:
      SoloSpec used 14.94 GiB at 27.7 tok/s versus DFlash2's 16.47 GiB at 46.8 tok/s.
      Memory is process GPU usage after the run at 2,048 context, not peak allocation.
lineage:
  origin: >-
    NVIDIA's SoloSpec one-pass schedule. hipEngine combines a Glimmer adapter with its
    INT8 tree verifier and reuses the quantized inputs of the base projections.
  credit:
    - NVIDIA Research (SoloSpec)
    - oneiron-dev (Glimmer adapter)
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://nvlabs.github.io/SoloSpec/
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/runtime/muse_glimmer.py
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/generation/muse_glimmer_solospec.py
    - https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/docs/model-cards/MODEL-MUSE-GLIMMER-1.5.md
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/tests/test_live_muse_glimmer_solospec.py
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2026-12-31-glimmer-solospec-one-pass.md
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2026-12-31-glimmer-solospec-first-draft-row.md
---

## What it does

When reading target weights dominates a small verification batch, extra rows can cost
less than a separate drafting pass. [SoloSpec](https://nvlabs.github.io/SoloSpec/) uses a trained low-rank adapter
(LoRA) to turn those rows into a drafter. The next proposal starts before the current
one is accepted, so some of its predictions will already be obsolete.

## How it works

1. **Partition the rows.** In the usual Glimmer tile, seven rows hold the root and its
   [proposal tree](<./token-tree-verification.md>), and nine mask rows predict positions
   1 through 9 after the root. Tree positions follow depth, not physical row number.
2. **Separate visibility.** Both groups read the committed prefix. A verifier row can
   also see itself and its ancestors. Mask rows see each other and the leading chain,
   never the alternative branches. Match the adapter's training mask.
3. **Apply the adapter only to the mask rows.** [Glimmer](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/runtime/muse_glimmer.py) reuses the INT8 activation
   buffer for the low-rank products before another projection overwrites it. Add the
   corrections to the draft rows of Q, K, V and the attention output. Merging the
   adapter into the base weights would change the verifier too.
4. **Advance by the accepted path.** Draw only along the target's path, compact its KV
   and keep the target's next token as the new root. If the path contains the root
   and two accepted proposals, the target has settled positions 1, 2 and 3. [Start the
   next proposal](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/generation/muse_glimmer_solospec.py) at prediction 4. Never commit mask rows.

## Results

On [ten greedy chats](https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/docs/model-cards/MODEL-MUSE-GLIMMER-1.5.md), the 224 MiB adapter used less GPU memory than DFlash2.
At 256 output tokens, SoloSpec reached 27.7 tok/s versus 46.8 for DFlash2. Its passes
were shorter (82.5 versus 94.7 ms) but delivered only 2.28 versus 4.43 tokens each.
Plain decoding reached 12.7 tok/s over **32 output tokens**. That shorter control
cannot establish a matched speedup: SoloSpec accepted longer runs early in an answer.

## Tradeoffs and pitfalls

- **An unused prediction can still affect later ones.** [Replacing the first mask row](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2026-12-31-glimmer-solospec-first-draft-row.md)
  with another check looked faster in replay but reduced live throughput from 27.7 to
  26.7 tok/s. The other mask rows had attended to it.
- **Test verifier isolation.** Put wrong siblings beside the correct chain and compare [checked logits](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/tests/test_live_muse_glimmer_solospec.py)
  against single-row verification. Glimmer matched that INT8 reference, which can
  itself differ from ordinary decoding. The adapter did not undergo a separate task battery.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA Research](<https://nvlabs.github.io/SoloSpec/>)
- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/runtime/muse_glimmer.py>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/generation/muse_glimmer_solospec.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/docs/model-cards/MODEL-MUSE-GLIMMER-1.5.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/tests/test_live_muse_glimmer_solospec.py>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2026-12-31-glimmer-solospec-one-pass.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2026-12-31-glimmer-solospec-first-draft-row.md>)

## Related techniques

- [Token-tree verification over drafter top-k (DDTree)](<./token-tree-verification.md>)
- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [Int8 decode activations with one scale per 256 values](<../numerics/coarse-block-int8-activation-quant.md>)
- [Drafter choice before draft width on three MI50s and a Radeon 8060S](<./drafter-choice-and-draft-depth.md>)

<!-- END GENERATED REFERENCES -->
