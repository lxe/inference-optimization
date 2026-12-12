---
id: deterministic-fixed-order-reductions
name: Deterministic fixed-order reductions instead of float atomics
category: numerics
secondary_categories:
  - gemm-gemv
  - moe
  - multi-gpu
  - methodology
summary: Replace float-atomic split-K, scatter-add and expert-combine sums with per-slice partials
  added in a fixed order (and break score ties by a stable key), so runs, devices, CUDA graphs and
  eager execution give bit-identical results and near-tied MoE routing stops flipping from run to
  run.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - V100-SXM2-32GB (sm_70)
  - MI325X (gfx942)
  - AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM)
  - i7-12700K
hardware_features:
  - float atomicAdd
  - split-K workspaces
  - last-CTA counters
model_features:
  - near-tie top-k MoE routing
  - shared expert
  - replicated residual state across GPUs
  - greedy serving path at temperature 0 with top_p 1
models:
  - "Qwen4-35B-A3B"
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen3.8-Flash-Next
  - unknown
bottleneck: quality
related:
  - "hyper-connection-fusion"
  - batch-invariant-gemm-numerics
  - in-gemm-last-cta-split-k-reduce
  - head-parallel-attention-mode
  - deterministic-multiblock-argmax-lowest-index
  - exact-spec-batch-invariant-verify
  - online-learned-expert-tiering
  - explicit-fma-chains-rounding-match
  - teacher-forced-ab-decode-timing
projects:
  - project: q4x
    status: default
    date: 2026-12-11
    result: "With 16-token chunks, teacher KL ranged from 0.1483 to 0.1672 before fixed-order reduction. Repeated runs at the same width then agreed."
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: identical requests no longer diverge at near ties on Qwen3.8-27B GGUF; no throughput cost
      reported
  - project: volta
    status: default
    date: 2026-10-22
    result: "head-parallel mode: all 8 V100s hold the same residual and expert picks (hash-checked); one
      session 20.9 -> 18.1 ms per step (47.5 -> 55 tok/s), KL 0.131"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: device-driven MoE exchange bit-identical to the host-synchronous path, and CUDA graphs
      bit-identical to eager
  - project: dsx
    status: opt-in
    date: 2026-10-24
    result: traced run-to-run adaptive-cache drift (mean KL 0.000100, 15,384,316 changed F32 values) to
      equal-score evictions; AMD build's float atomics give KL 0.049 vs 0.047 on two runs
  - project: muse-serving
    status: rejected
    date: 2026-11-16
    result: balanced-tree slot combine killed on a cancellation fixture (sequential 0 vs balanced
      5.96e-8); slot-ordered variant killed on one differing element; both before timing
  - project: other:project-maya
    status: rejected
    date: unknown
    result: "Serving path, model variant unknown, one 84-token prompt at temperature 0, 200 tokens,
      80 requests: 62 distinct answer texts (41 of the 48 measured); spread 1.02% median within one
      trajectory vs 17.28% across trajectories (19.12-22.68 ms/token). No reduction change; the
      result is a text_md5 gate that rejects unmatched A/B pairs"
lineage:
  origin: original to these projects; each found it from its own reproducibility failures (no outside
    source cited in commits, docs or transcripts). Fixed-order split-K reduction is a standard
    technique in GEMM libraries (for example cuBLAS's deterministic modes). The trajectory-gate
    measurement is original to the project's Maya serving path and followed a process-to-process
    A/A sweep that could not be reproduced.
  credit:
    - the project team
    - Claude (pocket-engine; Volta Main and dsx sessions)
    - qfnx agent swarm
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

> Drafted by an AI agent (DeepSeek V4.1 Flash, build 1017) from measured results; every number
> is traceable to the source data, and a human reviewed the text before submission.

## What it does

Float addition is not associative, so a sum's last bits depend on the order of its terms. `atomicAdd` on floats
commits in whatever order the CTAs arrive, which changes from run to run. In a dense model that shows up as tiny
logit noise. In a MoE model it changes behavior: router scores for the 6th and 7th expert are often within 1e-4
or 0.002 of each other, so a last-bit difference swaps which expert runs, and from that point the hidden state and
the generated text differ. The fix is to make every reduction deterministic: each split or source writes its own
partial result, and one pass adds the partials in a fixed index order. Where a choice depends on comparing equal
scores (cache eviction, argmax), break the tie by a stable key.

The guarantee has two levels. Bit-identical arithmetic keeps a fixed token sequence at the same numbers, which is
what the sections above deliver. It does not make a serving path reproduce its own token sequence: greedy decoding
is a chain of argmax choices, and any position where two candidates are within the accumulated error can send the
answer down a different branch. Measured on one production serving path (below): 80 requests with the same 84-token
prompt at temperature 0 and top_p 1 produced 62 different 200-token answers. From the first differing token the
requests no longer do the same work, so a timing A/B between two builds is then comparing two different token
sequences rather than two builds. The technique therefore has a second half: a gate that keeps only request pairs
whose answer hashes match, and reports the pair as not comparable when none do.

## How it works

**Fixed-order split-K (pocket-engine, qfnx, volta).** A split-K GEMV/GEMM has `Z` slices of the K dimension. Each
slice writes its f32 partial to `workspace[z * M * N + e]`, and a finish step computes
`y[e] = sum_{z=0..Z-1} workspace[z][e]` in a loop over `z`:

- pocket-engine: `qmma` writes partials to a 64 MB `SPLIT_WORKSPACE`; `qmma_finish` sums them in slice order and
  converts to bf16 or writes f32 (commit `[revision omitted]`).
- volta: matmuls take a `zst` stride; K chunk `z` adds into its own copy of Y at `Y + z * zst`, then `vsum_z` sums
  `z` in order. The default dense path still uses atomics; the fixed-order mode is used where bit identity matters.
- qfnx: `gemv_q8r_mma_splitk_det_t8` uses a last-CTA pattern instead of a second kernel. Each CTA writes
  `part[split][8][rows]`, fences, increments a per-tile counter; the CTA that sees `count == gridDim.y - 1` adds the
  splits in index order and resets the counter, so it is safe inside a CUDA graph. qfnx keeps the atomic
  `gemv_q8r_mma_splitk_t8` too and marks it "NOT bit-deterministic". `ops/dense.rs::gemv_q8` picks the
  deterministic 4-way split-K (`SK_SPLITS = 4`, `rows <= 4096`) for long-K matrices (`cols >= 4096`, e.g. out_proj /
  o_proj `[2560, 6144]`, T > 8 run as two halves) and, on the RTX 3090, for few-row matrices at T = 4..8
  (`rows <= 1536`, `cols % 256 == 0`); its doc comment gives 26.95 us for splitk4 vs 34.8-36.8 us for the mma / dp4a
  kernels at T = 4..8. The scratch is shared per `DenseKernels`, so two of these must not run concurrently on
  different streams of one GPU.

**Fixed expert-combine order (qfnx).** MoE outputs are merged per token as `s = fmaf(w, y, s)` from 0 over the
device's own experts in ascending expert id (CSR-style `ent`/`entw`/`ent_cnt` lists), then
`out = ((g0 + g1) + cpu) + shared` across GPU0, GPU1, the CPU tier and the shared expert. The host-synchronous path
uses the same order, so both paths, and graphs vs eager, are bit-identical.

**Replicated state across GPUs (volta head-parallel).** In `--head-parallel` mode every V100 runs every session
with 8 of the 64 attention heads and must then make the same routing decision from its own copy of the residual.
Attention partials are summed in GPU order (`vsum_parts_f`, or the f32 cube all-gather), the router and the Engram
projection add their chunk sums in a fixed order (`zst` + `vsum_z`), and argmax ties go to the lower id.
`VOLTA_HP_CHECK` prints an FNV hash of each GPU's residual stream and last-layer picks every step to prove they
match; `VOLTA_DRAFT_VERIFY` checks drafts the same way.

**Stable tie-breaking (dsx).** dsx's adaptive GPU expert cache evicted residents read from a hash map and sorted by
score alone. Two experts with the same calibration count (4,375) could be evicted in either order; with rank-3 CPU
deferral that turned into a different forward pass. `cache_order.rs` sorts by `(score, layer, expert)` when
`DSX_ADAPT_STABLE=1`, with a unit test that permutes equal-score inputs and checks the victim never changes.

**Trajectory gate and noise audit (maya).** The serving path logs the MD5 of the full answer text, `ms_tok` and the
per-request counters. An A/B pairs the two arms request by request and keeps a pair only when both produced the same
answer hash; the reported delta is the median over matched pairs, and a run with no matched pair has no result rather
than a wide error bar. The audit that justifies the gate has three steps. First, group `ms_tok` by answer hash and
compare the spread inside a group with the spread across group medians; if the two differ by an order of magnitude,
the variance is content, not the clock. Second, check every field that could produce a bimodal time distribution:
memory clock, shader clock, disk time, CPU time, RAM fetch, VRAM hit rate. Third, only when those are flat, treat
the remaining spread as a property of the work and gate on the hash.

On the measured path the grouping was decisive. Of 80 requests, 62 had distinct answer hashes. The 8 groups that
contained more than one request repeated to a median spread of 1.02% (maximum 1.78%) around their group median.
The 62 group medians ranged from 19.12 to 22.68 ms/token, a 17.28% span, in two modes: about 19.5-19.9 and
21.7-22.9 ms/token, with a stable middle group at 20.69-20.88. No logged counter separated the modes: memory clock
was 1000 MHz in all 80 requests, shader clock ranged 925-1485 MHz with r = +0.23 against ms/token (slow runs at both
ends of the range), disk time was 0.0 ms because the weights came from a RAM disk, CPU time gave r = -0.12, RAM fetch
r = -0.33, promotions r = -0.22, and the VRAM hit rate stayed between 97% and 99%.

A process-level view of the same data hides this. The eight process medians span 8.92% (20.09-22.02 ms/token), which
reads like a measurement noise band; the requests within one answer hash repeat to about 1%. The band was two work
modes, not two measurement conditions.

## Why it fits the hardware and the model

Atomics are attractive because they need no workspace and no second pass, and on most GPUs they are fast enough for
decode-sized outputs. The cost of determinism is one f32 buffer of `Z x output` and either a tiny finish kernel or
a last-CTA epilogue, which is small next to reading the weights. MoE routing is what makes it necessary: top-k
selection is a discontinuous function of the scores, so a dense model's harmless noise becomes a different expert
set. Replicated multi-GPU designs (volta HP) have no other way to keep GPUs in agreement short of broadcasting the
picks.

## Results

| Project | What it fixed | Measured | Conditions |
|---|---|---|---|
| pocket-engine | split-K atomics made identical requests diverge at near ties | determinism restored; no throughput cost reported | Qwen3.8-27B Q4_K_M GGUF on RTX 5090 (54 tok/s single stream in the same commit) |
| volta | GPUs in head-parallel mode must pick the same experts | same bits on every GPU every step; one session 20.9 -> 18.1 ms per step (47.5 -> 55 tok/s, 191 with drafts on code); KL 0.131 | 8x V100-SXM2, DeepSeek V4.1 |
| qfnx | host vs device MoE exchange; graphs vs eager | bit-identical | Qwen3.8-Flash-Next 177B, two-GPU + CPU hybrid engine |
| dsx | adaptive-cache run-to-run drift | repeat run differed by mean KL 0.000100, worst-position KL 0.00707, 15,384,316 changed F32 values; adaptive KL took discrete values 0.1509 / 0.1516 / 0.1578 by cache trajectory | 2x RTX 3090 + CPU, adaptation 8 |
| dsx-amd | float atomics in k-split GEMVs and scatter-adds (not fixed) | KL 0.049 and 0.047 on two runs of the same build (earlier placement 0.051) | MI325X |
| maya | greedy serving path is not deterministic even with fixed-order intent | 62 distinct answers from 80 requests; 1.02% median spread within one answer hash, 17.28% across 62 hashes (19.12-22.68 ms/token), bimodal | AMD Instinct MI50 (gfx906, 32 GB VRAM), model variant unknown, one 84-token prompt, 200 tokens, temperature 0, top_p 1 |

The Maya row is a negative result for arithmetic determinism and a positive one for the gate. Eight processes each
ran ten requests; the 48 measured and 32 discarded warm-ups are all in the 62-hash count. Among the 48 measured
requests 41 hashes were unique, so the within-trajectory estimate rests on 8 repeat groups rather than on a dense
paired sample. The size of the effect is what matters: a 17.28% span between trajectories is larger than most
patches this corpus records, and a process-level A/A would have attributed it to noise.

### Split-K errors amplified by expert routing

In q4x, eight thread blocks accumulated low-rank activations and injection logits with floating-point
atomics. Small differences in these sums could change a top-eight routing decision downstream. Instead,
give each split a separate destination and let the up-projection mixer add slots 0 through 7 in order.
Each producer overwrites its slot, eliminating the old accumulator clear.

On two RTX 3090s with NVFP4 KV and the original 5.20 bpw model, two runs at each fixed width agreed.
Mean teacher KL was 0.151289 at width 1, 0.152820 at width 8 with Q8 exchange and 0.145879 at width
2,048. Treat repeatability within a path and agreement between paths as separate tests. Check the selected
expert IDs near ties before blaming the weight format.

## Tradeoffs and pitfalls

- Deterministic is not the same as batch-invariant. qfnx's deterministic split-K is bit-identical run to run but
  not to the T=1 kernel, because the K order differs; that is why it stays out of `--exact-spec`. See
  [batch-invariant-gemm-numerics](batch-invariant-gemm-numerics.md).
- Fixed-order reductions block some fusions. The volta scout found that fusing a logit bias into a matmul that
  accumulates K chunks atomically computes `((logit + p1) + p2)...` instead of `logit + (p1 + p2 ...)`, which can
  pick a different token on a near tie; the deterministic mode can add the bias last in `vsum_z`.
- Put a cancellation case first in any gate for a reassociated sum. Muse serving's codex-b tested a parallel
  (balanced-tree) combine of the eight MoE expert slots against the sequential FP32 sum; the first fixture was a
  cancellation case where the sequential order gives exactly 0 and the balanced order gives 5.96e-8, so the variant
  was killed before any random test or timing (job 134443, 2026-11-16). A follow-up that kept the additions in slot
  order 0-7 and only parallelized normalization was also killed, at one differing element in the first mixed-route
  8-row case (job 140547).
- pocket-engine's LoRA shrink still uses split-K atomics on purpose; know which kernels are allowed to be
  nondeterministic.
- When spec decode and plain greedy differ, check for near ties before calling it a bug. dsx-amd's DSpark output
  equals plain greedy only up to the first near tie because of atomics.
- Report eval variance across runs when atomics remain; dsx runs exactness checks at `DSX_ADAPT=0` with equal GPU0
  expert counts because adaptive-cache KL varies by trajectory.
- dsx's stable ordering is opt-in and its repeated-run validation was still underway at commit time.
- Ties elsewhere matter too: switchyard's sampler reduces to the lowest vocabulary id on equal logits to match
  PyTorch, because Candle's CUDA argmax could keep a higher id from a lower lane. See
  [deterministic-multiblock-argmax-lowest-index](../sampling/deterministic-multiblock-argmax-lowest-index.md).
- **A reduction fix is not a trajectory fix.** The Maya path had no deterministic contract to begin with, and the
  measurement shows the cost of assuming one: 62 different answers from 80 identical greedy requests. A fixed-order
  reduction fixes the arithmetic of a given token sequence; the sampling chain can still fork one position later.
  Gate on the answer hash, and if it never matches, say the A/B is not comparable.
- **Do not calibrate a decode A/B from process-to-process medians.** The eight Maya process medians spanned 8.92%
  while repeats of one trajectory stayed near 1%; the spread was a mix of two work modes, and any keep rule built on
  it would pass or kill patches by which mode the process happened to land in.
- **The gate needs repeats to be useful.** 41 of 48 measured requests had a unique answer, so only 8 groups carried
  the within-trajectory estimate. Sampling several requests per arm and taking the matched subset is cheaper than
  widening a noise band.
- **A one-sided gate is not a verdict.** Identical text in both arms proves the arms did the same work; it does not
  prove the faster one is correct. Keep the accuracy check separate (see
  [teacher-forced-reference-accuracy](../methodology/teacher-forced-reference-accuracy.md)).

## When not to use

- When the change is meant to alter numerics (quantization, a different reduction order, a new kernel): the text
  cannot match by construction. Use fixed tokens and teacher-forced scoring instead of a hash gate.
- When decoding is sampled at temperature > 0 or with a non-fixed seed: answers never repeat, so the gate has nothing
  to match. Fix the seed and the sampler, or compare distributions rather than texts.
- When the answer cannot be captured whole (streaming cut short, early end-of-turn, client-side truncation): the hash
  covers a prefix whose length differs between arms, and equal hashes stop meaning equal work.
- When the question is prefill or batch throughput at a fixed shape. Those runs do the same arithmetic by
  construction; the trajectory problem belongs to autoregressive decode.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Hyper-connection (HC) mix and combine fusion](<../model-specific/hyper-connection-fusion.md>)
- [Batch-invariant GEMM numerics (fixed shapes, pinned algorithms)](<./batch-invariant-gemm-numerics.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<../gemm-gemv/in-gemm-last-cta-split-k-reduce.md>)
- [Head-parallel mode: every GPU runs every session with a slice of attention heads](<../multi-gpu/head-parallel-attention-mode.md>)
- [Multi-block vocabulary argmax with (value, lowest index) total order](<../sampling/deterministic-multiblock-argmax-lowest-index.md>)
- [Exact-speculation mode: verify rows bit-identical to T=1 decode](<../speculative/exact-spec-batch-invariant-verify.md>)
- [Online-learned expert tiering with persisted placement](<../moe/online-learned-expert-tiering.md>)
- [FMA contraction differences and explicit fma chains](<./explicit-fma-chains-rounding-match.md>)
- [Teacher-forced, fixed-placement A/B for numerics-changing changes](<../methodology/teacher-forced-ab-decode-timing.md>)

<!-- END GENERATED REFERENCES -->
