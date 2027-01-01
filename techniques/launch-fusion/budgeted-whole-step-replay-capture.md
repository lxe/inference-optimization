---
id: budgeted-whole-step-replay-capture
name: Budgeted whole-step graph replay by remaining transitions and attention mode
category: launch-fusion
secondary_categories:
  - serving-system
  - low-level-gpu
summary: >-
  Capture a whole decode step only if enough steps remain in the same attention mode
  to repay capture. Reuse an existing graph even on short requests; otherwise fall back
  to segmented graphs or HIP. On gfx1151, Qwen4 and Muse Glimmer needed scratch-free
  attention for native PM4 replay. A fixed grid that reads the live length can let
  more steps share one recording.
hardware:
  - AMD Radeon 8060S / Strix Halo (gfx1151, 120 GiB unified memory)
hardware_features:
  - HIP graphs
  - retained PM4 indirect-buffer submission (vendor-AQL packet)
  - per-attention-mode captured graph executables
  - gfx1151 wave32 kernels with zero private scratch
model_features:
  - hybrid GDN plus sparse QSA attention
  - dense-to-sparse attention mode transition
  - single-slot autoregressive decode
  - stateful KV, GDN and index/pool state
models:
  - Qwen4-35B-A3B (UD-Q4_K_XL)
  - Muse Glimmer 1.5 30B (UD-Q4_K_XL)
  - Qwen3.8-Flash-Next UD-Q4_K_XL
bottleneck: latency/launch
related:
  - cuda-graph-per-decode-step-shape
  - retained-pm4-graph-submission
  - fixed-fragment-index-scratch-free-attention
  - direct-launch-vs-segmented-graph-single-slot
  - pm4-capture-metadata-kernarg-slab
  - graph-replay-safe-flags-and-dependency-counters
  - cuda-graph-lifetime-safety-rules
projects:
  - project: hipengine
    status: default
    date: 2026-12-20
    result: "gfx1151 Qwen4-35B-A3B UD-Q4_K_XL single-slot AR, BF16 KV, context 4352, prefix cache and MTP off, 129 outputs: request medians segmented -> retained 2876 -> 2584 ms (code 512), 3109 -> 2821 ms (English 1024), 4282 -> 3991 ms (Japanese 4096), 4284 -> 3980 ms (mixed 4096); 24/24 timed pairs improved, 50/50 greedy pairs exact, 3358 gold rows bit-exact state and logits, ΔNLL +0.000088 vs strict, retrieval 16/16"
  - project: hipengine
    status: default
    date: 2026-12-20
    result: "gfx1151 Muse Glimmer 1.5 30B UD-Q4_K_XL, BF16 KV, single slot: warm 1024+65 request median HIP -> PM4 6354.48 -> 6233.21 ms and decode 4743.82 -> 4622.81 ms; 4096+65 request 11439.60 -> 11334.55 ms and decode 4798.54 -> 4679.82 ms; 12/12 warm pairs improved, three production repeats of 3211 gold tokens hashed exact vs strict with zero ΔNLL, retrieval 15/16 both"
  - project: hipengine
    status: rejected
    date: 2026-12-20
    result: "Qwen4-35B-A3B gfx1151 capture on the first eligible transition regardless of remaining budget: fresh 92+9 ABBA 475.82 -> 624.29 -> 619.21 -> 495.01 ms, paying cold capture on a short request; rejected in favor of the 96-transition budget"
  - project: hipengine
    status: rejected
    date: 2027-01-01
    result: >-
      Flash-Next on gfx1151: recording draft checks at load added 10 s and saved
      little per check. Plain steps kept their recordings.
lineage:
  origin: "Built in hipEngine to reuse the existing single-slot whole-step PM4 replay path on gfx1151 without selecting the W7900 split-attention kernel; capture admission and per-attention-mode retention were added after measuring capture cost against request lifetime."
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/commit/3d8d5e0c09
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-qwen4-layer-graphs-off-S2QORrxAQ8mk.md
    - https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-flash-next-check-graphs-EGhnS5DVFkZR.md
    - https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-flash-next-recordings-tpSwg9zpNg9Q.md
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/8a564e5e6dbd18ed1e1fb29ef4258744da092603/hipengine/runtime/qwen4_exp_step_replay.py
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/EXPERIMENTS.md
---

## What it does

A single-slot decode step is a long sequence of small kernels. Capturing the whole step into one graph makes replay a single submission, but capture and native lowering are expensive, and the kernel sequence changes when the model switches attention mode. Paying that cost on a request that is about to finish loses time; refusing it on a long request leaves a measured replay win on the table.

Record when `expected replays × saving per replay > capture cost`. Count reuses across
requests if the recording survives them. Once it exists, even a short request can use it.

## How it works

**Single-slot policy in the original measurements:**

- **Budget by remaining transitions in the current mode.** For Qwen4, the remaining count is the admitted request end minus the current position, capped by the dense-attention boundary when the request is still dense: `(end if sparse else min(end, dense_limit)) - position`. The requested end is used, not the page-rounded pool capacity. Qwen4 requires 96 eligible transitions for a new capture; Muse Glimmer requires 32 remaining transitions in its current attention mode (its short/long split config changes at 2048 tokens).
- **Capture mode must be uniform and ready.** Capture is considered only when the cursor matches the step position and every index state agrees on dense or sparse attention. A new request first publishes its slot bindings through a normal step, and a pooling backlog from import or the dense-to-sparse transition also requires normal steps, so those steps stay segmented.
- **One executable per attention mode.** The replay owner keeps a persistent transport context and one captured generation per `(attention mode, policy)` key. A matching retained graph ignores the capture floor and is reused by short requests. On Muse Glimmer, if HIP ran first for a short request, the source capture is retained until a later native upgrade, a mode change or close; crossing the short-to-full attention threshold retires the old executable before recapturing but keeps the native queue.
- **Scratch-free attention is a prerequisite for PM4.** The retained PM4 path refuses private segments, scratch and dynamic call stacks. Muse Glimmer's shared attention kernel had used 64 bytes of scratch per work item on all 52 layers because of dynamic probability-fragment indexing; selecting the same values at fixed even/odd fragment indices removed the allocation and left zero scratch across the 526-dispatch decode step. See [fixed-fragment-index-scratch-free-attention](<../attention-kernels/fixed-fragment-index-scratch-free-attention.md>).
- **Fallbacks stay explicit.** Qwen4 keeps segmented request-owned graphs when the budget is unmet or no ordered single-slot workspace is available. Muse Glimmer keeps HIP for `strict` and for an explicit `HIPENGINE_SUBMISSION_TRANSPORT=hipgraph`. Only automatic selection may fall back on native inspection failure, and a failed native launch is never retried against possibly modified KV.
- **Capture cost is charged once per graph lifetime.** Qwen4's cold capture costs about 74 decode steps; Muse Glimmer's prototype native capture cost 110.44 ms versus 77.03 ms for HIP, with warm decode saving 1.96 ms per step. The budget is an upper bound on remaining work: early EOS or cancellation can still make a long request pay more for capture than it saves.

**Make more steps share a recording.** [Later Qwen4 serving code](https://github.com/shisa-ai/hipEngine/commit/3d8d5e0c09) divides each
row's index blocks among at most 256 workgroups. They stop at the live context length,
so a longer context needs neither another recording nor a full-window scan for short
requests. Recording cost an extra 32 ms and saved 1.8 ms per reuse. The server recorded
common widths up to eight rows at startup and waited for 16 uses of other shapes.

**Time the fallback too.** [Qwen4](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-qwen4-layer-graphs-off-S2QORrxAQ8mk.md) stopped recording individual layers where it could
record whole passes. At eight rows the first pass fell from 85 to 26 ms and later
passes from 27 to 26 ms.

**Budget each verification width separately.** [Flash-Next on gfx1151](https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-flash-next-check-graphs-EGhnS5DVFkZR.md) often checked
a different number of drafts each pass. Capturing every layer at a new width took
240–400 ms to launch a check versus 17 ms at a known width. Disabling layer graphs
only for checks raised MTP throughput from 49.0 to 68.4 tok/s on four concurrent
code requests with 96 output tokens each. Plain steps kept their layer graphs in
this test. A [later comparison](https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-flash-next-recordings-tpSwg9zpNg9Q.md) replaced those with whole-step recordings but left
checks unrecorded: at 16 rows, replay took 104.5 ms versus 101.8 ms for individual launches.

## Why it fits the hardware and the model

On the gfx1151 APU, decode at one slot is sensitive to submission overhead, and the whole-step graph turns the step into one retained PM4 vendor-AQL packet on top of the existing HIP graph capture frontend. Qwen4-35B-A3B has a 40-layer hybrid GDN/QSA MoE decoder with a 16-head ordered workspace, so its single-slot path can capture the whole step without switching to the W7900 split-attention kernel. Its attention mode changes once from dense to sparse, which is why the budget and the retained graph are keyed per mode. Muse Glimmer 1.5 has 52 shared-attention layers over contiguous BF16 KV and a short/long attention split; once its attention is scratch-free, a 32-transition budget leaves room above the measured capture-versus-replay crossover.

The original Qwen4 comparison used per-layer graphs as its control. Muse Glimmer
used a HIP graph with the same kernels as the native replay path.

## Results

**Qwen4-35B-A3B UD-Q4_K_XL on gfx1151**, ROCm 10.2.0, BF16 KV, one slot, context 4352, prefix cache and MTP off, greedy, 129 outputs ignoring EOS. Two sessions, one warmup and three measured pairs per prompt, reversed arm order in the second session; medians in milliseconds:

| Prompt | Request, segmented -> retained | Decode, 128 transitions |
| --- | ---: | ---: |
| code 512 | 2876 -> 2584 | 2616 -> 2325 |
| English 1024 | 3109 -> 2821 | 2662 -> 2374 |
| Japanese 4096 | 4282 -> 3991 | 2821 -> 2519 |
| mixed 4096 | 4284 -> 3980 | 2821 -> 2516 |

All 24 timed pairs improved, and all 50 pairs matched greedy IDs including warmups and 18 natural and held-out prompts. The run recorded 6,350 native launches with no fallback. With no dense graph yet, a 97-token budget stayed segmented; at 98 the capture followed the first transition, and a 1024+98 request took 2368 ms between two segmented controls of 2467 and 2472 ms. A quality-gate run over 3,358 gold rows matched segmented production bit-for-bit on logits and live KV, GDN, PLE and pooled index state, with mean ΔNLL +0.000088 nats/token against strict and retrieval 16/16 in both. A separate test crossed the attention boundary from 2045 tokens and reused the sparse graph on a 4096-token prompt and four 8K/16K retrieval prompts: 381 rows per repeat, three exact repeats, 1,089 native launches.

**Muse Glimmer 1.5 30B UD-Q4_K_XL on gfx1151**, ROCm 10.2.0, BF16 KV, one slot, context 4352, prefix cache and speculation off, greedy, fixed outputs. Interleaved HIP versus default (budgeted PM4) sessions, one warmup and three measured pairs per prompt; medians in milliseconds:

| Prompt + outputs | Pairs | Request, HIP -> default | Decode, HIP -> default |
| --- | ---: | ---: | ---: |
| 92+9, warm reuse | 3 | 842.02 -> 827.21 | 588.00 -> 573.25 |
| 1024+65, both prompts | 6 | 6354.48 -> 6233.21 | 4743.82 -> 4622.81 |
| 4096+65 | 3 | 11439.60 -> 11334.55 | 4798.54 -> 4679.82 |

All 12 warm pairs improved and all 20 timing pairs matched greedy IDs. The initial 92+9 and 512+32 requests stayed on HIP; 512+33 upgraded the retained capture, and 2045+41 crossed the split threshold with all 40 steps on PM4. The kernel fix alone left HIP graph speed flat (1024+33 warm median 3978.37 -> 3979.12 ms); PM4 replay reduced it to 3917.35 ms. The quality gate matched strict on every hash across three production repeats of 3,211 gold tokens, with zero mean and per-category ΔNLL and 15/16 retrieval answers on both paths (same miss). All 12 operator cases matched the previous kernel, with max relative L2 0.001710 and max absolute error 0.006588 against float64.

## Tradeoffs and pitfalls

- **Do not transfer the budget to graphs rebuilt per request.** The 96-transition and 32-transition floors are tied to a retained graph lifetime where capture is paid once. A graph captured per request has a different lifetime and must measure its own capture cost and crossover.
- **The budget is an upper bound.** Early EOS or cancellation can still leave a long request paying more for capture than it saves. Short requests should reuse a resident graph or stay on the segmented/HIP path.
- **Mode transitions need normal steps.** A new request publishes bindings through a normal step, and pooling backlogs at import or the dense-to-sparse transition cannot be replayed by the captured kernel. Those steps stay segmented, so a request can capture slightly later than its nominal budget suggests.
- **Scratch is a hard gate for PM4.** Any new scratch-bearing dispatch in the captured graph re-blocks native submission, and the failure appears as a transport refusal rather than a numerical error. Re-run the scratch census after attention changes and keep the HIP fallback.
- **Fallbacks must fail closed.** Only automatic selection may fall back on inspection failure; an issued native step that fails poisons the slot and is not retried against modified KV. Explicit `HIPENGINE_SUBMISSION_TRANSPORT=hipgraph` remains the rollback lever.
- **The measurement is gfx1151.** The shared Muse attention source also serves gfx1100, and gfx1100 has its own PM4 admission thresholds; these gfx1151 budgets are not portable evidence for another architecture. Muse's strict and production paths matched on tasks, but both passed only two of six 4096-token choice questions and missed the tool check, so that is relative parity rather than a model-reliability claim.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/commit/3d8d5e0c09>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-qwen4-layer-graphs-off-S2QORrxAQ8mk.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-flash-next-check-graphs-EGhnS5DVFkZR.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-flash-next-recordings-tpSwg9zpNg9Q.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/8a564e5e6dbd18ed1e1fb29ef4258744da092603/hipengine/runtime/qwen4_exp_step_replay.py>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/EXPERIMENTS.md>)

## Related techniques

- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<./cuda-graph-per-decode-step-shape.md>)
- [Retained PM4 indirect-buffer submission for captured HIP decode graphs](<./retained-pm4-graph-submission.md>)
- [Static WMMA fragment indexing to avoid per-thread scratch](<../attention-kernels/fixed-fragment-index-scratch-free-attention.md>)
- [Direct launches instead of per-layer graph segments for single-slot decode](<./direct-launch-vs-segmented-graph-single-slot.md>)
- [Caching graph inspection metadata, kernargs and DSO identity for PM4 capture](<./pm4-capture-metadata-kernarg-slab.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<./graph-replay-safe-flags-and-dependency-counters.md>)
- [CUDA graph capture and lifetime safety rules](<./cuda-graph-lifetime-safety-rules.md>)

<!-- END GENERATED REFERENCES -->
