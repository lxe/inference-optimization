---
id: zero-extra-row-in-row-branch-verify
name: "Zero-extra-row in-row branch verification with a Triton expected-gain gate"
category: speculative
secondary_categories:
  - attention-kernels
  - launch-fusion
summary: "Instead of widening speculative verification beyond 8 rows (which costs +10.5% step time
  per extra row at 32 users), trade the last two low-survival chain drafts on uncertain steps for a
  2-token rank-2 side branch inside the same fixed 8-row verify block, selected by a closed-form
  expected-gain gate over the drafter's lattice. Fusing bookkeeping and gating into 3 Triton kernels
  slashed host overhead 5.2x (1.05 -> 0.20 ms/step) and gate GPU latency 40x (187 -> 4 us),
  delivering +4.5% to +7.7% accepted length and +4.0% / +3.0% / +2.7% / +0.8% throughput at 1 / 4 /
  16 / 32 users on 8x H200."
hardware:
  - "8x H200 SXM (sm_90a) NVLink node"
  - "H200 SXM (sm_90a)"
hardware_features:
  - "CUDA graphs"
  - "fused Triton gate and bookkeeping kernels"
  - "custom FP8 prefix+tree-mask verify attention"
models:
  - "Muse Spark Open 816B-A42B NVFP4 + Muse-Spark-Open-DFlash2 drafter"
model_features:
  - "DFlash2 block-diffusion drafter (block size 8 = 1 anchor + 7 drafts, top-16 lattice)"
  - "greedy verification"
  - "hybrid 16 full-attention + 46 SWA layers"
bottleneck: latency/launch
related:
  - token-tree-verification
  - dflash-block-diffusion-drafter
  - dflash-candidate-selector-markov-walk
  - verify-window-by-batch-size
  - custom-paged-verify-attention-dflash
  - drafter-only-changes-under-greedy-verify
  - prompt-lookup-ngram-drafting
projects:
  - project: other:sudhendra-okc-2026
    status: adopted
    date: 2026-11-19
    result: "8x H200 same-container A/B (v2 Triton bookkeeping vs chain-7): throughput +4.0% /
      +3.0% / +2.7% / +0.8%, median per-user rate +3.3% / +5.8% / +5.4% / +5.5%, mean accepted
      length +7.7% (3.295 -> 3.549 at bs 1), +7.1% (3.682 -> 3.945 at bs 2-4), +7.2% (3.629 ->
      3.889 at bs 5-16), and +4.5% (3.755 -> 3.925 at bs 17-32), memory -4.50 GB vs stock; Triton
      kernels cut host bookkeeping 1.04-1.05 -> 0.19-0.20 ms/step and in-graph gate 145-187 ->
      3.7-4.0 us; official judge c32 check 2.960x (accept 4.70, KL 0.052/0.017, agreement
      0.95/0.98)"
lineage:
  origin: "Original fixed-budget (8-row) in-row branching topology, closed-form expected-gain gate,
    and 3-kernel Triton bookkeeping implementation for DFlash2 speculative decoding in SGLang during
    the Open Kernel Challenge 2026 serving track; builds on block-diffusion drafting (DFlash) and
    tree verification concepts (DDTree)."
  credit:
    - "Sudhendra Kambhamettu (@Sudhendra)"
  confidence: high
  source_urls:
    - https://github.com/Sudhendra/open-kernel-challenge-2026
    - https://arxiv.org/abs/2602.06036
    - https://arxiv.org/abs/2604.12989
---

## What it does

Adding extra verify rows to build a speculative token tree works well at batch size 1, where target decode is weight-bound, but breaks down at high concurrency: on 8x H200 serving Muse Spark Open at 32 users, every added verify row costs roughly **+10.5% step time** while returning only ~0.10 extra accepted tokens, and 2-block (16-row) DFlash lost **-0.4% to -14.5%** (`p_block1_full = 0.11`, block 2 adding only **0.00–0.89** tokens).

Zero-extra-row in-row branch verification keeps the target verify block strictly fixed at **8 rows per request** across all batch sizes (zero extra GEMM/MoE rows, zero additional CUDA graph shapes, zero extra KV peak). On steps where the drafter's own probability lattice shows an uncertain early position and low survival to the end of the 7-draft chain, the worker replaces chain drafts 6 and 7 with a **2-token rank-2 side branch** placed in rows 6 and 7, verified in the same 8-row pass with a lightweight tree mask. Because verification remains greedy, outputs stay lossless while accepted length rises across every concurrency from 1 to 32 users.

## How it works

1. **Fixed 8-row branch layout.**
   - *Ungated (chain-7):* rows `0..7` hold `[anchor, d1, d2, d3, d4, d5, d6, d7]` at sequential positions `p..p+7` with standard causal attention.
   - *Gated (5+2 in-row branch at fork position `e in {1, 2, 3}`):* rows `0..5` hold the truncated chain `[anchor, d1..d5]` at positions `p..p+5`; rows `6..7` hold the rank-2 alternative token and its best continuation `[b_e, b_{e+1}]` at duplicated positions `p+e, p+e+1`.
   - *Tree attention mask:* chain rows `0..5` never attend to rows `6..7`; branch rows `6..7` attend to the committed KV prefix, chain rows `0..e-1`, and themselves causally.
2. **Closed-form expected-gain gate (request-local, greedy, load-independent).** Inside the captured draft graph, read the drafter's own lattice `scores[bs, 7, 16, 16]` and compute:
   - Cumulative survival along the top-1 chain: `surv_k = prod_{j<=k} p_j`
   - Expected gain of placing a 2-token rank-2 branch at `e in {1, 2, 3}`: `gain_e = surv_{e-1} * q2_e * (1 + c1_e)`
   - Expected tail loss from dropping chain drafts 6 and 7: `loss = surv_6 + surv_7`
   - Activate the branch at `argmax_e gain_e` if and only if **`gain_e - loss > -0.3`** (the `-0.3` threshold corrects raw softmax miscalibration in the drafter's probabilities).
3. **Three fused Triton kernels to eliminate bookkeeping overhead.**
   - `_pick_kernel` (inside the captured draft graph): evaluates the expected-gain gate and emits the branch fork index and candidate tokens in **3.7–4.0 us**.
   - `branch_layout`: packs positions, token IDs, and tree-mask metadata for the 8-row verify step.
   - `branch_accept`: checks target greedy argmax against both the chain and branch paths; on a branch win, commits the winning path with an **index-only `req_to_token` slot swap** instead of copying KV-cache tensors.
4. **Fused verify attention.** A custom FP8 verify prefix kernel handles the committed KV prefix across all 62 layers while a suffix/correction kernel applies the 8-row tree mask and merges partials.

## Why it fits the hardware and the model

At 16–32 concurrent users on an 816B MoE model, expanding verify width pushes the batch into compute- and expert-routing-bound regimes where extra rows cost far more than they return. Keeping verify width pinned at 8 rows ensures the target model executes the exact same dense GEMMs, MoE tile shapes, and CUDA graphs whether a request uses chain-7 or a 5+2 branch. The only net cost is the gate, bookkeeping, and 8-row suffix mask—which must be kept under ~0.2 ms/step so the +4.5% to +7.7% acceptance gain converts into wall-clock speedup at every concurrency.

## Results

**Offline pricing (20,520 recorded anchors across 341 requests):**

| Gate / Topology | Firing Rate | Tokens/Step vs Chain-7 | Notes |
|---|---|---|---|
| Initial margin heuristic (`margin < 0.49`, 5+2) | 62% of steps | **+3.27% to +3.88%** | +1.80% free-mask score estimate |
| **Expected-gain gate (`gain_e - loss > -0.3`, 5+2)** | **70% of steps** | **+4.48%** (**+1.10%** `[+0.92, +1.26]` over margin rule) | Adopted |
| Chain's own continuation on branch | — | **-1.21%** vs expected-gain 5+2 | Ruled out |
| 6+1 rank-2 only | — | **-0.85%** vs expected-gain 5+2 | Ruled out |
| 4+3 split | — | **-0.27%** vs expected-gain 5+2 | Ruled out |
| Branching on prompt-lookup override steps | — | **-0.17%** | Ruled out (keep chain on prompt-lookup overrides) |

**Microbenchmark: v1 PyTorch ops vs v2 fused Triton kernels (1x H200 SXM):**

| Component | v1 (PyTorch ops) | v2 (3 fused Triton kernels) | Speedup |
|---|---|---|---|
| Worker host bookkeeping (bs 1 / 4 / 16 / 32) | **1.04–1.05 ms/step** | **0.19–0.20 ms/step** | **5.2x** |
| In-graph gate (500 replays, bs 1 / 4 / 16 / 32) | **0.145 / 0.155 / 0.167 / 0.187 ms** | **0.0037–0.0040 ms** | **~40x** (0 mismatches on 1,696 rows) |

**End-to-end 8x H200 SXM same-container A/B (v2 Triton branch vs chain-7, token-ID client):**

| Concurrency | Throughput Delta | Median Per-User Rate Delta | Mean Accepted Length (Chain-7 -> Branch) |
|---|---|---|---|
| 1 user (bs 1) | **+4.0%** | **+3.3%** | **3.295 -> 3.549 (+7.7%)** |
| 4 users (bs 2–4) | **+3.0%** | **+5.8%** | **3.682 -> 3.945 (+7.1%)** |
| 16 users (bs 5–16) | **+2.7%** | **+5.4%** | **3.629 -> 3.889 (+7.2%)** |
| 32 users (bs 17–32) | **+0.8%** | **+5.5%** | **3.755 -> 3.925 (+4.5%)** |

Peak GPU memory stayed **4.50 GB under stock**. An official 32-user judge check with the Triton expected-gain gate reached **2.960x** (acceptance **4.70**, KL **0.052/0.017**, agreement **0.95/0.98**), and the mechanism shipped in the final verified **3.073x** stack.

## Tradeoffs and failure modes

- **Python/PyTorch glue can erase the entire tree gain.** The first implementation (v1) used ~70–90 small PyTorch ops for branch bookkeeping and gating, adding **+0.55–0.75 ms/step** on 8 GPUs and collapsing net throughput to **0.0 ± 0.8%** despite healthy acceptance gains. Fusing gating, layout, and accept into 3 Triton kernels (plus index-only KV slot swapping) was essential to make the technique net-positive across all concurrencies.
- **Do not branch on prompt-lookup override steps.** When deterministic prompt-lookup n-gram matching overrides the drafter with a high-confidence verbatim continuation, replacing tail positions 6–7 with a side branch hurt acceptance (**-0.17%**); keep chain-7 on prompt-lookup steps.
- **Requires a lattice-capable drafter and tree-mask-aware verify attention.** The closed-form expected-gain gate needs per-position top-2 probabilities and conditional continuation probabilities (`scores[bs, 7, 16, 16]`), which block-diffusion drafters like DFlash2 expose natively but single-token chain drafters do not.
- **Miscalibration offset needs calibration per drafter.** The `-0.3` threshold in `gain_e - loss > -0.3` compensates for DFlash2's raw probability calibration and should be verified offline on recorded anchors when moving to another drafter.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Sudhendra/open-kernel-challenge-2026](<https://github.com/Sudhendra/open-kernel-challenge-2026>)
- [DFlash: Block Diffusion for Flash Speculative Decoding](<https://arxiv.org/abs/2602.06036>)
- [Accelerating Speculative Decoding with Block Diffusion Draft Trees](<https://arxiv.org/abs/2604.12989>)

## Related techniques

- [Token-tree verification over drafter top-k (DDTree)](<./token-tree-verification.md>)
- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [DFlash2 candidate-selector Markov walk over top-16 candidates](<./dflash-candidate-selector-markov-walk.md>)
- [Verify block width chosen by running batch size](<./verify-window-by-batch-size.md>)
- [Custom paged verify attention replacing stock FA3 for DFlash block verify](<../attention-kernels/custom-paged-verify-attention-dflash.md>)
- [Drafter-only changes are lossless under greedy verification](<../methodology/drafter-only-changes-under-greedy-verify.md>)
- [Prompt-lookup (n-gram) speculative drafting](<./prompt-lookup-ngram-drafting.md>)

<!-- END GENERATED REFERENCES -->
