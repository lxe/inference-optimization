---
id: gdn-token-walk-recurrent-prefill
name: Token-walk recurrent GDN prefill kernels (non-chunked)
category: linear-attention-ssm
secondary_categories:
  - prefill-batching
summary: Prefill the gated delta rule token by token with the state held on-chip, splitting a head's
  value columns across blocks and doing state-independent per-chunk prework up front; used where
  tensor-core chunked code is unavailable (Turing) or as an interim kernel before the chunked form.
  On gfx1151, keeping a whole head together let the kernel share query and key loads and
  fuse output normalization.
hardware:
  - Radeon 8060S (gfx1151)
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - B200 (sm_100a)
  - Turing (sm_75), e.g. RTX 2080 Ti
hardware_features:
  - state in registers
  - shared-memory bank-rotated rows
  - warp-subgroup shuffles
  - 16-byte shared loads
model_features:
  - Gated DeltaNet linear attention (128x128 state per value head)
  - 16 key heads, 32 (9B) or 48 (27B) value heads
models:
  - Qwen4-35B-A3B UD-Q4_K_XL
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B (W4A16 AutoRound)
bottleneck: latency/launch
related:
  - gdn-chunked-wy-tensor-core-prefill
  - gdn-two-pass-prep-scan-prefill
  - gdn-keyhead-grouped-recurrent-prefill
  - gdn-decode-register-resident-state
  - gdn-decode-value-column-split
  - gdn-mixed-step-row-split
projects:
  - project: pocket-engine
    status: superseded
    date: 2026-10-12
    result: "RTX 5090 bench-gdn, one 128-token prompt on 27B's 48 heads: 185 -> 61 us; 9B 1,687 -> 1,780
      tok/s at 64 in flight; superseded next day by the chunked tensor-core kernel (53 us)"
  - project: other:hyperqwen
    status: opt-in
    date: 2026-11-08
    result: "Turing (sm_75), Qwen3.8-27B: cold 24k-token prefill 15.7 -> 14.2 s"
  - project: hipengine
    status: default
    date: 2026-12-31
    result: >-
      gfx1151, Qwen4-35B at 852 rows: one workgroup per value head took 447 us versus
      858 us split across groups and 847 us for Loom's chunked recurrence.
lineage:
  origin: pocket-engine's gdn_recurrent_split is original to that project. HyperQwen's Turing kernel
    is adapted from weicj/vLLM-2080Ti-Definitive the tested revision
    (tools/flashqla_sm75_patches/gdn_forward.cu, Apache-2.0), ported into HyperQwen by contributor
    btechnet. hipEngine ported Gufo's GdnPrefillKernel at 7906f0e.
  credit:
    - gufo-org/gufo and shisa-ai/hipEngine contributors
    - project contributors (pocket-engine)
    - weicj (vLLM-2080Ti-Definitive)
    - btechnet (HyperQwen Turing port)
    - syv-ai / mhenrichsen (HyperQwen)
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/kernels/hip_gfx1100/linear_attn/qwen4_exp_gdn_heads.hip
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-31-qwen4-prompt-recurrence-per-head-sImdSigCLjb8.md
    - https://github.com/syv-ai/HyperQwen
    - https://github.com/weicj/vLLM-2080Ti-Definitive
---

## What it does

The gated delta rule can be computed exactly by walking tokens one at a time: `S *= g; d = beta (v - S^T k);
S += k d^T; o = S^T q`. That is what decode does. Using the same per-token walk for prompts avoids the chunked WY
machinery (triangular solve, tensor-core products), at the cost of a sequential dependency of one step per token.
The tradeoff depends on how much work fits in the same kernel:

- **Fused normalization and gates.** On gfx1151, one workgroup per value head beat a
  chunked kernel even at 2,048 rows (1,116 versus 1,903 µs).

- **No usable tensor-core chunked kernel.** On Turing (sm_75) Triton emits no tensor-core code for FLA's chunked
  kernels, so HyperQwen added an opt-in CUDA recurrent kernel.
- **As an interim kernel.** pocket-engine's first prompt path used the decode kernel `gdn_recurrent`, one block
  per (sequence, head), which kept only 48 SMs busy on one long prompt at ~1.4 us per token. `gdn_recurrent_split`
  made the walk 3x faster for a day until the chunked tensor-core kernel replaced it.

## How it works

**pocket-engine gdn_recurrent_split ([revision omitted]).** Four blocks share a head, each owning 32 value columns, with 8
threads per column. Before the walk, the state-independent work for each 16-token chunk (normalized q and k,
beta, decay) is done in parallel and staged in shared memory. The walk itself then needs no block barrier: threads
read keys and queries from shared memory 16 bytes at a time, from rows whose bank mapping is rotated so the 8
threads of different columns do not conflict. The old `gdn_recurrent` did two block-wide reductions and fresh
global loads per token. `gdn_norm` applied the gated norm and FP8 output quantization afterwards. Decoding rows in
the same step kept `gdn_recurrent`'s interleaved state layout, and decode-only steps still used `gdn_recurrent`.

**HyperQwen / weicj sm_75 kernel.** `gdn_forward_kernel<scalar_t, gate_t, state_t, D, COLS, WIDTH>` runs one block
per (value head, sequence), with `cu_seqlens` for varlen batches. A warp is split into subgroups of `WIDTH` lanes;
each subgroup owns `COLS` state columns, and each lane holds `D / WIDTH` rows of those columns in a register array
`state_shard[COLS][rows_per_lane]`. Per token, thread 0 computes `exp(g)` and beta and broadcasts them with
`__shfl_sync`; each lane loads its rows of q and k into registers; column dot products `S^T k` are reduced within
the subgroup with `__shfl_down_sync`; then the state is updated and the output reduced the same way. q and k are
L2-normalized by FLA's `l2norm_fwd` before the call. The Python wrapper only takes this path for FP16 inputs with
head dim 128 on sm_75 and otherwise falls back to FLA's Triton `chunk_gated_delta_rule`.

**[hipEngine on gfx1151](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/kernels/hip_gfx1100/linear_attn/qwen4_exp_gdn_heads.hip).** Four lanes divide a column's 128 keys into slices of 32.
Each lane holds two columns' worth of its slice, so it loads each query and key slice
from shared memory once for two updates. Eight waves cover the head. Keeping all
columns together lets the workgroup normalize and gate the output in the same launch.

## Why it fits the hardware and the model

A token walk is latency-bound: per token, each block does a few dot products of length 128 and a rank-1 update, and
the next token cannot start until it finishes. It wins when there is enough independent work across heads and
sequences to fill the GPU (many short prompts, or 48 heads x several column splits), and when the alternative
cannot use tensor cores. Splitting columns across blocks is valid because the update and output are separable by
value column. Each column's dot products need its full 128 rows, which stay inside one block.
Keeping the whole head together instead saves repeated input loads and allows a reduction across columns
for the output norm.

## Results

| Project | Conditions | Before -> after |
|---|---|---|
| pocket-engine | RTX 5090 bench-gdn, one 128-token prompt, 27B's 48 heads | 185 -> 61 us |
| pocket-engine | RTX 5090, Qwen3.5-9B, 64 requests in flight | 1,687 -> 1,780 tok/s |
| pocket-engine | same case after the chunked tensor-core kernel (f87e5b7, 2026-10-13) | 53 us (superseded the token walk) |
| HyperQwen | Turing (sm_75), Qwen3.8-27B, cold 24k-token prefill | 15.7 -> 14.2 s |

On [Qwen4-35B at 852 rows](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-31-qwen4-prompt-recurrence-per-head-sImdSigCLjb8.md), the recurrence took 447 µs versus 847 µs for Loom's
chunked kernel. Whole-prompt time fell from 350.9 to 339.8 ms. gfx1100 kept Loom.

**Rejected in pocket-engine:** a contiguous-row state layout for decode rows was tried and made the read/write-bound
decode slower (124 -> 139-169 us), so prefill and decode kept separate layouts. Later, a column split of the
chunked scan before the two-pass restructure helped 9B slightly but hurt 27B on H100 (end-to-end 4.45 -> 4.79 s) and
was reverted; the two-pass form made the split work.

## Tradeoffs and pitfalls

- **Separate layouts per path.** Contiguous rows coalesce better for the prefill walk but worse for decode, which
  streams the whole state once per token; keep the decode layout for decode rows.
- **In-place state updates.** The weicj kernel updates its initial state in place. HyperQwen's wrapper copies the
  state to a fresh FP32 tensor first ("Never expose the live Mamba cache or a caller's float32 state to that
  write"); without the copy, a failed or speculative prefill corrupts the cache.
- **Compile before graph capture.** HyperQwen JIT-builds the extension at startup (`load_extension()` before any
  CUDA graph capture) so capture never triggers a compile.
- **Opt-in and narrow.** `VLLM_GDN_SM75=1` only on sm_75, FP16, head dim 128; everything else falls back to FLA.
  HyperQwen also refuses this opt-in together with its multi-prefill checkpoint patch on the SM75 backend.
- **Compare with chunked tensor-core prefill.** pocket-engine replaced the token walk within a day.
  On gfx1151 the fused walk beat the chunked kernel; on gfx1100 hipEngine kept the chunked path.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/kernels/hip_gfx1100/linear_attn/qwen4_exp_gdn_heads.hip>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-31-qwen4-prompt-recurrence-per-head-sImdSigCLjb8.md>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [weicj/vLLM-2080Ti-Definitive](<https://github.com/weicj/vLLM-2080Ti-Definitive>)

## Related techniques

- [Chunked WY-form gated delta rule prefill on tensor cores](<./gdn-chunked-wy-tensor-core-prefill.md>)
- [Two-pass GDN prefill: parallel chunk prep, sequential scan split by value columns](<./gdn-two-pass-prep-scan-prefill.md>)
- [Key-head grouped token-serial GDN prefill](<./gdn-keyhead-grouped-recurrent-prefill.md>)
- [GDN decode with the head's 128x128 state in registers, gated norm fused](<./gdn-decode-register-resident-state.md>)
- [Value-column split of a head across blocks in GDN decode](<./gdn-decode-value-column-split.md>)
- [Split mixed-step rows between GDN recurrence and chunked scan](<./gdn-mixed-step-row-split.md>)

<!-- END GENERATED REFERENCES -->
