---
id: relu2-sparse-column-major-w2-prefetch-trap
name: Sparse ReLU² column gathers in expert down projections on Apple M5 Ultra and W7900
category: moe
secondary_categories:
  - gemm-gemv
  - low-level-gpu
  - methodology
summary: >-
  Fetch only the columns of w2 with nonzero activations. Despite 84.2%–89.3% zeros,
  m5x rejected column-major gathers on Apple M5 Ultra: M=4 ffn+moe took 10.24 → 17.09 ms.
  On W7900, hipEngine tiled the columns into full cache lines and issued several loads
  at once. The four-row down projection alone took 101 → 32 µs.
hardware:
  - Apple M5 Ultra
  - Radeon Pro W7900 (gfx1100)
hardware_features:
  - sequential LPDDR5X / L2 hardware prefetcher
  - Metal 4.1 compute pipelines
  - 128-byte coalesced cacheline streaming
model_features:
  - non-gated clamped ReLU² MoE FFN
  - 84.2%-89.3% exact zero hidden activations
  - MXFP4 routed experts
models:
  - Mistral-5-Nano-95B-A7B
  - NemoChonk Nano 95B-A7B
bottleneck: memory bandwidth
projects:
  - project: m5x
    status: rejected
    date: 2026-12-17
    result: "Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1), Mistral-5-Nano-95B Q8_0+MXFP4: measured exact ReLU² zero sparsity 84.2%-89.3% in routed MoE, 54.7%-82.0% in dense FFNs, 44.5%-66.5% in shared experts; both 32-elem and zero-amplification 256-elem inline-scale (144B/112B) column-major w2_T kernels passed Gate 1 (max_diff=0.209) and Gate 2 (96/96 exact) but regressed M=4 ffn+moe from 10.24 -> 17.09 ms (+67% slower); cleanly reverted"
  - project: hipengine
    status: default
    date: 2027-01-01
    result: >-
      W7900 NemoChonk Nano with 14% nonzero activations: four-row down projection
      101 to 32 µs. Four chat prompts with MTP, median of three, 168.1 to 185.5 tok/s.
lineage:
  origin: "Tested directly in m5x on Mistral 5 Nano (clamped squared-ReLU MoE) as an Apple Silicon implementation of activation-sparse column-major down-projection (cf. DejaVu / PowerInfer / TurboSparse)."
  credit:
    - m5x contributors
    - shisa-ai/hipEngine contributors (tiled MXFP4 columns)
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/kernels/hip_gfx1151/nemochonk.hip
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-nemochonk-sparse-second-matrix-a9eEcZFgwx1z.md
  confidence: high
related:
  - metal-template-cnt-zero-spill-dedup
  - apple-m5-ultra-metal-bandwidth-occupancy-cliff
  - unique-expert-dedup-token-grouping
---

## What it does

If hidden activation `h[j]` is exactly zero, column `j` of the down projection
contributes nothing to any output. Store the weights by column so the kernel can
skip that column without fetching its neighbors. The saving depends on how many
cache lines the remaining columns touch and how well the kernel overlaps their loads.

## How it works

### Transposed weights on Apple M5 Ultra

Mistral 5 uses a non-gated clamped squared-ReLU activation (`relu(bf16(16 * tanh(x / 16)))^2`) in its dense FFNs, shared experts, and 512 routed MoE experts. Profiling exact activation zeros across layers on `Mistral-5-Nano-95B-A7B` showed extreme natural sparsity: **84.2%–89.3%** exact zeros in routed MoE experts, **54.7%–82.0%** in dense FFNs, and **44.5%–66.5%** in shared experts.

Two column-major `w2_T` designs were implemented and verified in `m5x` (`shaders/06_sparse_w2.metal`, later reverted):

1. **Standard 32-element MXFP4 `w2_T`:** At load time, dequantize `w2[E, latent, H]` and re-pack as `w2_T[E, H, latent]` (FP4 + E8M0 scale per 32 latent elements). During decode/verify, scan `H_in` to collect active indices `h` with `abs(H_in[h]) > 0`, and accumulate `out[col] += H_in[h] * w2_T[e, h, col]` across active `h` only.
2. **Zero-amplification 256-element inline-scale `w2_T` (`144B` / `112B` tiles):** Eliminated separate scale-buffer pointer chases by packing 256 latent elements + their 8 inline E8M0 scales contiguously inside each row slice so every active-row access touches a single contiguous chunk.
3. **Correctness verification:** Both kernels passed Gate 1 3-way batch invariance (`max_diff = 0.209`) and Gate 2 serial-vs-MTP greedy parity (`96 / 96` bit-exact tokens).

### Why m5x rejected the gather

Reading only the ~11%–16% active rows would cut nominal weight traffic by 6–8× for
one token. The m5x authors identified three reasons why that saving did not translate
into a speedup. The timings below do not isolate their individual effects.

1. **Sequential prefetch.** The authors report ~950–1,027 GB/s for long sequential
   streams on Apple Silicon. They attributed a ~5–10× effective bandwidth penalty
   to irregular jumps between rows spaced 384–768 bytes apart in Nano/Flash, which
   can disrupt DRAM row reuse and LPDDR5X/L2 prefetching.
2. **Multi-token batches (`M=2..12`).** During verification at `M=4..6`, an expert
   shared by two or more tokens must read the union of their active columns. The authors
   put effective sparsity at ~50–65% instead of ~87%, with the same gather overhead.
3. **Dense baseline.** The zero-spill dense kernel streamed multi-kilobyte rows at
   700–900 GB/s without building an index list or reducing partial column sums.

### Tiled MXFP4 columns on W7900

[hipEngine](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/kernels/hip_gfx1151/nemochonk.hip) keeps the original scale groups and
reorders the codes. Each column spans 256 output rows per tile, or 128 bytes of
four-bit codes. The CPU, GPU and transfer path use the same layout.

1. Use wave ballots and population counts to compact nonzero indices. Ignore the
   sign bit when testing for zero. For two rows routed to the same expert, take
   the union of their indices and retain each row's own activation values.
2. Issue loads for 16 columns before consuming them. Reuse each decoded weight
   for both rows. Preserve the original reduction chains and apply the scale at
   the original group boundary, even when skipping entire groups.
3. Measure the union size for the rows sharing a load. More rows amortize decoding
   but can leave too few zero columns to skip.

## Results

`Mistral-5-Nano-95B-A7B` (`Q8_0` dense + `MXFP4` MoE, `M=4` speculative verify) on Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1):

| Variant | Gate 1 `max_diff` | Gate 2 Parity | `M=4` `ffn+moe` Latency | Outcome |
|---|---:|---|---:|---|
| Dense row-major `w2` (before zero-spill overhaul) | 0.23 | 96/96 exact | 10.24 ms | Baseline |
| Sparse column-major `w2_T` (32-elem & 256-elem inline-scale) | 0.209 | 96/96 exact | **17.09 ms (+66.9% slower)** | **Rejected & reverted** |
| Dense row-major `w2` + `template<CNT>` zero-spill (`cnt=1..6`) | 0.23 | 96/96 exact | **7.49 ms (-26.9% faster)** | **Shipped default** |

On [W7900](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-nemochonk-sparse-second-matrix-a9eEcZFgwx1z.md), the **down projection alone** fell from 101 to 32 µs at four rows.
On four chat prompts with 96 outputs each, median throughput over three runs rose
from 118.9 to 124.2 tok/s without drafts and 168.1 to 185.5 with MTP. Output tokens
matched. The strict prompt kernel slowed by 5%.

## Tradeoffs and pitfalls

- On W7900, 128-row tiles were up to 45% slower than 256-row tiles. Each selected
  column used only half a cache line. All 768 rows together tied 256 for decode.
- **Compare the same stage.** The M5 Ultra timings cover the full feed-forward and MoE
  stage. The best result there came from dense sequential reads and zero-spill tiling.
  The m5x authors suggested structured block or channel sparsity with contiguous
  multi-KB tiles, or larger CPU-offloaded expert rows, as cases worth testing.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/kernels/hip_gfx1151/nemochonk.hip>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-nemochonk-sparse-second-matrix-a9eEcZFgwx1z.md>)

## Related techniques

- [Compile-time template<CNT> (1..6) specialization to eliminate Metal thread-local accumulator spills](<../low-level-gpu/metal-template-cnt-zero-spill-dedup.md>)
- [Apple M5 Ultra Metal memory bandwidth ceiling and 18-simdgroup/core occupancy cliff](<../low-level-gpu/apple-m5-ultra-metal-bandwidth-occupancy-cliff.md>)
- [Unique-expert dedup: group tokens by expert, load each expert once](<./unique-expert-dedup-token-grouping.md>)

<!-- END GENERATED REFERENCES -->
