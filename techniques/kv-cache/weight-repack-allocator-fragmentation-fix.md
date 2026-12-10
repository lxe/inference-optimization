---
id: weight-repack-allocator-fragmentation-fix
name: "Weight-repack allocation ordering to prevent CUDA caching-allocator fragmentation"
category: kv-cache
secondary_categories:
  - offload-memory
  - serving-system
summary: "Layer-by-layer NVFP4 weight repacking during model load stranded 9.84 GB/rank inside
  PyTorch's CUDA caching allocator when persistent non-power-of-2 repacked tensors (576 MiB and
  288 MiB) were allocated after ~1 GiB repack temporaries, silently cutting the full-KV pool by 19%
  (2.99M -> 2.43M tokens). Allocating persistent outputs before temporaries and calling
  torch.cuda.empty_cache() between layers recovered the entire 9.84 GB/rank and restored 32-user
  residency from 26 to 31-32 requests."
hardware:
  - "8x H200 SXM (sm_90a) NVLink node"
hardware_features:
  - "PyTorch CUDA caching allocator"
  - "HBM3e"
  - "post-load static KV-cache pool sizing"
models:
  - "Muse Spark Open 816B-A42B NVFP4 + Muse-Spark-Open-DFlash2 drafter"
model_features:
  - "60 NVFP4 MoE layers (256 experts, EP8 = 32 experts per rank, 27 MiB per expert)"
  - "load-time weight repacking into grouped kernel layouts"
  - "KV-cache capacity sized from free GPU memory after weight loading"
bottleneck: VRAM
related:
  - free-dead-weight-copies-to-grow-kv-pool
  - swa-kv-pool-ratio-sizing
  - fast-load-time-weight-repack
  - vram-budget-planning-and-fit-checks
  - fixed-kv-byte-budget-skip-profiling
  - replicated-oproj-idle-swa-kv-trade
projects:
  - project: other:sudhendra-okc-2026
    status: adopted
    date: 2026-11-10
    result: "Recovered 9.84 GB/rank of stranded HBM (weight-load end memory 79.69 -> 69.82 GB/rank vs
      69.85 GB stock); full-KV pool grew 2,428,361 -> 2,989,539 tokens (+19%, stock 2,989,200);
      32-user resident concurrency rose from 26 to 31-32 requests; CPU allocator replay cut stranded
      memory 9.88 -> 0.002 GiB"
lineage:
  origin: "Original root-cause diagnosis and allocator-ordering fix for load-time NVFP4 grouped MoE
    repacking in SGLang during the Open Kernel Challenge 2026 serving track."
  credit:
    - "Sudhendra Kambhamettu (@Sudhendra)"
  confidence: high
  source_urls:
    - https://github.com/Sudhendra/open-kernel-challenge-2026
---

## What it does

When an inference engine repacks checkpoint weights on GPU during model load (for example, converting native per-expert NVFP4 tensors into a grouped kernel layout), the repacked weights can match the original weights byte-for-byte yet still shrink the post-load KV-cache pool by gigabytes. Because serving engines such as SGLang size the static KV pool against remaining free GPU memory right after model loading, allocator fragmentation introduced during weight repacking directly translates into lost KV capacity and lower concurrency.

Allocating each layer's persistent repacked output tensors *before* allocating large scratch temporaries—and calling `torch.cuda.empty_cache()` after freeing each layer's temporaries—prevents PyTorch's CUDA caching allocator from pinning persistent weights inside oversized temporary segments. On an 8x H200 deployment of Muse Spark Open (60 NVFP4 MoE layers), this ordering change recovered **9.84 GB/rank** of stranded HBM and restored the full-attention KV pool from **2.43M** to **2.99M** tokens (+19%).

## How it works

On Muse Spark Open under EP=8, each rank holds 32 experts per NVFP4 MoE layer at 27 MiB/expert (**864.00 MiB/layer**). A reachable-bytes audit confirmed exact byte parity before and after repacking, with every native checkpoint tensor garbage-collected (zero live weakrefs). Yet reserved GPU memory at the end of weight loading was **9.84 GB/rank** higher than stock.

The mechanism is segment-carving inside PyTorch's CUDA caching allocator:

1. **Naive order (fragments HBM).** During each layer's repack, the transform first allocates large intermediate scratch buffers (including a **~1 GiB** `int64` repack temporary), frees them, and *last* allocates the two persistent grouped output tensors (**576 MiB** and **288 MiB**, both non-power-of-2 sizes). The caching allocator splits those persistent outputs out of the freshly freed ~1 GiB segments. Each 1 GiB segment now contains one live persistent weight tensor plus roughly **~160 MiB** of unusable free tail. Because the segment is still partially live, `torch.cuda.empty_cache()` can never return it to the CUDA driver. Across 60 layers, `60 x ~160 MiB` strands **9.84 GB/rank**.
2. **Fixed order (zero stranding).**
   - Allocate the persistent grouped weight tensors (`576 MiB`, `288 MiB`) *first*, so they pack into tightly sized segments with no temporary overhang.
   - Allocate the large repack temporaries afterward, perform the repack into the pre-allocated outputs, and delete the temporaries and native source tensors.
   - Call `torch.cuda.empty_cache()` at the end of each layer so the now completely empty temporary segments are returned to CUDA before the next layer allocates its persistent outputs.

```text
Naive per-layer order:
  alloc temp (~1 GiB) -> free temp -> alloc persistent (576 MiB / 288 MiB)
  => persistent carved out of 1 GiB segment -> ~160 MiB/layer stranded x 60 = 9.84 GB/rank

Fixed per-layer order:
  alloc persistent (576 MiB / 288 MiB) -> alloc temp (~1 GiB) -> repack -> free temp & native -> empty_cache()
  => temporary segments become 100% empty and return to CUDA -> ~0.002 GiB stranded
```

## Why it fits the hardware and the model

Large MoE models repeat the same weight-load and repack pattern across dozens of identical layers (60 NVFP4 MoE layers here). Any per-layer allocator hole multiplies by layer count: a 160 MiB per-layer sliver becomes nearly 10 GB per GPU, which on a 141 GB H200 directly removes ~560k full-attention KV tokens and pushes a 32-user long-context workload below full concurrency residency. The fix requires no change to the weight format, kernel math, or runtime memory footprint—only deterministic allocation order during one-time startup.

## Results

| Measurement | Conditions | Result |
|---|---|---|
| CPU caching-allocator replay (naive order) | 60-layer repack allocation trace | **9.877 GiB** stranded (matches **9.84 GiB** observed on GPU) |
| CPU replay: `empty_cache()` without reordering | Same trace | **9.22–9.88 GiB** still stranded (failed) |
| CPU replay: chunked repack without reordering | Same trace | **9.22–9.88 GiB** still stranded (failed) |
| CPU replay: persistent-first + per-layer `empty_cache()` | Same trace | **0.002 GiB** stranded (9.88 -> 0.002 GiB) |
| Weight-load end GPU memory | 8x H200 SXM, SGLang v0.5.23, Muse Spark Open NVFP4 | **79.69 GB -> 69.82 GB/rank** (stock **69.85 GB/rank**) |
| Full-attention KV pool capacity | Same | **2,428,361 -> 2,989,539 tokens** (+19%, stock **2,989,200**) |
| 32-user resident concurrency | Same | **26 -> 31–32** concurrent running requests |

On a local 8x H200 proxy benchmark with a 16 GB host cache, recovering those 9.84 GB/rank jumped 32-user proxy throughput from **1.77x to 5.60x** because GPU residency lifted prefix cache hits from **33% to 75%**; that headline multiplier was inflated by the proxy's small host cache, while the underlying KV-pool recovery (+561k tokens, matching stock) transferred directly to production serving.

## Tradeoffs and failure modes

- **`empty_cache()` alone does not fix segment stranding.** Calling `torch.cuda.empty_cache()` after each layer—or chunking the repack into smaller pieces—without moving persistent allocations ahead of temporaries still left **9.22–9.88 GiB** stranded, because any live persistent tensor inside a larger cached block prevents the entire CUDA segment from being freed.
- **Reachable-tensor audits miss allocator fragmentation.** Checking only live tensor byte sums (`864.00 MiB/layer` before and after) makes the memory loss look invisible. Always compare PyTorch `memory_reserved()` / post-load KV `token_capacity` against the stock baseline after adding any load-time GPU transform.
- **Startup latency is minor.** One `torch.cuda.empty_cache()` per layer adds negligible load-time overhead compared to multi-hundred-gigabyte checkpoint hydration and repacking, and runs only once at startup.
- **Applies to any repeated load-time transform.** Quantization repacking, layout swizzling, or weight-scale re-encoding loops that interleave large temporaries with persistent parameter allocations suffer the same failure mode unless persistent outputs are allocated first (or backed by a separate allocator pool / reusable pre-allocated scratch tensor).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Sudhendra/open-kernel-challenge-2026](<https://github.com/Sudhendra/open-kernel-challenge-2026>)

## Related techniques

- [Free dead weight copies and allocator holes before KV pool sizing](<../offload-memory/free-dead-weight-copies-to-grow-kv-pool.md>)
- [Shrink the sliding-window KV pool ratio in hybrid SWA/full-attention models](<./swa-kv-pool-ratio-sizing.md>)
- [Fast load-time weight packing/repack (batched tiles, cached permutations, LUT bit ops)](<../serving-system/fast-load-time-weight-repack.md>)
- [VRAM budget planning: runtime reserve, full-context KV room, ballast tests and fit checks](<../offload-memory/vram-budget-planning-and-fit-checks.md>)
- [Fixed KV byte budget instead of memory profiling at startup](<../serving-system/fixed-kv-byte-budget-skip-profiling.md>)
- [Replicated attention output projection trading idle SWA KV memory for an 8x NVLink wire-traffic cut](<../multi-gpu/replicated-oproj-idle-swa-kv-trade.md>)

<!-- END GENERATED REFERENCES -->
