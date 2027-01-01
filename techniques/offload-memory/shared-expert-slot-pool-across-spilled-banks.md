---
id: shared-expert-slot-pool-across-spilled-banks
name: Shared expert slot pool across spilled MoE banks
category: offload-memory
secondary_categories:
  - moe
  - serving-system
summary: >-
  Let frequently used experts borrow VRAM slots from less active layers. On W7900,
  NemoChonk Nano replaced nine fixed caches with a larger pool shared by 14 banks.
  Median time to first token fell from 355 to 138 ms across 18 prompts.
hardware:
  - Radeon Pro W7900 (gfx1100, 48 GB)
hardware_features:
  - pinned host expert arena
  - device slot pool
  - routed expert cache
  - PCIe 4.0 x8
  - gfx1100 VRAM
models:
  - NemoChonk Nano 95B-A7B (W7900)
model_features:
  - 512 routed experts, top-10
  - MXFP4 expert banks
  - MTP head
  - spilled banks in pinned host RAM
bottleneck: VRAM capacity
related:
  - phase-aliased-vram-lending
  - prefill-cpu-share-few-token-experts
  - cpu-gpu-split-of-ram-resident-experts
  - tiered-expert-placement-vram-ram-nvme
  - adaptive-gpu-expert-cache
  - multi-precision-expert-pool-manifest
  - overlapped-expert-cache-swap-timing
  - mxfp4-sorted-moe-tile64
  - route-tail-skip-missed-experts
projects:
  - project: hipengine
    status: default
    date: 2026-12-26
    result: >-
      gfx1100 NemoChonk Nano 95B-A7B on W7900: one device slot pool shared by every spilled
      bank, with a spill target of twice the shortfall, replaces per-bank caches. Nine spilled
      banks x 123 slots became 14 spilled banks sharing 3,672 slots. An 18-prompt battery:
      MTP 10.575 -> 9.113 ms/token, AR 13.287 -> 12.212 ms/token, median first token 355 ->
      138 ms; faster in 18/18 prompts in both modes. First token at 65/512/2,048/4,096
      tokens against ef80f7403f (includes an earlier change) 688/1,262/2,199/4,361 -> 221/630/1,288/2,516 ms.
      Pool invariants passed for 20/256/300/1,000 slots; 36/36 battery and 4/4 prefill digests
      were unchanged.
  - project: hipengine
    status: default
    date: 2027-01-01
    result: >-
      W7900 with 12 GiB for experts, Ryzen 9 5950X, PCIe 4.0 x8: computing misses
      on the CPU and promoting hot experts in the background instead of copying every
      miss raised MTP decode from 44.3 to 84 tok/s (four chats × 96 outputs, two runs).
lineage:
  origin: >-
    Measured in shisa-ai/hipEngine's NemoChonk gfx1100 residency work. It replaces per-bank
    expert caches with a shared device slot pool so spilled banks can use VRAM slots freed
    by other banks.
  credit:
    - Tephra and Pyroclast contributors (CPU misses and background promotion)
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-nemochonk-promotion-settings-Xzf6LpGlNBAi.md
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/runtime/nemochonk_residency.py
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/docs/model-cards/MODEL-NEMOCHONK.md
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-nemochonk-cpu-experts-OTKqk2Z11RAm.md
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-nemochonk-lend-workspace-FRSxYeYSYBIu.md
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-nemochonk-prompt-heat-E8T02xPCJ4SC.md
    - https://github.com/shisa-ai/hipEngine/commit/4b68c13fcb
    - https://github.com/shisa-ai/hipEngine/commit/58c9fb06d2
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/runtime/nemochonk_residency.py
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-nemochonk-vision-memory-reserve-uv3f4PlYAHZe.md
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/runtime/nemochonk_residency.py
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/model-cards/MODEL-NEMOCHONK.md
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-nemochonk-shared-pool-14G2qXBnbbKQ.md
    - https://github.com/shisa-ai/hipEngine/commit/6713a5d3e1
---

## What it does

A bank holds one layer's routed experts. When the banks do not all fit in VRAM, the
engine moves some to pinned host memory and caches individual experts on the GPU.
Giving every spilled bank the same number of slots wastes space when one layer misses
far more often than another. In [NemoChonk Nano](https://github.com/shisa-ai/hipEngine/commit/6713a5d3e1),
miss counts differed by a factor of 12 across layers.

## How it works

- **Share slots across layers.** Leave fully resident banks in place. For spilled
  banks, the original GPU kernel maps each `(bank, expert)` pair to a slot and evicts by recency
  across banks. Order lookup, eviction, copies and reads on the same stream so a
  consumer cannot read a partially replaced slot.
- **Reserve space for the cache.** If the banks exceed the VRAM budget by `D` bytes,
  moving only `D` bytes to the host leaves no room for slots. hipEngine targets `2D`
  bytes of whole banks, subject to host capacity. That leaves roughly `D` bytes for
  cached experts.
- **Separate promotion from lookup.** The original GPU path promoted small batches and
  rewrote expert IDs to slot IDs. The [sorted path](https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/runtime/nemochonk_residency.py)
  for prompts over 64 tokens read hits from VRAM and misses from host memory without
  promoting the whole prompt. On streams other than zero it used the original bank.
- **Serve a miss before deciding whether to cache it.** On the [CPU-assisted path](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/docs/model-cards/MODEL-NEMOCHONK.md),
  the CPU computes misses for up to 64 tokens while the GPU handles hits. For decode,
  [decay each expert's use count](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/runtime/nemochonk_residency.py) and copy at most two per block in the background.
  Require a margin over the victim's count to avoid swapping near ties. [Seeding counts](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-nemochonk-prompt-heat-E8T02xPCJ4SC.md)
  from the last 256 prompt tokens did not improve early decode.
- **Lend only the slots a prompt needs.** Put temporary buffers at the end of the pool.
  Invalidate just that suffix before writing it, then return empty slots to the cache.
  With 12 GiB for experts, [sizing the loan](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-nemochonk-lend-workspace-FRSxYeYSYBIu.md) to a 500-token prompt rather than emptying
  all 851 lendable slots raised the next 16 tokens from 55.9 to 63.5 tok/s (median of three).

- **Reclaim a bank for occasional workspace.** A [fixed vision reserve](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-nemochonk-vision-memory-reserve-uv3f4PlYAHZe.md) pushed
  two more banks to the host even for text-only requests. Instead, when an allocation
  needs space, check the host budget and move one resident bank into the shared pool.
  [One spill](https://github.com/shisa-ai/hipEngine/commit/4b68c13fcb) let Nano process 896×896 and 1,540×1,540 images with MTP on W7900.

## Why it fits the hardware and the model

NemoChonk Nano selects 10 of 512 routed experts per block. A cache hit avoids
reading that expert's MXFP4 weights over the W7900 system's PCIe 4.0 ×8 link.

## Results

Measured on a Radeon Pro W7900 (`gfx1100`, 48 GB) with NemoChonk Nano 95B-A7B.
The 18-prompt comparison used greedy decoding, 129 outputs, an 8,192-token context,
no prefix reuse and one repeat. It changed spill depth and slot count as well as sharing.

| Measurement | Before | After |
|---|---:|---:|
| Spilled banks and slots | 9 banks x 123 slots | 14 banks sharing 3,672 slots |
| MTP decode | 10.575 ms/token | 9.113 ms/token |
| AR decode | 13.287 ms/token | 12.212 ms/token |
| Median first token (18-prompt battery) | 355 ms | 138 ms |

These measurements predate [CPU processing of misses](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-nemochonk-cpu-experts-OTKqk2Z11RAm.md).
All 18 prompts ran faster in both modes. All 36 output digests and four prefill
digests matched. GPU tests checked the slot mappings at 20, 256, 300 and 1,000 slots.

A separate first-token test used an earlier baseline (`ef80f7403f`) that predates
[another change to weight storage](<./tiered-expert-placement-vram-ram-nvme.md>).
These times include both changes:

| Prompt tokens | Earlier baseline | With storage change and shared pool |
|---:|---:|---:|
| 65 | 688 ms | 221 ms |
| 512 | 1,262 ms | 630 ms |
| 2,048 | 2,199 ms | 1,288 ms |
| 4,096 | 4,361 ms | 2,516 ms |

## Tradeoffs and pitfalls

[Publish all replacement pointers](https://github.com/shisa-ai/hipEngine/commit/58c9fb06d2) after the host copy succeeds and before freeing
any old allocation. Otherwise a failed free can leave a bank pointing at partly freed
storage. Invalidate incomplete slot mappings before retrying promotion.

**Count copies as well as misses.** [Looser promotion rules](https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-nemochonk-promotion-settings-Xzf6LpGlNBAi.md) reduced CPU expert
computations per plain pass from 73.2 to 67.6–69.3 on a W7900 capped at 23.6 GiB,
but required more transfers. Across 14 prompts × 128 tokens, whole-request throughput
fell from 77.4 to 75.3–76.1 tok/s. hipEngine kept the stricter policy.

A busy layer can evict every cached expert of another layer. Per-layer miss counts
show which layers gain slots and which lose them. The first-token comparison starts
at 65 tokens, just above the switch to sorted dispatch.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/d94259d512d31c88f57ba89ba5db4daf60b284a2/benchmarks/experiments/2027-01-01-nemochonk-promotion-settings-Xzf6LpGlNBAi.md>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/runtime/nemochonk_residency.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/docs/model-cards/MODEL-NEMOCHONK.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-nemochonk-cpu-experts-OTKqk2Z11RAm.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-nemochonk-lend-workspace-FRSxYeYSYBIu.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-nemochonk-prompt-heat-E8T02xPCJ4SC.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/commit/4b68c13fcb>), [Citation 8](<https://github.com/shisa-ai/hipEngine/commit/58c9fb06d2>), [Citation 9](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/hipengine/runtime/nemochonk_residency.py>), [Citation 10](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-nemochonk-vision-memory-reserve-uv3f4PlYAHZe.md>), [Citation 11](<https://github.com/shisa-ai/hipEngine>), [Citation 12](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/runtime/nemochonk_residency.py>), [Citation 13](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/model-cards/MODEL-NEMOCHONK.md>), [Citation 14](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/docs/KERNELS.md>), [Citation 15](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-nemochonk-shared-pool-14G2qXBnbbKQ.md>), [Citation 16](<https://github.com/shisa-ai/hipEngine/commit/6713a5d3e1>)

## Related techniques

- [Lend decode-only weights' VRAM to prefill buffers](<./phase-aliased-vram-lending.md>)
- [Prefill CPU share: CPU computes few-token experts while PCIe streams the rest](<../prefill-batching/prefill-cpu-share-few-token-experts.md>)
- [CPU/GPU split of RAM-resident expert work](<../moe/cpu-gpu-split-of-ram-resident-experts.md>)
- [Tiered MoE expert placement across VRAM, host RAM and NVMe](<./tiered-expert-placement-vram-ram-nvme.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [Multi-precision expert pool with a per-deployment manifest](<../quant-calibration/multi-precision-expert-pool-manifest.md>)
- [Overlapping expert-cache swaps with the decode step](<../moe/overlapped-expert-cache-swap-timing.md>)
- [Sorted MXFP4 MoE prefill with 64-row WMMA expert chunks](<../moe/mxfp4-sorted-moe-tile64.md>)
- [Route tail skip for missed low-rank experts](<../moe/route-tail-skip-missed-experts.md>)

<!-- END GENERATED REFERENCES -->
