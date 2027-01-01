---
id: speculative-state-in-prefix-cache
name: Saving drafter/MTP state in prefix-cache entries and keeping positions exact after speculative
  stops
category: kv-cache
secondary_categories:
  - speculative
  - serving-system
summary: >-
  Cache the drafter's state alongside the target's, or save enough hidden rows to rebuild it.
  q4x saves the DFlash2 FP16 sliding KV ring or the MTP layer's KV, scales, indexer keys
  and boundary hidden stream. Track every token retained in KV, including stop tokens
  and post-stop drafts. Omitting them caused qfnx's 'snapshot header position 8571 != 8540'
  failure.
hardware:
  - Radeon 8060S (gfx1151)
  - 2x RTX 3090 (sm_86)
  - GPU0 PCIe 4.0 x16
  - GPU1 PCIe 3.0 x4 via PCH
  - no NVLink/P2P
  - i7-12700K + 128 GB DDR4 (qfnx CPU experts)
  - Radeon Pro W7900 (gfx1100, 48 GB)
hardware_features:
  - host-RAM snapshot blobs copied with htod/dtoh
model_features:
  - DFlash2 block-diffusion drafter (5 layers, taps at target layers 19/23/27/31/35, block 8) with
    its own sliding KV ring
  - native MTP head with QSA KV and sparse indexer keys
  - hyper-connection streams (HC x4)
  - Gated DeltaNet recurrent state
models:
  - Qwen3.8-27B Q4_K_M with DFlash2 or NextN
  - NemoChonk Flash 422B (MTP memory estimate)
  - Qwen4-35B-A3B (q4x)
  - Qwen3.8-Flash-Next 177B (qfnx)
  - Muse Glimmer 1.5 30B + DFlash2 (hipEngine)
  - NemoChonk-Nano-95B-A7B-Preview (hipEngine)
bottleneck: quality
related:
  - hybrid-prefix-cache-periodic-state-anchors
  - multi-session-prefix-cache-host-parking
  - longest-common-token-prefix-reuse
  - dflash-block-diffusion-drafter
  - draft-kv-in-target-swa-slots
  - snapshot-recurrent-state-rollback
  - confidence-early-stop-drafting
  - gdn-in-kernel-prefix-snapshot
  - compacted-sliding-window-draft-kv-logical-start
projects:
  - project: q4x
    status: default
    date: 2026-12-04
    result: "drafter ring restored instead of reset; not measured alone (same commit: 6K-prompt decode
      81.7 -> 141.2 tok/s greedy, mostly from Tensor Core split-KV kernels)"
  - project: q4x
    status: default
    date: 2026-12-07
    result: "cached turn 2: 293 of 316 prompt tokens hit, 220 tokens at 887.3 tok/s; cube demo turn 2 at
      99.8% MTPQ cache hit"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: fixed seq.pos drifting 1-4 tokens per turn ahead of the cached lineage (8571 vs 8540 after 9
      tool-call turns); later Pi cube runs at 99.7-99.8% prefix hit, zero errors
  - project: hipengine
    status: default
    date: 2026-12-20
    result: "W7900 gfx1100 Muse Glimmer 1.5 + DFlash2: snapshot metadata stores drafter_kv_start for the
      compacted physical suffix; prefix reuse and snapshots truncate accepted-but-unreturned verify
      rows to prompt+generated tokens; unit window tests and live DFlash2/replay tests pass (13 passed,
      one gfx1151 skip)"
  - project: hipengine
    status: default
    date: 2026-12-18
    result: "gfx1151 NemoChonk: speculative prefix entries retain target hidden rows and MTP KV pages
      with position; 520-token MTP prefill 2.343 -> 0.158 s reusing 512 tokens (14.8x) with identical
      greedy IDs/text, hidden_entries=1 and mtp_entries=1; tiny-fixture MTP forward tokens 520 -> 9;
      AR-only entries are skipped because they have no hidden prefix"
  - project: hipengine
    status: default
    date: 2026-12-23
    result: >-
      Qwen3.8 DFlash2 prefix reuse: 5,783 tokens 16,223 -> 281 ms; 1,083 tokens after a reply
      2,433 -> 254 ms. Cold overhead about 0.2 s, 181-211 MiB per copy, at most four copies.
lineage:
  origin: "Original to the project's q4x and qfnx engines (Antigravity agent sessions for the project
    team, Dec 4-8 2026). No outside source is cited in the commits or the transcript. SGLang PR
    #48785 does a related thing for DFlash2 on the server side: the drafter's sliding KV lives in
    the target's SWA slots and HiCache keeps a draft sidecar of the SWA host pool, so drafter state
    travels with the cached prefix. hipEngine adds unreturned-tail truncation and a logical draft-KV
    start to snapshot metadata for its compacted sliding-window drafter."
  credit:
    - the project team
    - q4x and qfnx agent sessions (Antigravity)
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/docs/reference/QWEN-GGUF-RUNTIME.md
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-nextn-plain-prefix-LiowmegLexy8.md
    - https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-nextn-unbound-yfgqD8cWJS1x.md
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/docs/model-cards/MODEL-QWEN3.8-27B.md
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/generation/muse_glimmer_dflash.py
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/generation/qwen35_gguf_dflash2_prompts.py
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/runtime/qwen35_gguf_runner.py
    - https://github.com/sgl-project/sglang/pull/48785
    - https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/generation/muse_glimmer_gguf.py
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/generation/muse_glimmer_dflash.py
    - https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/runtime/muse_glimmer_dflash.py
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-23-dflash2-prefix-reuse-Z06itvXz8T4Q.md
    - https://github.com/shisa-ai/hipEngine/commit/193d31a9a5
---

## What it does

A prefix cache for a hybrid model (Gated DeltaNet recurrent state plus attention KV) saves a snapshot of the engine
at some token position and restores it when a later request shares that prefix. Once the engine also speculates,
two more pieces of state exist that a target-only snapshot misses, and one bookkeeping rule gets easy to break.

1. **The drafter's own context.** A DFlash2 drafter keeps a sliding KV ring over the target hidden states it has
   seen. A native MTP head can keep its own attention KV. Restore that state or rebuild it from saved
   inputs before drafting. Otherwise the drafter can read stale slots or start cold,
   hurting acceptance on the first steps of the resumed turn.
2. **The boundary input of an autoregressive MTP head.** MTP at position `p` consumes the target's last-layer hidden
   state at `p` and the token at `p+1`. On a suffix hit, the first new token's pair `(h_{pos-1}, suffix[0])` spans
   the cache boundary, so the hidden state from before the boundary has to be stored too.
3. **The exact absorbed-token count.** A speculative step writes the anchor plus every accepted draft into KV and
   recurrent state before the server sees which of those tokens is a stop token. The session lineage the prefix
   cache matches on must list exactly those absorbed tokens, not the tokens the server streamed to the client.

q4x implemented 1 and 2 for Qwen4-35B-A3B. qfnx hit 3 on Qwen3.8-Flash-Next.

## How it works

### DFlash2 ring trailer (q4x, [revision omitted])

`DFlash2State` holds one `[ring_cap, 2, 128]` FP16 K ring and one V ring per drafter layer (5 layers for
RadixArk/Qwen4-35B-A3B-Dflash2), with `ring_cap = max(window, 2048)`, plus `ctx_pos` (next write position) and a new
`ctx_start_valid` (lowest position actually populated). The same commit moved the rings from FP32 to FP16, which
halves the snapshot size: 2,048 x 2 x 128 x 2 bytes = 1 MiB per ring, 10 MiB for 5 layers of K and V.

On snapshot, after the GDN state and QSA KV, and only when the ring holds valid positions
(`ctx_pos - ctx_start_valid > 0`), the engine appends a trailer to the same host blob:

```
"DF2R" | n_layers u32 | ring_cap u64 | ctx_pos u64 | ctx_start_valid u64 | slice_bytes u64
then for each layer: K ring bytes [slice_bytes], V ring bytes [slice_bytes]
slice_bytes = (ctx_pos >= ring_cap ? ring_cap : ctx_pos) * 2 * 128 * 2
```

On restore it checks the tag, that `n_layers` and `ring_cap` match the live drafter, and that the blob is long
enough, then copies each ring back with `htod_sync` and sets `ctx_pos = min(snap_ctx_pos, pos)` and
`ctx_start_valid = min(snap_valid_start, ctx_pos)`. Before this commit the restore path set `ctx_pos = 0`
("conservative: refill DFlash2 ring on next draft step"). If the trailer is missing or does not match, the fallback
now marks the valid window empty at the restored position (`ctx_pos = ctx_start_valid = pos`), so the drafter never
reads slots it did not write. Rollback after rejected drafts also clamps both fields (`ctx_pos = min(ctx_pos, pos)`,
`ctx_start_valid = min(ctx_start_valid, ctx_pos)`).

### MTPQ trailer and boundary re-ingest (q4x, [revision omitted])

The MTP layer has its own QSA attention state (`mtp_qsa`): K and V caches in the configured KV mode, their scales,
raw indexer keys (128 dims, FP16) and pooled indexer keys (one per 4-token block). A new `mtp_kv_pos` counts the
positions `0..mtp_kv_pos` that hold exact MTP KV. Snapshot appends:

```
"MTPQ" | mpos u64 | kv_bytes u64 | scale_bytes u64 | raw_idx_k_bytes u64 | pooled_idx_k_bytes u64
       | has_last_streams u32 | hc_dim_bytes u32
then K, V, K scales, V scales, raw indexer K, pooled indexer K, and the layer-39 hyper-connection
streams at pos-1 (HC_DIM = 4 x hidden floats, about 32 KB)
```

`restore_from_host` copies the KV pieces back, sets `mtp_kv_pos = min(mpos, pos)` and returns the saved streams to
the engine. The engine uploads them into its stream buffer and keeps them as `mtp_pending_streams`. When the resumed
turn prefills new suffix tokens and `mtp_kv_pos < pos`, it first runs `mtp_ingest_kv(&[tokens[0]], streams, pos - 1)`,
which writes the MTP KV for the boundary pair at `pos - 1`. After that, prefill continues normally and MTP KV matches
what a cold prefill of the whole conversation would have produced. The drafter clears `mtp_pending_streams` whenever
it drafts, and the first draft step itself writes the exact `(target_streams[pos-1], anchor_token)` entry and bumps
`mtp_kv_pos`, so the pending path only matters for prefill-after-restore.

### Exact absorbed tokens (qfnx, 9fdac81)

In qfnx's request loop, `generated_tokens` is what the client gets: the loop stops at the first stop token in a
speculative step's output and drops the rest. The engine's KV and GDN state, however, already contain the anchor and
every draft the step accepted, which can include `<|im_end|>` and drafts past it. The prefix cache stored the session
lineage from the client-visible tokens, so after each turn that ended inside a speculative step, `seq.pos` ran 1 to 4
tokens ahead of the lineage. After 9 tool-call turns the next restore failed with
`snapshot header position 8571 != 8540`.

The fix keeps a separate `absorbed_tokens` list, seeded with the prompt. After a speculative step it appends
`last_tok` and `out.tokens[..len-1]` (everything except the final bonus token, which has not been fed yet). After a
plain decode step it appends `last_tok`. At the end of the request it compares `absorbed_tokens.len()` with
`engine.stats().kv_pos`. If they match, that list becomes the session's cached lineage; if not, the server logs
"live KV position diverged from absorbed token count" and invalidates the live lineage rather than saving a wrong one.
`prefix_cache.rs` also refuses to save a prompt checkpoint when the engine position differs from the prompt length,
and takes the live fast path only when `kv_pos` equals the matched position.

### Hidden rows and MTP KV pages in shared radix entries (hipEngine, 2026-12-18)

NemoChonk's shared radix prefix entries extend the same rule to a native MTP runner with a paged
`KVLiveSpans` store. A speculative entry retains target state, paged KV pages, target hidden rows
and the MTP runner's KV pages plus position. Restoring it skips the shared target prefill, primes
the drafter from restored hidden rows, and advances MTP prefill incrementally over only the suffix
and root token. AR-only entries are skipped by speculative rows because they have no hidden
prefix; prefix replacement preserves an existing hidden entry when an AR request saves the same
tokens. Observability reports `hidden_entries` and `mtp_entries`. On gfx1151, 520-token MTP
prefill dropped 2.343 -> 0.158 s reusing 512 tokens (14.8x) with identical greedy IDs/text, and a
tiny-fixture test reduced MTP forward tokens from 520 to 9.

### Unreturned tails and compacted draft start (hipEngine, 2026-12-20)

A cache hit must reproduce the arithmetic of the next request. In [Glimmer DFlash2](https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/generation/muse_glimmer_dflash.py),
exact verification can retain the prompt and returned tokens, but never extra accepted rows past EOS or
`max_tokens`. With INT8 verification, discard even the returned continuation. Only the prompt used ordinary
arithmetic. Trim both caches to the common valid length, or reset a drafter that cannot rewind that far.
Snapshot metadata also stores
`drafter_kv_start` because the draft KV is compacted to a bounded physical suffix with a logical absolute start;
restore passes that start to the drafter and rejects a snapshot that does not cover the live sliding window. Older
dense draft arrays load with `start = 0` and rows beyond the bounded capacity are skipped.

### Build the draft checkpoint on first use

A plain request can populate the target cache without running the drafter. For
[Qwen3.8 NextN](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/docs/reference/QWEN-GGUF-RUNTIME.md), keep reusable BF16 target rows within the host budget. On the first
speculative hit, restore any earlier draft checkpoint and replay just the missing rows
through the head before prefilling the suffix. Replace the rows with a checkpoint plus
the boundary hidden row. Keep the old rows alive until existing readers release them.

Replay with the same projection settings and scratch as packed prefill. [Without them](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-nextn-unbound-yfgqD8cWJS1x.md),
confidence fell from 0.602078 to 0.599227 on one prompt. Crossing the 0.6 threshold
added a cycle even though every output token matched.

### Retain the lag, not every hidden row

On the newer [NemoChonk prompt path](https://github.com/shisa-ai/hipEngine/commit/193d31a9a5),
the draft head consumes target rows as prefill progresses, one token behind. Keep the
latest pass and its preceding row, and save the last row with the prefix. For Flash at
256K tokens, the estimated live hidden-row buffer shrinks from 2.75 GiB to 44 MiB with
4,096-token passes. These are calculated sizes, not measured process peaks. A drafter
that needs arbitrary earlier rows cannot use this bound without recomputing them.

## Why it fits the hardware and the model

Both engines run on two RTX 3090s with the prefix cache in host RAM, and the target state for a hybrid model is
already a host blob of GDN state plus QSA KV. The drafter trailers ride in the same blob, so the cost is a few extra
device-host copies: 10 MiB for the full DFlash2 ring, and MTP KV that grows with `mpos` (one layer's worth, against
the target's many). Speculation is where the agent workloads get their speed (DFlash2 and MTP decode at several
hundred tok/s on these cards), and agent sessions are exactly the multi-turn, high-prefix-hit traffic where every turn
starts from a restore. A drafter that is cold or stale at the start of every turn throws away the first, cheapest
accepted tokens of each turn.

The absorbed-token rule applies to any engine that commits a whole verify block to KV before scanning for stop
tokens. It is independent of the drafter type.

## Results

For Qwen3.8 on gfx1151, DFlash2 snapshots include recurrent state and the drafter
window. Restoring 5,783 tokens cut prefill from 16,223 to 281 ms, but a third chat
sharing only 700 tokens improved from 16,124 to 13,862 ms. Weigh likely reuse against
the copy cost on a cold request and the memory per retained snapshot.

The [27B provider](https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/generation/qwen35_gguf_dflash2_prompts.py)
starts storing state at 128 processed tokens. Count tokens read by the target, not tokens
printed: the last prediction may not have entered the cache yet. Leave enough suffix rows
for the convolution. A shared draft check can rewind and rewrite rows, so invalidate
packed slot mappings before trusting the same slot number again.

| Project | Change | Measured | Conditions |
|---|---|---|---|
| q4x | DF2R ring trailer, [revision omitted] | Not measured alone. The commit fixed stale ring reads on cached turns. The same commit's headline, 81.7 -> 141.2 tok/s greedy and 90.7 -> 126.3 tok/s at T=1.0, comes mostly from moving `qsa_attn_splitkv` (341 -> 107 us/layer) and `df2_block_attn` (242 -> 67 us/layer) to mma.sync | Qwen4-35B-A3B, 2x 3090, live server with 1M context, 6K-token prompt |
| q4x | MTPQ trailer + boundary ingest, [revision omitted] | Cached turn 2: `pt=316 cached=293 ct=220`, 0.31 s wall, 887.3 tok/s. Pi cube demo turn 2: 10.3 s at 354 tok/s with 99.8% MTPQ prefix hit | Qwen4-35B-A3B with the standalone MTP-1207 drafter (INT4 + Q8 dense, adaptive K=5, tau 0.25), 1M NVFP4 KV, 4 overlays, the test machine |
| qfnx | absorbed_tokens lineage, 9fdac81 | Before: restore failed after 9 tool-call turns (8571 != 8540). After: Pi cube runs at 99.7-99.8% prefix hit with zero errors; one run 15.6 s turn 1 + 20.4 s turn 2, 162.0 tok/s median decode | Qwen3.8-Flash-Next 177B, MTP-4, 2x 3090 + CPU experts, Instruct sampling T=0.7 top_p 0.8 top_k 20 presence 1.5 |
| hipengine | Unreturned-tail truncation + `drafter_kv_start` snapshot metadata | Live DFlash2/replay tests passed (13 passed, one gfx1151 skip); greedy and staged features matched logits path | W7900, Muse Glimmer 1.5 + DFlash2 |
| hipengine | Hidden rows + MTP KV pages in shared radix entries | 520-token MTP prefill 2.343 -> 0.158 s reusing 512 tokens (14.8x), identical greedy IDs/text; tiny-fixture MTP forward tokens 520 -> 9 | gfx1151, NemoChonk, paged KVLiveSpans, `hidden_entries=1`, `mtp_entries=1` |

On [Qwen3.8-27B with NextN](https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-nextn-plain-prefix-LiowmegLexy8.md), ten prompts reused 512 tokens each and generated 64
greedy tokens each. Rebuilding the missing draft state raised acceptance from 416/754
to 438/727 and reduced cycles from 210 to 189. The first speculative hit took 371 ms
less per request (paired median on gfx1151). Host storage fell from 5 to 2.01 MiB
once the checkpoint replaced the rows.

The q4x results do not isolate the effect of either trailer on draft acceptance in the
first steps after restore. The hipEngine comparison measures a different mechanism:
rebuilding missing draft state.

## Tradeoffs and pitfalls

- **Snapshot size.** The DF2R trailer adds up to 10 MiB per snapshot (FP16 ring, 5 layers). Before the FP16 change
  the ring was FP32 and would have doubled that. MTPQ grows with context like target KV, but for one layer.
- **Validate before copying.** Both trailers are optional and parsed by tag. q4x checks layer count, ring capacity
  and remaining length before any `htod_sync`, and falls back to an empty valid window, never to `ctx_pos = 0`
  pointing at whatever the last request left in the ring.
- **Track the valid window, not just the write cursor.** The ring needs `ctx_start_valid` so attention never reads
  positions that were never written (or were written by a different conversation). Clamp it on rollback too.
- **Snapshot metadata must carry the logical draft start.** A compacted sliding-window draft KV stores a resident
  suffix plus an absolute start; restore with the wrong start reads the wrong RoPE positions. Reject snapshots that
  do not cover the live window and truncate accepted-but-unreturned verify rows before saving.
- **The boundary pair belongs to neither side.** MTP KV at `pos - 1` needs the hidden state from the cached side and
  the token from the new side. Saving only MTP KV up to `pos - 1` and prefilling the suffix gives MTP KV that differs
  from a cold prefill. The stored stream must be the exact last-layer stream at `pos - 1` (q4x checks its length
  equals `HC_DIM * 4`).
- **Client tokens are not KV tokens.** In a speculative step the stop token and anything after it are already in KV
  and recurrent state. The lineage the cache matches against has to be built from what the engine absorbed, and the
  last bonus token (sampled but not yet fed) must be excluded. Assert `lineage.len() == kv_pos` and drop the lineage
  on mismatch; a silent mismatch corrupts the next turn instead of failing.
- **Synthetic benches missed it.** The qfnx drift was 1 to 4 tokens per turn and only surfaced after 9 real agent
  turns in the Pi harness. Single-turn or two-turn benches with fixed prompts did not end turns inside speculative
  steps often enough to trip the position check.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/docs/reference/QWEN-GGUF-RUNTIME.md>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-nextn-plain-prefix-LiowmegLexy8.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/f9689670043570f68f2448209b5699a4f41b62ef/benchmarks/experiments/2026-12-30-nextn-unbound-yfgqD8cWJS1x.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/docs/model-cards/MODEL-QWEN3.8-27B.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/generation/muse_glimmer_dflash.py>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/generation/qwen35_gguf_dflash2_prompts.py>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/runtime/qwen35_gguf_runner.py>), [Citation 8](<https://github.com/shisa-ai/hipEngine>), [Citation 9](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/generation/muse_glimmer_gguf.py>), [Citation 10](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/generation/muse_glimmer_dflash.py>), [Citation 11](<https://github.com/shisa-ai/hipEngine/blob/b8b8e39a32456e776a19e183bea630ae1510e231/hipengine/runtime/muse_glimmer_dflash.py>), [Citation 12](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-23-dflash2-prefix-reuse-Z06itvXz8T4Q.md>), [Citation 13](<https://github.com/shisa-ai/hipEngine/commit/193d31a9a5>)
- [\[Feat\] spec/dflash: keep an all-sliding-window DFLASH draft's KV on the target's SWA slots](<https://github.com/sgl-project/sglang/pull/48785>)
- [RadixArk/Qwen4-35B-A3B-Dflash2](<https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2>)

## Related techniques

- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<./hybrid-prefix-cache-periodic-state-anchors.md>)
- [Multi-session prefix cache: park idle conversation lineages' KV/state in host RAM and restore on return](<./multi-session-prefix-cache-host-parking.md>)
- [Prompt prefix reuse by longest common token-id prefix across sessions](<./longest-common-token-prefix-reuse.md>)
- [DFlash/DFlash2 block-diffusion drafter](<../speculative/dflash-block-diffusion-drafter.md>)
- [Store the speculative draft model's KV in the target's sliding-window slots](<../speculative/draft-kv-in-target-swa-slots.md>)
- [Snapshot-based recurrent/conv state rollback after rejected drafts](<../linear-attention-ssm/snapshot-recurrent-state-rollback.md>)
- [Confidence-based early stop of drafting](<../speculative/confidence-early-stop-drafting.md>)
- [In-kernel GDN prefix-cache snapshot at chunk boundaries](<../linear-attention-ssm/gdn-in-kernel-prefix-snapshot.md>)
- [Bounded sliding-window draft KV compacted in place with a logical absolute start](<./compacted-sliding-window-draft-kv-logical-start.md>)

<!-- END GENERATED REFERENCES -->
