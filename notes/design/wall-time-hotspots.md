# Where the simulator's wall time goes, and what to do about it

Measured 2026-11-25 on the Qwen3.5-9B SWE build at the corrected staleness settings, on
`28.49.198.250`, with telemetry off unless stated. Three methods, because no single one is honest:

- `workflow/validate/experiments/wall_breakdown.py` wraps a fixed set of methods with
  `perf_counter` (about 1.5 us per call, negligible against the totals) and reports inclusive
  seconds. This is the authoritative Python-side split.
- `perf record` on a run with the engine rebuilt from
  `srl/component/rollout/engine_cpp/CMakeLists.txt` at `RelWithDebInfo` (-O2 -g), because the
  checked-in `.so` is stripped and every C++ sample landed on a meaningless nearest symbol. The
  debug build was swapped in for the measurement and the original restored afterwards.
- `workflow/validate/experiments/optimize_probe.py` applies one candidate optimization in-process
  and reports the wall change with the same span and consumed groups.

cProfile was also run and is not quoted: it inflated Python frames enough that one version took
54s where the plain run takes 20s, and it reported the cost model at 51% where the low-overhead
timer says 33%.

## Wall-level split

| point | wall | cost model | `_state` / ledger views | router placement | `_next_batch` | remainder (C++ engine + loop) |
|---|---:|---:|---:|---:|---:|---:|
| b16 v2 disaggregate, off | 40.94s | **13.56s (33.1%)** | **5.48s (13.4%)** | 3.34s (8.2%) | 1.22s (3.0%) | ~16.5s (40%) |
| b16 v1 colocate, off | 40.25s | **13.37s (33.2%)** | **5.18s (12.9%)** | 2.67s (6.6%) | 1.43s (3.6%) | ~16.7s (41%) |
| b64 v1 disaggregate, off | 228.81s | **27.84s (12.1%)** | **61.32s (26.8%)** | 39.78s (17.4%) | 11.99s (5.2%) | ~83s (36%) |

`router placement` is mostly `_state()` again: `_commit_router_placement` builds a full state to
pass to `policy.on_route`, which the base `StalenessPolicy` implements as a no-op and verl_v1 does
not override. The ledger cost therefore dominates both columns at b64.

The split moves with batch size: at b16 the cost model is the biggest Python bucket, at b64 the
ledger is, because `_state()` is O(live groups) and b64 has far more groups.

## Native split (perf cycles, b16 v2 disaggregate, telemetry off)

| symbol | share |
|---|---:|
| `_PyEval_EvalFrameDefault` (the Python interpreter) | 19.0% |
| `std::_Hashtable<BlockHash, KvBlock*>` (`pool.hash_to_block_` and friends) | **14.9%** |
| the same hash table's `_Map_base` / second instantiation | 1.8% |
| undo-log field-snapshot variant | 3.0% |
| `UndoLog::rollback` | 2.2% |
| `pybind11` dispatcher and `function_call` destructor | 2.3% |
| `block_hashes` | 1.1% |
| `KvCacheManager::allocate_impl<UndoLog>` | 0.8% |
| kernel scheduling (`schedule`, `__schedule`, CFS) | ~6% |
| libc malloc/free | ~3.5% |

The single largest native object is the `std::unordered_map<BlockHash, KvBlock*, BlockHashHasher>`
in `srl/component/rollout/engine_cpp/include/engine/pool.h` (node-based, one allocation per entry,
rehashed while growing toward the KV block count). `undo.h` also keeps a whole-map copy in
`HashMapBulkRestore` for the `reset_hashes` path, which copies every node.

## Measured optimization: revision-cached ledger views

`GroupLedger.views()` rebuilds a `GroupView` (including a 16-element member tuple) for every live
group on every `Simulator._state()`, and `_state()` is called 104,743 times in one b64 version. The
ledger changes only through `begin`, `complete` and `drop`, so a revision counter plus a cached
tuple is exact.

| run | baseline | cached | change | span / consumed groups |
|---|---:|---:|---:|---|
| b64 v1 disaggregate | 230.13s | **164.71s** | **-28.4%** | identical (16,964.2s / 64) |
| b16 v2 disaggregate | 40.94s | **36.37s** | **-11.3%** | identical (3,203.8s / 32) |

This is the first thing to do: pure Python, no simulation semantics, and it pays most at the batch
size that hurts most. A probe that additionally skipped the no-op `on_route` state build was
inconclusive (181.15s vs 164.71s), most likely run-to-run variance on a shared host; with the cache
in place that state build is a cache hit and nearly free anyway.

## Ranked candidates

1. **Cache `GroupLedger.views` by revision.** Measured -28% (b64) and -11% (b16). Small change,
   needs a byte-identical telemetry check and a note that `begin`/`complete`/`drop` are the only
   mutators.
2. **Replace the KV block-hash map.** ~17% of cycles in `unordered_map<BlockHash, KvBlock*>` plus
   its rehashing and node allocation. An open-addressing map (absl `flat_hash_map` or
   `ankerl::unordered_dense`) with `reserve(kv_blocks)` should cut most of that; removing the
   whole-map copy in `HashMapBulkRestore` (replace with a journal of cleared keys) removes the rest.
3. **Memoize the remaining cost-model calls in C++.** `step_time` already has `cpp_term_spec`-based
   term memos, but `decode_segment_time`, `decode_steps_within` and `decode_saturated_steps` acquire
   the GIL and call Python on every call (about 104k calls in two b16 versions). Memoize them in
   C++ on `(n_d, ctxsum, k|budget)`; also cache `Surface` objects rather than reconstructing one per
   query (`surface.__init__` was called 278k times).
4. **Undo log:** field-snapshot variants and `rollback` are ~5% in total. The per-key journals are
   already incremental; the remaining whole-object copies are worth a look but are smaller than 1
   and 2.
5. **Python <-> C++ crossings:** pybind dispatch plus destructor ~2.3%. Batching the decode-segment
   queries would help only after 3.

Not worth pursuing: the colocate-specific interrupt (`_take_fleet_offline`, 0.03 us/token), and the
broadcast undo/align/reseed described in `incremental-undo.md` until 1-3 are done, since it is worth
10-15% with telemetry off and 5-8% with standard logging.

## After the wall-opt round (2026-11-26)

Re-measured on the round's head (`3357a5f`) at batch 64, one version, telemetry off, with
`wall_breakdown.py` and with `perf` on a `RelWithDebInfo` build of the same source. The host was
busy, so use the shares, not the absolute seconds.

| bucket (perf cycles) | share |
|---|---:|
| `std::unordered_map<BlockHash, KvBlock*>` operations, both instantiations and `_Map_base` | ~24.6% |
| CPython interpreter (`_PyEval_EvalFrameDefault`, dict/tuple/attribute ops) | ~13.5% |
| undo journal (`UndoLog::rollback`, field-snapshot variant, `HashMapChanged::restore`, `open_log`, held-block restores) | ~12.3% |
| libc malloc/free and consolidation | ~8.7% |
| `block_hashes` (hash computation for the block list) | ~2.6% |
| KV allocate, flat-key insert, block new/cache, engine step | ~7% |

Python-side shares on the same head (`wall_breakdown.py`, wall 187.8s): `cost.step_time` 13.9%,
`_state` 1.9%, `ledger.views` 1.6%, `_commit_router_placement` 1.0%, `decode_segment_time` 0.6%.
The ledger cache removed what was 27% of the same point before the round.

The bottleneck has moved from Python bookkeeping to the C++ block-hash table and its allocations.
Ranked next steps:

1. Replace the node-based `unordered_map<BlockHash, KvBlock*>` with an open-addressing map, the
   option deferred during the round. The only ordered consumer sorts, so results stay identical.
   Expect most of the 24.6% plus a share of the 8.7% allocation cost.
2. Cache each request's block hashes incrementally instead of recomputing the prefix every step.
   It attacks both `block_hashes` and the lookups that follow it.
3. Give the undo journal an arena or small-vector storage; the variant snapshots and per-event log
   setup are ~12%.
4. Porting the decode-segment integrator to C++ would remove the largest Python callback, but it
   needs the PCHIP surfaces on the C++ side, which is a larger project than 1 to 3.

## Round 2: the dense map and lazy prefix hashing (2026-11-28/29)

Did candidates 1 and 2 above, still in the `wall-opt` workspace, still under the byte-identical
invariant. Did not touch the undo journal (3) or the segment integrator (4): both are larger,
semantics-adjacent changes that deserve their own round.

1. **Dense map.** `hash_to_block_` moved from `std::unordered_map<BlockHash, KvBlock*,
   BlockHashHasher>` to `ankerl::unordered_dense::map` (vendored header-only, MIT, tag `v5.3.3`,
   under `engine_cpp/third_party/ankerl/`), one array instead of one node per entry.
   `BlockHashHasher` now mixes all bits of `(is_shared, id, index)` through a 64-bit avalanche
   step and declares `using is_avalanching = void;`, so the map skips its own re-mixing. Nothing
   downstream reads map order: `PoolState::state()` sorts before anything is compared or logged,
   and the Python debug view builds a plain dict.
2. **Lazy prefix hashing.** `block_hashes()` built the whole hash vector before the first lookup;
   `peek_hit_tokens` and `computed_blocks_impl` now call a new `block_hash_at(req, block_size, j)`
   one index at a time and stop at the first miss, which is also what `block_hashes()` itself now
   calls per index, so the two paths cannot disagree.

Verification: the four wall-opt points (`b16_verl_disagg`, `b16_verl_coloc`, `b16_psrl_disagg`,
`b64_verl_disagg`), standard telemetry, logs byte-identical (sha256, file by file) against the
round-1 head at every point, both after the dense map alone and after both changes together. A new
test, `tests/test_engine_cpp_kv_trajectory.py`, pins a sha256 digest of the full block-level KV
state (including `abort_all` bulk resets and their undo) over a seeded stress run against the
value recorded on the pre-round-2 engine; it passes on both the old and the new engine and fails
when the trajectory is perturbed, so it is falsifiable rather than tautological. The existing C++
engine/KV/digest/colocate test files were also run on old, dense-only and dense+lazy builds: all
three give the same 450 passed / 66 failed split, so nothing in this round moved a test outcome
(the 66 pre-existing failures are main-branch drift unrelated to this round — this workspace was
forked before `a19f4a6`, which has since realigned those fixtures on `main`).

Wall time, interleaved A/B against the round-1 head (`3357a5f`), same host, same command:

| point | telemetry | base (`3357a5f`) | head (round 2) | change |
|---|---|---:|---:|---:|
| b16_verl_disagg | off | 33.9s (n=3) | 25.2s (n=3) | -25.7% |
| b16_psrl_disagg | off | 26.5s (n=3) | 19.5s (n=3) | -26.6% |
| b64_verl_disagg | off | 202.8s (n=4) | 143.2s (n=4) | -29.4% |
| b16_verl_disagg | standard | 38.5s (n=4) | 30.2s (n=4) | -21.6% |
| b64_verl_disagg | standard | 222.8s (n=2) | 162.4s (n=2) | -27.1% |

Of the two changes, the dense map did almost all of the work: an isolated A/B (dense-only vs.
round-1 head) gave -22.8% to -26.7%; adding lazy hashing on top of the dense map gave only another
-2.0% to -4.1%. Lazy hashing is kept anyway (it is a correctness-preserving simplification with
one code path instead of two, not just a speed change), but a future round should not expect a
second win of this size from the hash-computation side alone.

Re-profiled `b64_verl_disagg`, 1 version, telemetry off, same `perf -F 999` / `RelWithDebInfo`
method as before, buckets re-drawn now that the map moved:

| bucket (perf cycles) | share |
|---|---:|
| undo journal (`UndoLog::rollback`, field-snapshot variant, `HashMapChanged::restore`, `open_log`, held-block capture/restore) | ~26.7% |
| CPython interpreter | ~13.1% (unchanged from round 1) |
| pool/free-list operations (`BlockPool::new_blocks_impl`, `cached_block`, `cache_full_blocks_impl`) | ~12.9% |
| dense map (`ankerl::unordered_dense::...table<BlockHash, KvBlock*>`) | ~7.8% (down from 24.6%) |
| kernel scheduling | ~5.3% |
| KV allocate path (`KvCacheManager::allocate_impl`, `block_hashes`) | ~4.2% |
| `std::unordered_map<int, ...>` (the `held_`/`n_cached_` maps, untouched by this round) | ~3.2% |
| libc malloc/free | ~2.5% |

The dense map's own cost fell by two-thirds (24.6% → 7.8%), as expected from removing per-entry
node allocation. The undo journal did not get any slower in absolute terms, but its *share* grew
because everything else shrank around it — it is now the largest native bucket. Candidate 3 from
round 1 (an arena or small-vector store for the undo journal, instead of one heap-allocated
`std::variant` push per journaled field) is now the clear next step if there is appetite for a
third round; candidate 4 (porting the decode-segment integrator to C++) remains the largest single
Python bucket but the largest engineering lift.
