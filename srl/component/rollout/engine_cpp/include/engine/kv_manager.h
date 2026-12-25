// srl/component/rollout/engine_cpp/include/engine/kv_manager.h
//
// Per-instance KV cache manager: the engine's view of the block pool.
//
// Port of srl/component/rollout/engine/kv/manager.py. RolloutInstance talks
// to this and never to BlockPool directly, so occupancy accounting and hit
// lookup stay in one place.
#pragma once

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "engine/block.h"
#include "engine/lineage.h"
#include "engine/linear_state.h"
#include "engine/pool.h"
#include "engine/request.h"
#include "engine/undo.h"

namespace srl::engine {

// Attention blocks `[0, k)`, the state snapshot at block `k-1`, `k * B` tokens
// the request may resume from, and how far the attention group reached alone.
// Mirrors `PrefixHit` in kv/hit.py.
struct PrefixHit {
  std::vector<KvBlock*> attention_blocks;
  KvBlock* state_block = nullptr;
  int tokens = 0;
  // Tokens the attention group alone could serve, before the state group
  // truncated the hit. vLLM's `longest_hit_length`: the scheduler pins a chunk
  // stop here so the state at that position gets cached for later requests
  // (`vllm/v1/core/kv_cache_manager.py:268`). Equals `tokens` when the two
  // groups agree, and may be non-zero while `tokens` is 0.
  int attention_tokens = 0;
  // The state snapshot this hit would have taken was published earlier in the
  // same scheduler step, so vLLM refuses to schedule the request at all
  // (`single_type_kv_cache_manager.py:1430`). It still reports what the scan
  // matched, because vLLM counts the hit in `get_computed_blocks` before
  // `allocate_slots` can refuse it (`vllm/v1/core/kv_cache_manager.py:273`).
  // `state_block` stays null, and `allocate` rejects such a hit outright.
  bool deferred = false;
};

// The manager as plain ids and counters. Each held list keeps the order the
// request took its blocks in, which decides the order they are freed in.
struct KvState {
  PoolState pool;
  std::vector<std::pair<int, std::vector<int>>> held;  // by request id
  std::vector<std::pair<int, int>> n_cached;           // by request id
  std::string mamba_cache_mode = "off";
  // rid -> (state block index, block id), ascending by index.
  std::vector<std::pair<int, std::vector<std::pair<int, int>>>> linear_held;
  std::vector<std::pair<int, int>> linear_cached;  // by request id
  int queries = 0;
  int hits = 0;
};

class KvCacheManager {
 public:
  // Args:
  //   num_blocks: Pool capacity.
  //   block_size: Tokens per block.
  //   enable_caching: When false no hash is recorded, so nothing hits.
  //   mamba_cache_mode: "off" for a pure-attention model, otherwise the
  //       linear-state group's lifecycle: "none" (one state block per request,
  //       no prefix reuse) or "align" (a snapshot per block boundary, so a hit
  //       needs attention and state both cached).
  KvCacheManager(int num_blocks, int block_size = 16,
                 bool enable_caching = true,
                 std::string mamba_cache_mode = "off");

  KvCacheManager(const KvCacheManager&) = delete;
  KvCacheManager& operator=(const KvCacheManager&) = delete;
  KvCacheManager(KvCacheManager&&) = delete;
  KvCacheManager& operator=(KvCacheManager&&) = delete;

  int block_size() const { return block_size_; }
  bool enable_caching() const { return enable_caching_; }
  const std::string& mamba_cache_mode() const { return mamba_cache_mode_; }
  int num_used_blocks() const { return pool_.num_used_blocks(); }
  int num_free_blocks() const { return pool_.num_free_blocks(); }
  double usage() const { return pool_.usage(); }

  // How many blocks this request currently holds, attention plus state.
  int blocks_held(const Request& req) const;

  // Access the underlying pool (for free_list_ids, etc.).
  BlockPool& pool() { return pool_; }
  const BlockPool& pool() const { return pool_; }

  // The linear-state group, or nullptr when `mamba_cache_mode` is "off".
  LinearStateManager* linear() { return linear_.get(); }
  const LinearStateManager* linear() const { return linear_.get(); }

  // Open a scheduler step, as vLLM's `KVCacheManager.new_step_starts`.
  // Snapshots hashed during the previous step become adoptable here, which is
  // the only way a deferred hit ever clears.
  void new_step_starts();

  // The longest prefix every group can serve, as the cache holds it now.
  // A read-only question about cache contents, answered by the pool alone.
  // The scheduling rule that a state snapshot published in this same step
  // cannot be resumed from yet belongs to `get_computed_blocks`, so a router or
  // a forecast reading this sees the same answer whether or not a step is in
  // flight. Peeks a hit without recording a query.
  PrefixHit preview_hit(const Request& req) const;

  // --- Recorded overloads (speculative / undo-tracked paths) ---

  // The longest cached prefix of this request's context, with counters.
  // vLLM's `KVCacheManager.get_computed_blocks`, the lookup half of an
  // admission whose answer the caller hands to `allocate_slots`. Being the
  // scheduling lookup, this is the one query that consults the step epoch: a
  // hit landing on a state snapshot published since `new_step_starts` comes
  // back deferred rather than falling back to an older snapshot.
  PrefixHit get_computed_blocks(const Request& req, UndoLog& log);
  // Reserve room for `n_tokens` more of this request, or refuse with nullopt
  // and no mutation. The single admission entry, ported from vLLM's
  // `KVCacheManager.allocate_slots`. Returns the newly allocated attention
  // blocks, empty when the hit already covered the increment.
  std::optional<std::vector<KvBlock*>> allocate_slots(
      const Request& req, int n_tokens, const PrefixHit& hit,
      bool full_sequence_must_fit, UndoLog& log);
  void free(const Request& req, UndoLog& log);
  void reset_hashes(UndoLog& log);

  // --- NullRecorder overloads (committed paths) ---

  PrefixHit get_computed_blocks(const Request& req, NullRecorder&);
  std::optional<std::vector<KvBlock*>> allocate_slots(
      const Request& req, int n_tokens, const PrefixHit& hit,
      bool full_sequence_must_fit, NullRecorder&);
  void free(const Request& req, NullRecorder&);
  void reset_hashes(NullRecorder&);

  // Read-only: does not record a query.
  int peek_hit_tokens(const Request& req) const;

  // Diagnostic counters (public for FieldSnapshot3 access).
  int queries = 0;
  int hits = 0;

  // The whole manager as plain data, with both maps in request id order.
  KvState state() const;

  // Replace the manager's contents with `state`. Throws std::invalid_argument
  // and changes nothing if `state` is not one the engine could be in. On top of
  // the pool's own checks, a held list must name only blocks in the pool, a
  // request may be held once, and each block's reference count must equal the
  // number of held lists naming it (attention and state combined). That last
  // rule also refuses a held list that names a free block, since a free block
  // has no references.
  void restore(const KvState& state);

  // Read-only views for state comparison in tests and debugging.
  const std::unordered_map<int, std::vector<KvBlock*>>& held() const { return held_; }
  const std::unordered_map<int, int>& n_cached() const { return n_cached_; }

 private:
  friend struct HeldBlocksRestore;
  friend struct HeldBlocksTruncate;
  friend struct CachedCountsRestore;
  friend struct LinearHeldRestore;
  friend struct LinearCachedRestore;

  PrefixHit lookup_hit(const Request& req, bool defer_same_step) const;

  template <typename Recorder>
  PrefixHit get_computed_blocks_impl(const Request& req, Recorder& rec);

  template <typename Recorder>
  std::optional<std::vector<KvBlock*>> allocate_slots_impl(
      const Request& req, int n_tokens, const PrefixHit& hit,
      bool full_sequence_must_fit, Recorder& rec);

  template <typename Recorder>
  void free_impl(const Request& req, Recorder& rec);

  template <typename Recorder>
  void reset_hashes_impl(Recorder& rec);

  int attention_held(const Request& req) const;
  // Block index of the hit's state snapshot, empty when there is none.
  std::optional<int> hit_state_index(const PrefixHit& hit) const;
  int new_blocks_needed(const Request& req, int n_tokens,
                        const std::vector<KvBlock*>& hit_blocks) const;
  // Free blocks `n_tokens` more of this request would consume, net.
  int blocks_to_allocate(const Request& req, int n_tokens,
                         const PrefixHit& hit) const;
  template <typename Recorder>
  void cache_full_blocks(const Request& req, std::vector<KvBlock*>& held,
                         int n_hit_blocks, int n_tokens, Recorder& rec);

  HeldBlocksRestore capture_held(int rid) const;
  HeldBlocksTruncate capture_held_length(int rid) const;

  int block_size_;
  bool enable_caching_;
  std::string mamba_cache_mode_;
  BlockPool pool_;
  std::unique_ptr<LinearStateManager> linear_;
  std::unordered_map<int, std::vector<KvBlock*>> held_;
  std::unordered_map<int, int> n_cached_;
};

}  // namespace srl::engine
