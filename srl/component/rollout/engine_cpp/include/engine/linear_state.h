// srl/component/rollout/engine_cpp/include/engine/linear_state.h
//
// The linear-attention (GDN/mamba) state group: per-request state blocks and
// snapshots.
//
// Port of srl/component/rollout/engine/kv/linear_state.py. Block index `j`
// holds the state after token `(j+1) * block_size`.
#pragma once

#include <algorithm>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "engine/block.h"
#include "engine/lineage.h"
#include "engine/pool.h"
#include "engine/request.h"
#include "engine/undo.h"

namespace srl::engine {

// Where a snapshot lookup landed: a block to adopt, or a deferral. `deferred`
// means the snapshot at `index` was published earlier in this same scheduler
// step, so it carries no `block` and the request cannot run yet.
// Mirrors `StateHit` in kv/linear_state.py.
struct StateHit {
  int index = 0;
  KvBlock* block = nullptr;
  bool deferred = false;
};

// What one allocation would prune, free, allocate and revive.
struct StatePlan {
  std::vector<int> prunable;
  int freed = 0;
  int new_count = 0;
  int revivable = 0;
};

class LinearStateManager {
 public:
  // Args:
  //   pool: The shared `BlockPool`.
  //   block_size: Unified block size, matching the attention group.
  //   mode: "none" (one block per request, no snapshots) or "align" (vLLM
  //       align mode: one running block, snapshotted only when a step ends on
  //       a block boundary, rightmost hit).
  //   enable_caching: When false no snapshot hash is recorded, so nothing hits.
  LinearStateManager(BlockPool& pool, int block_size, std::string mode,
                     bool enable_caching = true);

  int blocks_held(const Request& req) const;
  // Held state block indices, ascending.
  std::vector<int> held_indices(const Request& req) const;
  // Held state blocks, ordered by their index.
  std::vector<KvBlock*> held_blocks(const Request& req) const;
  bool has_state(const Request& req) const;
  // Indices below this are older than the running block.
  int prune_threshold(int start_tokens) const;
  // Held blocks the next allocation would return to the free list.
  int freed_by_prune(const Request& req, int start_tokens) const;
  // Held state blocks the next allocation would prune, in index order.
  std::vector<KvBlock*> prunable_blocks(const Request& req,
                                        int start_tokens) const;
  StatePlan plan(const Request& req, int start_tokens, int end_tokens,
                 std::optional<int> hit_state_index,
                 KvBlock* hit_state_block) const;

  // Prune, touch the hit snapshot, allocate new blocks, cache snapshots.
  template <typename Recorder>
  std::vector<KvBlock*> allocate(const Request& req, int start_tokens,
                                 int end_tokens,
                                 std::optional<int> hit_state_index,
                                 KvBlock* hit_state_block, Recorder& rec);

  template <typename Recorder>
  void free(const Request& req, Recorder& rec);

  template <typename Recorder>
  void reset_hashes(Recorder& rec);

  // Open a scheduler step, making the previous step's snapshots adoptable.
  void new_step_starts() { cached_this_step_.clear(); }

  // Rightmost state snapshot with index `< max_blocks`, deferred or cached.
  //
  // `defer_same_step` is what separates a scheduling question from a read-only
  // one: a snapshot hashed since `new_step_starts` cannot be resumed from in
  // this same step, so vLLM refuses the request outright rather than falling
  // back to an older snapshot (`single_type_kv_cache_manager.py:1430`). When
  // the step epoch is consulted, one right-to-left scan decides both whether a
  // snapshot is reusable and whether it was published too recently, so the two
  // answers about which index this request resumes from can never disagree.
  std::optional<StateHit> find_hit(const Request& req, int max_blocks,
                                   bool defer_same_step) const;

  // Hash of the snapshot an allocation ending at `end_tokens` publishes.
  //
  // Empty when this mode caches nothing, or when `end_tokens` does not land on
  // a block boundary: the running state then covers a partial block, which
  // vLLM never hashes.
  std::optional<BlockHash> snapshot_hash_at_end(const Request& req,
                                                int end_tokens) const;

  const std::string& mode() const { return mode_; }
  bool enable_caching() const { return enable_caching_; }
  const std::unordered_map<int, std::map<int, KvBlock*>>& held() const {
    return held_;
  }
  const std::unordered_map<int, int>& cached() const { return cached_; }

 private:
  friend class KvCacheManager;
  friend struct LinearHeldRestore;
  friend struct LinearCachedRestore;

  std::vector<int> prunable(const Request& req, int start_tokens) const;
  // Block indices this allocation materializes, at most one. See
  // `_new_indices` in kv/linear_state.py for why `hit_state_index` counts as
  // held before it is in the map.
  std::vector<int> new_indices(const Request& req, int end_tokens,
                               std::optional<int> hit_state_index) const;

  template <typename Recorder>
  void cache_snapshots(const Request& req, int end_tokens, Recorder& rec);

  BlockPool* pool_;
  int block_size_;
  std::string mode_;
  bool enable_caching_;
  std::unordered_map<int, std::map<int, KvBlock*>> held_;
  std::unordered_map<int, int> cached_;
  // Mirrors vLLM's `MambaManager.cached_blocks_this_step`: the snapshots
  // hashed since `new_step_starts`. Only the scheduling lookup reads it, inside
  // the step that emptied it, so it needs no undo entry.
  BlockHashSet cached_this_step_;
};

template <typename Recorder>
std::vector<KvBlock*> LinearStateManager::allocate(
    const Request& req, int start_tokens, int end_tokens,
    std::optional<int> hit_state_index, KvBlock* hit_state_block,
    Recorder& rec) {
  rec.record_once(
      JournalKey::of(this, JournalKey::kLinearHeld,
                     static_cast<uint32_t>(req.rid)),
      [this, rid = req.rid]() -> UndoEntry {
        auto it = held_.find(rid);
        bool existed = (it != held_.end());
        std::map<int, KvBlock*> old_held;
        if (existed) old_held = it->second;
        auto cit = cached_.find(rid);
        std::optional<int> old_cached;
        if (cit != cached_.end()) old_cached = cit->second;
        return LinearHeldRestore{this, rid, existed, std::move(old_held),
                                 old_cached};
      });

  auto& held = held_[req.rid];
  for (int j : prunable(req, start_tokens)) {
    auto it = held.find(j);
    KvBlock* block = it->second;
    held.erase(it);
    std::vector<KvBlock*> one{block};
    pool_->free_blocks(one, rec);
  }

  if (hit_state_block != nullptr) {
    if (!hit_state_index.has_value() || *hit_state_index < 0) {
      throw std::invalid_argument(
          "A hit state block needs a non-negative hit_state_index.");
    }
    std::vector<KvBlock*> one{hit_state_block};
    pool_->touch(one, rec);
    int index = hit_state_index.value();
    held[index] = hit_state_block;
    auto cit = cached_.find(req.rid);
    int prev = (cit != cached_.end()) ? cit->second : 0;
    cached_[req.rid] = std::max(prev, index + 1);
  }

  std::vector<int> indices = new_indices(req, end_tokens, hit_state_index);
  std::vector<KvBlock*> fresh;
  if (!indices.empty()) {
    fresh = pool_->new_blocks(static_cast<int>(indices.size()), rec);
  }
  for (size_t i = 0; i < indices.size(); ++i) {
    held[indices[i]] = fresh[i];
  }

  cache_snapshots(req, end_tokens, rec);
  return fresh;
}

template <typename Recorder>
void LinearStateManager::free(const Request& req, Recorder& rec) {
  rec.record_once(
      JournalKey::of(this, JournalKey::kLinearHeld,
                     static_cast<uint32_t>(req.rid)),
      [this, rid = req.rid]() -> UndoEntry {
        auto it = held_.find(rid);
        bool existed = (it != held_.end());
        std::map<int, KvBlock*> old_held;
        if (existed) old_held = it->second;
        auto cit = cached_.find(rid);
        std::optional<int> old_cached;
        if (cit != cached_.end()) old_cached = cit->second;
        return LinearHeldRestore{this, rid, existed, std::move(old_held),
                                 old_cached};
      });

  auto it = held_.find(req.rid);
  if (it != held_.end()) {
    std::vector<KvBlock*> ordered;
    ordered.reserve(it->second.size());
    for (auto rit = it->second.rbegin(); rit != it->second.rend(); ++rit) {
      ordered.push_back(rit->second);
    }
    held_.erase(it);
    if (!ordered.empty()) pool_->free_blocks(ordered, rec);
  }
  cached_.erase(req.rid);
}

template <typename Recorder>
void LinearStateManager::reset_hashes(Recorder& rec) {
  rec.record_once(JournalKey::of(this, JournalKey::kLinearCached),
                  [this]() -> UndoEntry {
                    return LinearCachedRestore{this, cached_};
                  });
  cached_.clear();
}

template <typename Recorder>
void LinearStateManager::cache_snapshots(const Request& req, int end_tokens,
                                         Recorder& rec) {
  if (mode_ != "align" || !enable_caching_) return;
  int n_full = end_tokens / block_size_;
  auto cit = cached_.find(req.rid);
  int n_cached = (cit != cached_.end()) ? cit->second : 0;
  if (n_cached >= n_full) return;

  // The one real block this request owns is the running state, and it answers
  // for a whole number of blocks only when the allocation ends on a boundary.
  // A chunk ending mid-block holds the state of a later token than any boundary
  // it crossed, so no hash of those boundaries is serviceable. vLLM never
  // reaches that case, because its scheduler splits prefill on the block grid
  // (`sched/scheduler.py:355`, `single_type_kv_cache_manager.py:1620`).
  std::optional<BlockHash> block_hash = snapshot_hash_at_end(req, end_tokens);
  if (block_hash.has_value()) {
    auto hit = held_.find(req.rid);
    if (hit != held_.end()) {
      auto bit = hit->second.find(n_full - 1);
      if (bit != hit->second.end() && !bit->second->block_hash.has_value()) {
        std::vector<KvBlock*> blocks{bit->second};
        std::vector<BlockHash> hashes{*block_hash};
        pool_->cache_full_blocks(blocks, hashes, 0, 1, rec, 0);
        // Where vLLM's `MambaManager.cache_blocks` marks the hash it wrote
        // (`single_type_kv_cache_manager.py:1643`).
        cached_this_step_.insert(*block_hash);
      }
    }
  }
  cached_[req.rid] = n_full;
}

}  // namespace srl::engine
