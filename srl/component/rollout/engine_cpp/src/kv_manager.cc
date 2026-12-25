// srl/component/rollout/engine_cpp/src/kv_manager.cc
#include "engine/kv_manager.h"

#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>

namespace srl::engine {

namespace {

// Blocks needed to hold n_tokens, rounding up.
int blocks_for(int n_tokens, int block_size) {
  return (n_tokens + block_size - 1) / block_size;
}

}  // namespace

// --- Constructor ---

KvCacheManager::KvCacheManager(int num_blocks, int block_size,
                               bool enable_caching,
                               std::string mamba_cache_mode)
    : block_size_(block_size),
      enable_caching_(enable_caching),
      mamba_cache_mode_(std::move(mamba_cache_mode)),
      pool_(num_blocks, enable_caching) {
  if (block_size <= 0) {
    throw std::invalid_argument(
        "Expected block_size > 0, got " + std::to_string(block_size) + ".");
  }
  if (mamba_cache_mode_ != "off" && mamba_cache_mode_ != "none" &&
      mamba_cache_mode_ != "align") {
    throw std::invalid_argument(
        "Expected mamba_cache_mode 'off', 'none' or 'align', got '" +
        mamba_cache_mode_ + "'.");
  }
  if (mamba_cache_mode_ != "off") {
    linear_ = std::make_unique<LinearStateManager>(pool_, block_size_,
                                                   mamba_cache_mode_,
                                                   enable_caching_);
  }
}

// --- State save and restore ---

KvState KvCacheManager::state() const {
  KvState out;
  out.pool = pool_.state();
  for (const auto& [rid, blocks] : held_) {
    std::vector<int> ids;
    ids.reserve(blocks.size());
    for (const auto* block : blocks) ids.push_back(block->block_id);
    out.held.emplace_back(rid, std::move(ids));
  }
  std::sort(out.held.begin(), out.held.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  out.n_cached.assign(n_cached_.begin(), n_cached_.end());
  std::sort(out.n_cached.begin(), out.n_cached.end());
  out.mamba_cache_mode = mamba_cache_mode_;
  if (linear_) {
    std::vector<std::pair<int, std::vector<std::pair<int, int>>>> linear_held;
    for (const auto& [rid, blocks] : linear_->held()) {
      std::vector<std::pair<int, int>> entries;
      entries.reserve(blocks.size());
      for (const auto& [j, block] : blocks) {
        entries.emplace_back(j, block->block_id);
      }
      linear_held.emplace_back(rid, std::move(entries));
    }
    std::sort(linear_held.begin(), linear_held.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    out.linear_held = std::move(linear_held);
    out.linear_cached.assign(linear_->cached().begin(),
                             linear_->cached().end());
    std::sort(out.linear_cached.begin(), out.linear_cached.end());
  }
  out.queries = queries;
  out.hits = hits;
  return out;
}

void KvCacheManager::restore(const KvState& state) {
  if (state.mamba_cache_mode != mamba_cache_mode_) {
    throw std::invalid_argument(
        "KV state has mamba_cache_mode '" + state.mamba_cache_mode +
        "' but the manager runs '" + mamba_cache_mode_ + "'.");
  }
  // The pool first. A block that is free has no references, so a held list that
  // names one disagrees with the reference counts and is refused below.
  pool_.validate(state.pool);
  const auto& blocks = state.pool.blocks;
  const int n = static_cast<int>(blocks.size());
  std::vector<int> holders(n, 0);
  std::unordered_set<int> rids;
  for (const auto& [rid, ids] : state.held) {
    if (!rids.insert(rid).second) {
      throw std::invalid_argument("Request " + std::to_string(rid) +
                                  " is held twice.");
    }
    for (int id : ids) {
      if (id < 0 || id >= n) {
        throw std::invalid_argument("Request " + std::to_string(rid) +
                                    " holds block " + std::to_string(id) +
                                    ", outside the pool.");
      }
      ++holders[id];
    }
  }
  std::unordered_set<int> linear_rids;
  for (const auto& [rid, entries] : state.linear_held) {
    if (!linear_rids.insert(rid).second) {
      throw std::invalid_argument("Request " + std::to_string(rid) +
                                  " holds linear state twice.");
    }
    std::unordered_set<int> indices;
    for (const auto& [index, id] : entries) {
      if (!indices.insert(index).second) {
        throw std::invalid_argument(
            "Request " + std::to_string(rid) +
            " holds linear state index " + std::to_string(index) + " twice.");
      }
      if (index < 0) {
        throw std::invalid_argument(
            "Request " + std::to_string(rid) +
            " holds a negative linear state index " + std::to_string(index) +
            ".");
      }
      if (state.mamba_cache_mode == "none" &&
          (entries.size() > 1 || index != 0)) {
        throw std::invalid_argument(
            "Request " + std::to_string(rid) +
            " holds linear state blocks outside none mode's single block 0.");
      }
      if (id < 0 || id >= n) {
        throw std::invalid_argument(
            "Request " + std::to_string(rid) + " holds linear state block " +
            std::to_string(id) + ", outside the pool.");
      }
      ++holders[id];
    }
  }
  for (int id = 0; id < n; ++id) {
    if (blocks[id].ref_cnt != holders[id]) {
      throw std::invalid_argument(
          "Block " + std::to_string(id) + " has " +
          std::to_string(blocks[id].ref_cnt) + " references but " +
          std::to_string(holders[id]) + " holders.");
    }
  }
  std::unordered_set<int> cached_rids;
  for (const auto& [rid, count] : state.n_cached) {
    if (!cached_rids.insert(rid).second) {
      throw std::invalid_argument("Request " + std::to_string(rid) +
                                  " has two cached counts.");
    }
  }
  std::unordered_set<int> linear_cached_rids;
  for (const auto& [rid, count] : state.linear_cached) {
    if (!linear_cached_rids.insert(rid).second) {
      throw std::invalid_argument("Request " + std::to_string(rid) +
                                  " has two linear cached counts.");
    }
    if (count < 0) {
      throw std::invalid_argument("Request " + std::to_string(rid) +
                                  " has a negative linear cached count.");
    }
    if (mamba_cache_mode_ != "align") {
      throw std::invalid_argument(
          "Linear cached counts are only kept in align mode.");
    }
  }
  pool_.restore(state.pool);

  held_.clear();
  for (const auto& [rid, ids] : state.held) {
    auto& list = held_[rid];
    list.reserve(ids.size());
    for (int id : ids) list.push_back(pool_.block(id));
  }
  n_cached_.clear();
  for (const auto& [rid, count] : state.n_cached) n_cached_[rid] = count;
  if (linear_) {
    auto& held = linear_->held_;
    auto& cached = linear_->cached_;
    held.clear();
    for (const auto& [rid, entries] : state.linear_held) {
      auto& map = held[rid];
      for (const auto& [index, id] : entries) {
        map[index] = pool_.block(id);
      }
    }
    cached.clear();
    for (const auto& [rid, count] : state.linear_cached) cached[rid] = count;
  }
  queries = state.queries;
  hits = state.hits;
}

// --- Read-only methods ---

int KvCacheManager::attention_held(const Request& req) const {
  auto it = held_.find(req.rid);
  return (it != held_.end()) ? static_cast<int>(it->second.size()) : 0;
}

int KvCacheManager::blocks_held(const Request& req) const {
  int state = linear_ ? linear_->blocks_held(req) : 0;
  return attention_held(req) + state;
}

std::optional<int> KvCacheManager::hit_state_index(const PrefixHit& hit) const {
  if (hit.state_block == nullptr) return std::nullopt;
  return hit.tokens / block_size_ - 1;
}

void KvCacheManager::new_step_starts() {
  if (linear_) linear_->new_step_starts();
}

PrefixHit KvCacheManager::lookup_hit(const Request& req,
                                     bool defer_same_step) const {
  if (!enable_caching_) return PrefixHit{};

  // A hash carries chained semantics, so the walk stops at the first miss.
  std::vector<KvBlock*> hit;
  for (const BlockHash& block_hash : block_hashes(req, block_size_)) {
    KvBlock* block = pool_.cached_block(block_hash);
    if (block == nullptr) break;
    hit.push_back(block);
  }

  // A full hit must still leave one block of work to do.
  if (!hit.empty() &&
      static_cast<int>(hit.size()) * block_size_ >=
          req.prompt_len + req.generated) {
    hit.pop_back();
  }

  const int attention_tokens = static_cast<int>(hit.size()) * block_size_;
  if (!linear_) {
    PrefixHit out;
    out.tokens = attention_tokens;
    out.attention_tokens = attention_tokens;
    out.attention_blocks = std::move(hit);
    return out;
  }
  // No snapshot is ever cached in `none` mode, and vLLM does not run the
  // aligned split there either (`vllm/v1/core/sched/scheduler.py:307`), so
  // there is no junction worth pinning.
  if (linear_->mode() == "none") return PrefixHit{};
  auto found = linear_->find_hit(req, static_cast<int>(hit.size()),
                                 defer_same_step);
  if (!found.has_value()) {
    PrefixHit out;
    out.attention_tokens = attention_tokens;
    return out;
  }
  int k = found->index + 1;
  hit.resize(static_cast<size_t>(k));
  if (found->deferred) {
    // The scan matched, and vLLM counts that match in `get_computed_blocks`
    // (`vllm/v1/core/kv_cache_manager.py:273`) before `allocate_slots` refuses
    // the request. `state_block` stays null so the deferred snapshot can never
    // be allocated.
    PrefixHit out;
    out.attention_blocks = std::move(hit);
    out.tokens = k * block_size_;
    out.attention_tokens = attention_tokens;
    out.deferred = true;
    return out;
  }
  PrefixHit out;
  out.attention_blocks = std::move(hit);
  out.state_block = found->block;
  out.tokens = k * block_size_;
  out.attention_tokens = attention_tokens;
  return out;
}

PrefixHit KvCacheManager::preview_hit(const Request& req) const {
  return lookup_hit(req, /*defer_same_step=*/false);
}

int KvCacheManager::peek_hit_tokens(const Request& req) const {
  return preview_hit(req).tokens;
}

int KvCacheManager::new_blocks_needed(
    const Request& req, int n_tokens,
    const std::vector<KvBlock*>& hit_blocks) const {
  int computed = req.prefilled +
                 static_cast<int>(hit_blocks.size()) * block_size_;
  int required = blocks_for(computed + n_tokens, block_size_);
  return required - attention_held(req) -
         static_cast<int>(hit_blocks.size());
}

int KvCacheManager::blocks_to_allocate(const Request& req, int n_tokens,
                                       const PrefixHit& hit) const {
  int needed = new_blocks_needed(req, n_tokens, hit.attention_blocks);
  int revivable = 0;
  for (KvBlock* b : hit.attention_blocks) {
    if (b->ref_cnt == 0) ++revivable;
  }
  int freed = 0;
  if (linear_) {
    int start = req.prefilled + hit.tokens;
    StatePlan plan = linear_->plan(req, start, start + n_tokens,
                                   hit_state_index(hit), hit.state_block);
    needed += plan.new_count;
    revivable += plan.revivable;
    freed = plan.freed;
  }
  return needed + revivable - freed;
}

HeldBlocksRestore KvCacheManager::capture_held(int rid) const {
  auto it = held_.find(rid);
  bool existed = (it != held_.end());
  std::vector<KvBlock*> old_blocks;
  if (existed) {
    old_blocks = it->second;  // copy
  }
  std::optional<int> old_n_cached;
  auto cit = n_cached_.find(rid);
  if (cit != n_cached_.end()) {
    old_n_cached = cit->second;
  }
  return HeldBlocksRestore{const_cast<KvCacheManager*>(this), rid, existed,
                           std::move(old_blocks), old_n_cached};
}

HeldBlocksTruncate KvCacheManager::capture_held_length(int rid) const {
  auto it = held_.find(rid);
  bool existed = (it != held_.end());
  size_t old_size = existed ? it->second.size() : 0;
  std::optional<int> old_n_cached;
  auto cit = n_cached_.find(rid);
  if (cit != n_cached_.end()) {
    old_n_cached = cit->second;
  }
  return HeldBlocksTruncate{const_cast<KvCacheManager*>(this), rid, existed,
                            old_size, old_n_cached};
}

// --- Template implementations ---

template <typename Recorder>
PrefixHit KvCacheManager::get_computed_blocks_impl(const Request& req,
                                                   Recorder& rec) {
  if (!enable_caching_) return PrefixHit{};

  // The counter wants how many blocks the lookup covered, which is the length
  // `block_hashes` would return, so it is counted rather than built.
  int n_queried = block_count(req, block_size_);
  PrefixHit hit = lookup_hit(req, /*defer_same_step=*/true);

  // Capture diagnostic counters once per event for rollback.
  rec.record_once(
      JournalKey::of(this, JournalKey::kKvCounters),
      [this]() -> UndoEntry {
        return FieldSnapshot3{this, FieldSnapshot3::Kind::kCounters,
                              0.0, queries, false, hits};
      });
  queries += n_queried;
  hits += static_cast<int>(hit.attention_blocks.size());
  return hit;
}

template <typename Recorder>
void KvCacheManager::cache_full_blocks(const Request& req,
                                       std::vector<KvBlock*>& held,
                                       int n_hit_blocks, int n_tokens,
                                       Recorder& rec) {
  int computed =
      req.prefilled + n_hit_blocks * block_size_;
  int n_full = (computed + n_tokens) / block_size_;
  auto cit = n_cached_.find(req.rid);
  int n_cached = (cit != n_cached_.end()) ? cit->second : n_hit_blocks;
  // Only blocks `[n_cached, n_full)` can gain a hash here, so only their
  // hashes are built. Asking for the whole context would rebuild every id of a
  // 30k-token request on each decode step.
  if (n_cached < n_full) {
    auto hashes = block_hashes(req, block_size_, n_cached, n_full);
    pool_.cache_full_blocks(held, hashes, n_cached, n_full, rec, n_cached);
  }
  n_cached_[req.rid] = n_full;
}

template <typename Recorder>
std::optional<std::vector<KvBlock*>> KvCacheManager::allocate_slots_impl(
    const Request& req, int n_tokens, const PrefixHit& hit,
    bool full_sequence_must_fit, Recorder& rec) {
  if (!hit.attention_blocks.empty() && !enable_caching_) {
    throw std::invalid_argument(
        "Hit blocks passed while prefix caching is disabled.");
  }
  // A deferred hit names blocks the scan matched so the counters can see them,
  // but vLLM refuses the request rather than scheduling it
  // (`single_type_kv_cache_manager.py:1430`).
  if (hit.deferred) {
    return std::nullopt;
  }
  int start = req.prefilled + hit.tokens;
  if (full_sequence_must_fit) {
    int whole = std::max(0, req.prompt_len + req.generated - start);
    if (blocks_to_allocate(req, whole, hit) > num_free_blocks()) {
      return std::nullopt;
    }
  }
  if (blocks_to_allocate(req, n_tokens, hit) > num_free_blocks()) {
    return std::nullopt;
  }

  // Measure the tail before touching `hit.attention_blocks`: after the touch
  // the request's held list already names them, and `new_blocks_needed`
  // subtracts the hit from the pre-allocation held count.
  int needed = new_blocks_needed(req, n_tokens, hit.attention_blocks);
  int n_hit_blocks = static_cast<int>(hit.attention_blocks.size());

  // The held list is only appended to below, so its length is enough to undo it.
  rec.record_once(
      JournalKey::of(this, JournalKey::kHeldBlocks,
                     static_cast<uint32_t>(req.rid)),
      [this, rid = req.rid]() -> UndoEntry { return capture_held_length(rid); });

  // Reserve the attention hit blocks before the linear group allocates, or
  // `new_blocks` could pop a free hit block off the free-list head and hand it
  // to the new state, aliasing the two groups and evicting its attention hash.
  pool_.touch(hit.attention_blocks, rec);
  auto& held = held_[req.rid];
  for (KvBlock* b : hit.attention_blocks) {
    held.push_back(b);
  }

  if (linear_) {
    linear_->allocate(req, start, start + n_tokens, hit_state_index(hit),
                      hit.state_block, rec);
  }

  std::vector<KvBlock*> fresh;
  if (needed > 0) {
    fresh = pool_.new_blocks(needed, rec);
  }
  for (KvBlock* b : fresh) {
    held.push_back(b);
  }

  if (enable_caching_) {
    cache_full_blocks(req, held, n_hit_blocks, n_tokens, rec);
  }
  return fresh;
}

template <typename Recorder>
void KvCacheManager::free_impl(const Request& req, Recorder& rec) {
  // NOTE(claude): Journal the whole list on every free, not once per event. An
  // earlier allocation's entry holds only a length, so rollback (newest first)
  // needs this entry to restore the list before that one cuts it back.
  rec.record_lazy([this, rid = req.rid]() -> UndoEntry { return capture_held(rid); });

  auto it = held_.find(req.rid);
  if (it != held_.end()) {
    // Free in reverse order so the earliest blocks end up at the tail
    // of the free list (evicted last = better LRU for prompt blocks).
    std::vector<KvBlock*> rev(it->second.rbegin(), it->second.rend());
    held_.erase(it);
    pool_.free_blocks(rev, rec);
  }
  n_cached_.erase(req.rid);
  if (linear_) {
    linear_->free(req, rec);
  }
}

template <typename Recorder>
void KvCacheManager::reset_hashes_impl(Recorder& rec) {
  if constexpr (std::is_same_v<Recorder, UndoLog>) {
    rec.record(CachedCountsRestore{this, n_cached_});
  }
  if (linear_) {
    linear_->reset_hashes(rec);
  }
  pool_.reset_hashes(rec);
  n_cached_.clear();
}

// --- Public overloads: UndoLog ---

PrefixHit KvCacheManager::get_computed_blocks(const Request& req,
                                              UndoLog& log) {
  return get_computed_blocks_impl(req, log);
}

std::optional<std::vector<KvBlock*>> KvCacheManager::allocate_slots(
    const Request& req, int n_tokens, const PrefixHit& hit,
    bool full_sequence_must_fit, UndoLog& log) {
  return allocate_slots_impl(req, n_tokens, hit, full_sequence_must_fit, log);
}

void KvCacheManager::free(const Request& req, UndoLog& log) {
  free_impl(req, log);
}

void KvCacheManager::reset_hashes(UndoLog& log) {
  reset_hashes_impl(log);
}

// --- Public overloads: NullRecorder ---

PrefixHit KvCacheManager::get_computed_blocks(const Request& req,
                                              NullRecorder& nr) {
  return get_computed_blocks_impl(req, nr);
}

std::optional<std::vector<KvBlock*>> KvCacheManager::allocate_slots(
    const Request& req, int n_tokens, const PrefixHit& hit,
    bool full_sequence_must_fit, NullRecorder& nr) {
  return allocate_slots_impl(req, n_tokens, hit, full_sequence_must_fit, nr);
}

void KvCacheManager::free(const Request& req, NullRecorder& nr) {
  free_impl(req, nr);
}

void KvCacheManager::reset_hashes(NullRecorder& nr) {
  reset_hashes_impl(nr);
}

}  // namespace srl::engine
