// srl/component/rollout/engine_cpp/src/undo.cc
#include "engine/undo.h"

#include <stdexcept>
#include <string>

#include "engine/free_list.h"
#include "engine/instance.h"
#include "engine/kv_manager.h"
#include "engine/linear_state.h"
#include "engine/pool.h"
#include "engine/queue.h"

namespace srl::engine {

void UndoLog::rollback() {
  if (entries_.empty()) {
    throw std::runtime_error("Cannot roll back an empty undo log.");
  }
  for (auto it = entries_.rbegin(); it != entries_.rend(); ++it) {
    std::visit([](auto& e) { e.restore(); }, *it);
  }
  clear();
}

void FreeListRelink::restore() {
  list->relink(block, prev, next);
}

void FreeListDetach::restore() {
  list->detach(block);
}

void HashMapChanged::restore() {
  for (auto it = changes.rbegin(); it != changes.rend(); ++it) {
    if (it->old_block == nullptr) {
      map->erase(it->key);
    } else {
      (*map)[it->key] = it->old_block;
    }
  }
}

RequestSnapshot RequestSnapshot::capture(const RequestPtr& r) {
  return {
      r.get(),
      r->prefilled,
      r->generated,
      r->status,
      r->complete_time,
      r->num_preemptions,
      r->num_aborts,
      r->reprefill_tokens,
      r->prefix_hit_tokens,
      r->shared_prefix_boundary,
      r->segments.empty() ? 0 : r->segments.back().tokens,
      r->segments.size(),
  };
}

void RequestSnapshot::restore() {
  req->prefilled = prefilled;
  req->generated = generated;
  req->status = status;
  req->complete_time = complete_time;
  req->num_preemptions = num_preemptions;
  req->num_aborts = num_aborts;
  req->reprefill_tokens = reprefill_tokens;
  req->prefix_hit_tokens = prefix_hit_tokens;
  req->shared_prefix_boundary = shared_prefix_boundary;
  req->segments.resize(seg_count);
  if (!req->segments.empty()) {
    req->segments.back().tokens = seg_tail_tokens;
  }
}

// --- FieldSnapshot3: kEvictionCount and kCounters are Task 4, kInstanceScalars is Task 5 ---

void FieldSnapshot3::restore() {
  switch (kind) {
    case Kind::kEvictionCount: {
      auto* pool = static_cast<BlockPool*>(target);
      pool->eviction_count = i0;
      break;
    }
    case Kind::kCounters: {
      auto* mgr = static_cast<KvCacheManager*>(target);
      mgr->queries = i0;
      mgr->hits = i1;
      break;
    }
    case Kind::kInstanceScalars: {
      auto* inst = static_cast<RolloutInstance*>(target);
      // Fields stored: d0 = t_local_, i0 = n_preemptions_.
      inst->t_local_ = d0;
      inst->n_preemptions_ = i0;
      break;
    }
  }
}

void VectorRestore::restore() {
  auto* inst = static_cast<RolloutInstance*>(instance);
  if (which == Which::kWaiting) {
    inst->waiting_ = create_request_queue(inst->scheduling_policy_);
    for (const auto& req : old_list) inst->waiting_->add_request(req);
  } else {
    inst->running_ = std::move(old_list);
  }
}

void VectorTruncate::restore() {
  auto* inst = static_cast<RolloutInstance*>(target);
  if (which == Which::kCompleted) {
    inst->completed_.resize(old_size);
  } else if (which == Which::kStepStats) {
    inst->step_stats_.resize(old_size);
  } else {
    // kSegments is handled by RequestSnapshot::restore.
    throw std::runtime_error(
        "VectorTruncate::restore(kSegments) should be handled by "
        "RequestSnapshot.");
  }
}

void HashMapBulkRestore::restore() {
  // Merge the cleared pairs back into the pool's map (Python: dict.update).
  for (auto& [hash, block] : old_entries) {
    pool->hash_to_block_[hash] = block;
    block->reset_hash();
    block->set_hash(hash);
  }
}

void HeldBlocksRestore::restore() {
  if (existed) {
    manager->held_[rid] = std::move(old_blocks);
  } else {
    manager->held_.erase(rid);
  }
  if (old_n_cached.has_value()) {
    manager->n_cached_[rid] = old_n_cached.value();
  } else {
    manager->n_cached_.erase(rid);
  }
}

void HeldBlocksTruncate::restore() {
  if (existed) {
    // Anything that erased this list after the allocation was a free, which
    // journals the whole list and is restored first, so the entry is present.
    auto it = manager->held_.find(rid);
    if (it == manager->held_.end() || it->second.size() < old_size) {
      throw std::logic_error(
          "Held list for request " + std::to_string(rid) +
          " is shorter than before the allocation being undone.");
    }
    it->second.resize(old_size);
  } else {
    manager->held_.erase(rid);
  }
  if (old_n_cached.has_value()) {
    manager->n_cached_[rid] = old_n_cached.value();
  } else {
    manager->n_cached_.erase(rid);
  }
}

void CachedCountsRestore::restore() {
  for (auto& [k, v] : old_counts) {
    manager->n_cached_[k] = v;
  }
}

void LinearHeldRestore::restore() {
  if (existed) {
    manager->held_[rid] = std::move(old_held);
  } else {
    manager->held_.erase(rid);
  }
  if (old_cached.has_value()) {
    manager->cached_[rid] = old_cached.value();
  } else {
    manager->cached_.erase(rid);
  }
}

void LinearCachedRestore::restore() {
  manager->cached_ = std::move(old_cached);
}

}  // namespace srl::engine
