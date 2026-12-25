// srl/component/rollout/engine_cpp/src/linear_state.cc
#include "engine/linear_state.h"

#include <algorithm>
#include <stdexcept>

namespace srl::engine {

namespace {

// Blocks needed to hold n_tokens, rounding up.
int blocks_for(int n_tokens, int block_size) {
  return (n_tokens + block_size - 1) / block_size;
}

}  // namespace

LinearStateManager::LinearStateManager(BlockPool& pool, int block_size,
                                       std::string mode, bool enable_caching)
    : pool_(&pool),
      block_size_(block_size),
      mode_(std::move(mode)),
      enable_caching_(enable_caching) {
  if (block_size <= 0) {
    throw std::invalid_argument("Expected block_size > 0, got " +
                                std::to_string(block_size) + ".");
  }
  if (mode_ != "none" && mode_ != "align") {
    throw std::invalid_argument("Expected mode 'none' or 'align', got '" +
                                mode_ + "'.");
  }
}

int LinearStateManager::blocks_held(const Request& req) const {
  auto it = held_.find(req.rid);
  return (it != held_.end()) ? static_cast<int>(it->second.size()) : 0;
}

std::vector<int> LinearStateManager::held_indices(const Request& req) const {
  std::vector<int> out;
  auto it = held_.find(req.rid);
  if (it == held_.end()) return out;
  out.reserve(it->second.size());
  for (const auto& [j, block] : it->second) out.push_back(j);
  return out;
}

std::vector<KvBlock*> LinearStateManager::held_blocks(
    const Request& req) const {
  std::vector<KvBlock*> out;
  auto it = held_.find(req.rid);
  if (it == held_.end()) return out;
  out.reserve(it->second.size());
  for (const auto& [j, block] : it->second) out.push_back(block);
  return out;
}

bool LinearStateManager::has_state(const Request& req) const {
  auto it = held_.find(req.rid);
  return it != held_.end() && !it->second.empty();
}

int LinearStateManager::prune_threshold(int start_tokens) const {
  if (start_tokens <= 0) return 0;
  return (start_tokens - 1) / block_size_;
}

int LinearStateManager::freed_by_prune(const Request& req,
                                       int start_tokens) const {
  auto it = held_.find(req.rid);
  if (it == held_.end()) return 0;
  int count = 0;
  for (int j : prunable(req, start_tokens)) {
    if (it->second.at(j)->ref_cnt == 1) ++count;
  }
  return count;
}

std::vector<KvBlock*> LinearStateManager::prunable_blocks(
    const Request& req, int start_tokens) const {
  std::vector<KvBlock*> out;
  auto it = held_.find(req.rid);
  if (it == held_.end()) return out;
  for (int j : prunable(req, start_tokens)) {
    out.push_back(it->second.at(j));
  }
  return out;
}

std::vector<int> LinearStateManager::prunable(const Request& req,
                                               int start_tokens) const {
  std::vector<int> out;
  if (mode_ == "none") return out;
  auto it = held_.find(req.rid);
  if (it == held_.end()) return out;
  int threshold = prune_threshold(start_tokens);
  for (const auto& [j, block] : it->second) {
    if (j < threshold) out.push_back(j);
  }
  return out;
}

std::vector<int> LinearStateManager::new_indices(
    const Request& req, int end_tokens,
    std::optional<int> hit_state_index) const {
  std::vector<int> out;
  if (mode_ == "none") {
    if (!has_state(req)) out.push_back(0);
    return out;
  }
  // Only the running state block is real. Every index below it is a null block
  // in vLLM: the state is copied forward into the newest block each step, so no
  // earlier index holds anything a later request could read
  // (`single_type_kv_cache_manager.py:1500` `MambaManager.allocate_new_blocks`).
  int required = blocks_for(end_tokens, block_size_);
  if (required <= 0) return out;
  int running = required - 1;
  // `hit_state_index` is the snapshot this allocation is about to adopt. It
  // counts as held even though it is not in the map yet, because `plan` asks
  // before the adoption and `allocate` after it; without it the two disagree by
  // one block whenever the adopted snapshot *is* the running block, which is
  // every `n_tokens == 0` hit adoption.
  if (hit_state_index.has_value() && running == *hit_state_index) return out;
  auto it = held_.find(req.rid);
  if (it != held_.end() && it->second.find(running) != it->second.end()) {
    return out;
  }
  out.push_back(running);
  return out;
}

StatePlan LinearStateManager::plan(const Request& req, int start_tokens,
                                    int end_tokens,
                                    std::optional<int> hit_state_index,
                                    KvBlock* hit_state_block) const {
  StatePlan out;
  out.prunable = prunable(req, start_tokens);
  auto it = held_.find(req.rid);
  if (it != held_.end()) {
    for (int j : out.prunable) {
      if (it->second.at(j)->ref_cnt == 1) ++out.freed;
    }
  }
  out.new_count = static_cast<int>(
      new_indices(req, end_tokens,
                  hit_state_block != nullptr ? hit_state_index : std::nullopt)
          .size());
  out.revivable =
      (hit_state_block != nullptr && hit_state_block->ref_cnt == 0) ? 1 : 0;
  return out;
}

std::optional<StateHit> LinearStateManager::find_hit(
    const Request& req, int max_blocks, bool defer_same_step) const {
  if (mode_ != "align" || !enable_caching_) return std::nullopt;
  for (int j = max_blocks - 1; j >= 0; --j) {
    const BlockHash block_hash = state_block_hash_at(req, block_size_, j);
    if (defer_same_step && cached_this_step_.count(block_hash) > 0) {
      return StateHit{j, nullptr, true};
    }
    KvBlock* block = pool_->cached_block(block_hash);
    if (block != nullptr) return StateHit{j, block, false};
  }
  return std::nullopt;
}

std::optional<BlockHash> LinearStateManager::snapshot_hash_at_end(
    const Request& req, int end_tokens) const {
  if (mode_ != "align" || !enable_caching_) return std::nullopt;
  if (end_tokens <= 0 || end_tokens % block_size_ != 0) return std::nullopt;
  return state_block_hash_at(req, block_size_, end_tokens / block_size_ - 1);
}

}  // namespace srl::engine
