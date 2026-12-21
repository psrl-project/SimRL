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

std::vector<int> LinearStateManager::new_indices(const Request& req,
                                                  int start_tokens,
                                                  int end_tokens) const {
  std::vector<int> out;
  if (mode_ == "none") {
    if (!has_state(req)) out.push_back(0);
    return out;
  }
  auto it = held_.find(req.rid);
  int lo = blocks_for(start_tokens, block_size_);
  int hi = blocks_for(end_tokens, block_size_);
  for (int j = lo; j < hi; ++j) {
    if (it == held_.end() || it->second.find(j) == it->second.end()) {
      out.push_back(j);
    }
  }
  return out;
}

StatePlan LinearStateManager::plan(const Request& req, int start_tokens,
                                    int end_tokens,
                                    KvBlock* hit_state_block) const {
  StatePlan out;
  out.prunable = prunable(req, start_tokens);
  auto it = held_.find(req.rid);
  if (it != held_.end()) {
    for (int j : out.prunable) {
      if (it->second.at(j)->ref_cnt == 1) ++out.freed;
    }
  }
  out.new_count = static_cast<int>(new_indices(req, start_tokens, end_tokens).size());
  out.revivable =
      (hit_state_block != nullptr && hit_state_block->ref_cnt == 0) ? 1 : 0;
  return out;
}

std::optional<std::pair<int, KvBlock*>> LinearStateManager::find_hit(
    const Request& req, int max_blocks) const {
  if (mode_ != "align" || !enable_caching_) return std::nullopt;
  for (int j = max_blocks - 1; j >= 0; --j) {
    KvBlock* block = pool_->cached_block(state_block_hash_at(req, block_size_, j));
    if (block != nullptr) return std::make_pair(j, block);
  }
  return std::nullopt;
}

}  // namespace srl::engine
