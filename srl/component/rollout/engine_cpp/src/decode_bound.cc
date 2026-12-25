// srl/component/rollout/engine_cpp/src/decode_bound.cc
#include "engine/decode_bound.h"

#include <algorithm>
#include <map>
#include <set>
#include <unordered_map>
#include <vector>

namespace srl::engine {

namespace {

// Blocks needed to hold n_tokens, rounding up.
int blocks_for(int n_tokens, int block_size) {
  return (n_tokens + block_size - 1) / block_size;
}

struct AlignPrefix {
  std::optional<int> failed_step;
  int occupancy = 0;
  int limit = 0;
};

// Simulate the first decode steps exactly, until state sharing is gone.
//
// State blocks can be shared with waiting requests until a running request's
// first boundary crossing prunes them. Simulating up to that point keeps
// occupancy exact, including blocks whose release does not free the pool.
AlignPrefix align_prefix_decode(const KvCacheManager& manager,
                                const std::vector<RequestPtr>& running,
                                int block_size, int cap) {
  const int B = block_size;
  const LinearStateManager* linear = manager.linear();
  const int kv_blocks = manager.num_used_blocks() + manager.num_free_blocks();
  // NOTE(claude): A block's ref count is the pool's own holder tally, so it
  // already equals what counting holders across waiting and running would
  // give, with no need to see the waiting list at all.
  std::unordered_map<int, int> holders;
  std::vector<std::map<int, int>> held_maps;
  std::vector<int> shared_tcs;
  for (const auto& req : running) {
    std::vector<int> indices = linear->held_indices(*req);
    std::vector<KvBlock*> blocks = linear->held_blocks(*req);
    std::map<int, int> held;
    for (size_t i = 0; i < indices.size(); ++i) {
      held[indices[i]] = blocks[i]->block_id;
    }
    for (KvBlock* block : blocks) {
      holders.emplace(block->block_id, block->ref_cnt);
    }
    int p = req->prefilled;
    if (p > 0) {
      auto it = held.find(blocks_for(p, B) - 1);
      if (it != held.end() && holders[it->second] > 1) {
        int tc = ((1 - p) % B + B) % B;
        shared_tcs.push_back(tc > 0 ? tc : B);
      }
    }
    held_maps.push_back(std::move(held));
  }
  int limit = 1;
  if (!shared_tcs.empty()) {
    limit = *std::max_element(shared_tcs.begin(), shared_tcs.end()) + 1;
  }
  limit = std::min(cap, limit);
  int occupancy = manager.num_used_blocks();
  for (int step = 1; step <= limit; ++step) {
    for (size_t i = 0; i < running.size(); ++i) {
      int p = running[i]->prefilled + step - 1;
      auto& held = held_maps[i];
      int threshold = linear->prune_threshold(p);
      std::vector<int> prunable;
      for (const auto& [j, bid] : held) {
        if (j < threshold) prunable.push_back(j);
      }
      bool crossing = (p % B) == 0;
      int attn_new = crossing ? 1 : 0;
      int state_new = crossing ? 1 : 0;
      int needed = attn_new + state_new;
      if (needed > (kv_blocks - occupancy) + static_cast<int>(prunable.size())) {
        return {step, occupancy, limit};
      }
      for (int j : prunable) {
        int bid = held[j];
        held.erase(j);
        holders[bid] -= 1;
        if (holders[bid] == 0) occupancy -= 1;
      }
      if (needed > kv_blocks - occupancy) {
        return {step, occupancy, limit};
      }
      if (state_new) {
        int fresh = -(step * static_cast<int>(running.size()) +
                      static_cast<int>(i) + 1);
        held[blocks_for(p, B)] = fresh;
        holders[fresh] = 1;
        ++occupancy;
      }
      occupancy += attn_new;
    }
  }
  return {std::nullopt, occupancy, limit};
}

}  // namespace

std::optional<int> decode_segment_bound(const KvCacheManager& manager,
                                        const std::vector<RequestPtr>& running,
                                        int block_size) {
  const int B = block_size;
  const int n_run = static_cast<int>(running.size());
  const int kv_blocks = manager.num_used_blocks() + manager.num_free_blocks();
  std::vector<int> residues(B, 0);
  for (const auto& r : running) {
    residues[r->prefilled % B] += 1;
  }
  if (manager.num_used_blocks() > kv_blocks) return 0;
  // `max(..., default=0)`, not a clamp: a negative cap has to stay negative,
  // where both engines then find no overflow step at or below it.
  int cap = 0;
  for (size_t i = 0; i < running.size(); ++i) {
    int remaining = running[i]->remaining();
    if (i == 0 || remaining > cap) cap = remaining;
  }
  if (cap == 0) return std::nullopt;
  const int target = kv_blocks + 1;
  const bool align = manager.mamba_cache_mode() == "align";

  std::vector<int> attn_cum(B, 0);
  for (int s = 1; s < B; ++s) {
    attn_cum[s] = attn_cum[s - 1] + residues[((1 - s) % B + B) % B];
  }
  std::vector<int> crossing_at(B, 0);
  for (int s = 0; s < B; ++s) {
    crossing_at[s] = residues[((1 - s) % B + B) % B];
  }
  std::vector<int> state_extra(B, 0);
  if (align) state_extra = crossing_at;

  int base;
  int min_t;
  std::vector<int> phase_peak;
  if (align) {
    AlignPrefix prefix = align_prefix_decode(manager, running, B, cap);
    if (prefix.failed_step.has_value()) return *prefix.failed_step;
    if (prefix.limit >= cap) return std::nullopt;
    min_t = prefix.limit + 1;
    int qT = prefix.limit / B;
    int sT = prefix.limit % B;
    base = prefix.occupancy - (qT * n_run + attn_cum[sT] + state_extra[sT]);
    // Peak occupancy inside a steady step, relative to occupancy(t - 1). A
    // crossing takes two blocks before the next phase's prune releases one.
    std::vector<int> phase_cum(B, 0);
    phase_peak.assign(B, 0);
    for (const auto& r : running) {
      int residue = r->prefilled % B;
      int cross_phase = ((1 - residue) % B + B) % B;
      int prune_phase = ((2 - residue) % B + B) % B;
      std::vector<std::pair<int, int>> moves;
      if (prune_phase == cross_phase) {
        moves.push_back({cross_phase, 1});
      } else {
        moves.push_back({prune_phase, -1});
        moves.push_back({cross_phase, 2});
      }
      for (const auto& [phase, delta] : moves) {
        phase_cum[phase] += delta;
        if (phase_cum[phase] > phase_peak[phase]) {
          phase_peak[phase] = phase_cum[phase];
        }
      }
    }
  } else {
    base = manager.num_used_blocks();
    min_t = 1;
    phase_peak = crossing_at;
  }

  // blocks(t + B) == blocks(t) + n_run, so each phase overflows at the first
  // term of an arithmetic progression above the budget, which is one division.
  int best = cap + 1;
  for (int s = 0; s < B; ++s) {
    int q_min = std::max(0, (min_t - s + B - 1) / B);
    int q;
    if (s == 0) {
      int fixed = base + attn_cum[B - 1] + state_extra[B - 1];
      int need = target - (fixed + phase_peak[0]);
      int q0 = need <= 0 ? 0 : (need + n_run - 1) / n_run;
      q = std::max(q_min, q0 + 1);
    } else {
      int fixed = base + attn_cum[s - 1] + state_extra[s - 1];
      int need = target - (fixed + phase_peak[s]);
      q = need <= 0 ? q_min : std::max(q_min, (need + n_run - 1) / n_run);
    }
    int t = q * B + s;
    if (t < best) best = t;
  }
  return (best <= cap) ? std::optional<int>(best) : std::nullopt;
}

std::vector<std::pair<int, int>> decode_replay_steps(
    const Request& req, int p0, int k, int block_size,
    const LinearStateManager* linear) {
  const int B = block_size;
  std::vector<int> indices;
  int threshold;
  if (linear != nullptr) {
    indices = linear->held_indices(req);
    threshold = linear->prune_threshold(p0);
  } else {
    threshold = std::max(0, blocks_for(p0, B) - 1);
  }
  int first_held = indices.empty() ? blocks_for(p0, B) : indices[0];
  std::set<int> steps;
  if (first_held < threshold) steps.insert(1);
  int s = 1 + (((-p0) % B + B) % B);
  while (s <= k) {
    // Step `s - 1` ends on the boundary that step `s` then crosses, so it
    // publishes a snapshot while changing no block count.
    if (s - 1 >= 1) steps.insert(s - 1);
    steps.insert(s);
    if (s + 1 <= k) steps.insert(s + 1);
    s += B;
  }
  std::vector<std::pair<int, int>> out;
  out.reserve(steps.size());
  for (int step : steps) out.emplace_back(step, p0 + step - 1);
  return out;
}

}  // namespace srl::engine
