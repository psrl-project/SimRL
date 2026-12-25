// srl/component/rollout/engine_cpp/include/engine/decode_bound.h
//
// Closed-form decode-segment bound and its replay steps.
//
// Port of srl/component/rollout/engine/kv/decode_bound.py. Answers how many
// decode steps the running batch can take before the KV pool overflows, and
// which of those steps actually change a request's held blocks under a
// collapsed decode segment. Reads only the manager's public read surface and
// never allocates.
#pragma once

#include <optional>
#include <utility>
#include <vector>

#include "engine/kv_manager.h"
#include "engine/request.h"

namespace srl::engine {

// Steps of decode until this batch would exceed its KV budget.
//
// Returns the smallest `k >= 0` such that every running request gaining `k`
// tokens overflows the pool, or nullopt when even the longest remaining
// request finishes before that happens.
std::optional<int> decode_segment_bound(const KvCacheManager& manager,
                                        const std::vector<RequestPtr>& running,
                                        int block_size);

// Steps where `req`'s blocks change under sequential decode.
//
// Returns `(step, start)` pairs, where `start` is `req.prefilled` before that
// step. Only a block crossing or a state snapshot prune touches the pool, so
// replaying just those steps matches the per-token loop without walking all
// `k`.
std::vector<std::pair<int, int>> decode_replay_steps(const Request& req,
                                                     int p0, int k,
                                                     int block_size,
                                                     const LinearStateManager* linear);

}  // namespace srl::engine
