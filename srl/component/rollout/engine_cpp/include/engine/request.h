// srl/component/rollout/engine_cpp/include/engine/request.h
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

namespace srl::engine {

enum class ReqStatus {
  kQueued,
  kWaiting,
  kRunning,
  kPreempted,
  kRecomputing,
  kDone,
  kConsumed,
  kDropped,
};

struct Segment {
  int version = 0;
  int tokens = 0;
};

// The `group_id` of a request that was never given one, mirroring
// `engine/request.py`'s NO_GROUP_ID. The two engines must agree on the default
// or an ungrouped request would be a sibling here and a loner there.
inline constexpr int kNoGroupId = -1;

struct Request {
  int rid;
  int prompt_len;
  int target_len;
  int v_traj;
  int group_id = kNoGroupId;
  int group_index = 0;
  int source_group_id = 0;
  std::optional<int> instance_id;
  double admit_time = 0.0;
  double dispatch_time = 0.0;
  // Scheduling priority. Lower values are served first, matching vLLM's
  // `Request.priority`.
  int priority = 0;
  // Arrival timestamp used to tie-break equal priorities, matching vLLM's
  // `Request.arrival_time`.
  double arrival_time = 0.0;
  std::vector<Segment> segments;
  int generated = 0;
  int prefilled = 0;
  ReqStatus status = ReqStatus::kQueued;
  std::optional<double> complete_time;
  std::optional<int> consume_version;
  int num_aborts = 0;
  int num_preemptions = 0;
  int num_reroutes = 0;
  double router_enqueue_time = 0.0;
  int reprefill_tokens = 0;
  int prefix_hit_tokens = 0;
  // Token position whose linear state must be snapshotted for later requests.
  //
  // vLLM's Marconi-style pinning (`vllm/v1/request.py:188`,
  // `vllm/v1/core/kv_cache_manager.py:268`): when the attention group hit a
  // longer prefix than the reconciled hybrid hit, the scheduler stops a prefill
  // chunk here so the state at this position is cached and the next request
  // sharing the prompt can resume from it. 0 means no junction to pin.
  int shared_prefix_boundary = 0;

  int remaining() const { return target_len - generated; }
  int ctx() const { return prompt_len + generated; }

  int v_min() const {
    if (segments.empty()) return v_traj;
    return std::min_element(segments.begin(), segments.end(),
               [](const Segment& a, const Segment& b) {
                 return a.version < b.version;
               })->version;
  }

  int v_max() const {
    if (segments.empty()) return v_traj;
    return std::max_element(segments.begin(), segments.end(),
               [](const Segment& a, const Segment& b) {
                 return a.version < b.version;
               })->version;
  }

  void add_tokens(int version, int n) {
    if (n <= 0) return;
    if (segments.empty() || segments.back().version != version) {
      segments.push_back({version, 0});
    }
    segments.back().tokens += n;
    generated += n;
  }

  // Take back the last `n` tokens `add_tokens` granted, within one event.
  void undo_tokens(int n) {
    if (n <= 0) return;
    generated -= n;
    int remaining = n;
    while (remaining > 0) {
      Segment& tail = segments.back();
      int taken = std::min(tail.tokens, remaining);
      tail.tokens -= taken;
      remaining -= taken;
      if (tail.tokens == 0) segments.pop_back();
    }
  }
};

// Whether every token of `req`'s context has its KV computed.
//
// vLLM's `num_computed_tokens >= num_tokens` test. A request below it is
// mid-prefill even while it sits in the running queue next to the decode
// batch, which is where vLLM keeps it from the moment it is admitted.
inline bool is_decoding(const Request& req) {
  return req.prefilled >= req.prompt_len + req.generated;
}

using RequestPtr = std::shared_ptr<Request>;

}  // namespace srl::engine
