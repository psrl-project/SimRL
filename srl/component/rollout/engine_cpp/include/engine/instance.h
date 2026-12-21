// srl/component/rollout/engine_cpp/include/engine/instance.h
//
// A single simulated engine instance with continuous batching, KV cache
// accounting, and preemption.
//
// Port of srl/component/rollout/engine/instance.py.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "engine/cost_model.h"
#include "engine/event.h"
#include "engine/kv_manager.h"
#include "engine/request.h"
#include "engine/undo.h"

namespace srl::engine {

// Ceiling division for block counts.
inline int blocks_for(int n_tokens, int block_size) {
  return (n_tokens + block_size - 1) / block_size;
}

// Which kind of participant produced a shared-queue entry on the Python
// side. Ordering matters: entries there sort by (t, kind, id), so on an
// exact-time tie this is the precedence, mirroring
// srl.component.rollout.engine.event.ComponentKind. Not exposed to Python
// via pybind: this value only ever flows Python -> C++, as an opaque
// tie-break tag this engine never hands back, so a plain int crossing the
// boundary (same as t_top/id_top already do) is enough. Only the integers
// have to agree across the boundary, not the spellings.
enum class ComponentKind : int {
  kRolloutInstance = 0,
  kTrainingSystem = 1,
  kAgentProxy = 2,
  kCoordinator = 3,
};

struct StepStat {
  int n_tokens = 0;
  int n_decode = 0;
  int n_prefill = 0;
  bool saturated = false;
  int steps = 1;
  int saturated_steps = 0;
  double dt = 0.0;
  // Marginal cost of this step's prefill: the same step priced with the prefill
  // arguments zeroed, subtracted from `dt`. Zero for a decode segment.
  double dt_prefill = 0.0;
  std::string phase = "decode";
  double t = 0.0;
  int n_prefill_hit = 0;
  int n_prefill_computed = 0;
  // Queue lengths once this entry's work is applied. Stamped by each
  // `step_stats_.emplace_back` site from its own `running_` / `waiting_`, so a
  // construction site cannot forget them and the two backends stay in step.
  int n_running_after = 0;
  int n_waiting_after = 0;

  StepStat() = default;
  StepStat(int n_tokens, int n_decode, int n_prefill, bool saturated,
           int steps = 1, int saturated_steps = 0, double dt = 0.0,
           const std::string& phase = "decode", double t = 0.0,
           int n_prefill_hit = 0, int n_prefill_computed = 0,
           double dt_prefill = 0.0)
      : n_tokens(n_tokens),
        n_decode(n_decode),
        n_prefill(n_prefill),
        saturated(saturated),
        steps(steps),
        saturated_steps(saturated_steps),
        dt(dt),
        dt_prefill(dt_prefill),
        phase(phase),
        t(t),
        n_prefill_hit(n_prefill_hit),
        n_prefill_computed(n_prefill_computed) {
    if (this->saturated && this->saturated_steps == 0) {
      this->saturated_steps = this->steps;
    }
  }
};

struct InstanceLoad {
  int instance_id = 0;
  int n_waiting = 0;
  int n_running = 0;
  double kv_utilization = 0.0;
  int total_ctx = 0;
  int tp = 1;

  int n_active() const { return n_waiting + n_running; }
};

// What an instance holds at a settled boundary, as plain values and the shared
// requests themselves. The constructor's own arguments are not in it, and
// neither are the eviction function or the undo journal: the journal is empty
// at a boundary and the strategy is a Python object the binding carries.
struct InstanceState {
  double t_local = 0.0;
  int n_preemptions = 0;
  bool last_decode_blocked = false;
  HistoryPtr step_history;
  std::vector<RequestPtr> waiting;
  std::vector<RequestPtr> running;
  std::vector<RequestPtr> completed;
  std::vector<StepStat> step_stats;
  KvState kv;
};

class RolloutInstance {
 public:
  RolloutInstance(std::shared_ptr<EngineCost> cost, int token_budget,
                int kv_blocks, int block_size = 16,
                int max_running = -1,
                int max_concurrency = -1,
                int chunk_cap = -1,
                int instance_id = 0, int tp = 1,
                bool reject_if_kv_full = false,
                bool reject_if_waiting = false,
                bool reject_if_running_full = false,
                bool enable_prefix_caching = true,
                std::string mamba_cache_mode = "off");

  // --- Public accessors ---

  int n_active() const {
    return static_cast<int>(waiting_.size() + running_.size());
  }
  InstanceLoad get_load() const;
  int blocks_used() const { return kv_.num_used_blocks(); }
  int free_blocks() const { return kv_.num_free_blocks(); }
  int committed_blocks() const;
  double step_time_delta(const RequestPtr& req) const;
  double step_time_estimate() const;
  const HistoryPtr& step_history() const { return step_history_; }

  // Expose the Python-side attribute names.
  double t_local() const { return t_local_; }
  void set_t_local(double t) { t_local_ = t; }

  // Which resident pays when the KV pool cannot fund a decode step. Mirrors the
  // native engine's `eviction.select(candidates, now)`. Returning nullptr
  // defers to the default, newest-dispatched first, which is what vLLM does.
  using EvictionFn =
      std::function<RequestPtr(const std::vector<RequestPtr>&, double)>;
  void set_eviction(EvictionFn fn) { eviction_ = std::move(fn); }
  int instance_id() const { return instance_id_; }
  int tp() const { return tp_; }
  int kv_blocks() const { return kv_blocks_; }
  int token_budget() const { return M_; }
  int max_running() const { return max_running_; }
  int max_concurrency() const { return max_concurrency_; }
  int chunk_cap() const { return chunk_cap_; }
  bool reject_if_kv_full() const { return reject_if_kv_full_; }
  bool reject_if_waiting() const { return reject_if_waiting_; }
  bool reject_if_running_full() const { return reject_if_running_full_; }
  bool enable_prefix_caching() const { return enable_prefix_caching_; }
  const std::string& mamba_cache_mode() const { return mamba_cache_mode_; }
  // State blocks a new request may transiently hold at its peak.
  int state_peak() const;
  // Blocks one decode token needs when it crosses a block boundary.
  int boundary_cost() const;
  const std::shared_ptr<EngineCost>& cost() const { return cost_; }
  int n_preemptions() const { return n_preemptions_; }
  int kv_queries() const { return kv_.queries; }
  int kv_hits() const { return kv_.hits; }
  bool has_speculation() const { return log_ != nullptr; }
  int block_size() const { return block_size_; }
  // Read-only view of the KV manager, for state comparison in tests.
  const KvCacheManager& kv() const { return kv_; }
  int peek_hit_tokens(const RequestPtr& req) const {
    return kv_.peek_hit_tokens(*req);
  }

  const std::vector<RequestPtr>& waiting() const { return waiting_; }
  const std::vector<RequestPtr>& running() const { return running_; }
  const std::vector<RequestPtr>& completed() const { return completed_; }
  const std::vector<StepStat>& step_stats() const { return step_stats_; }

  // --- Mutation interface ---

  bool add_request(const RequestPtr& req, double t);

  // One event, nothing committed: the degenerate case of
  // `advance_iterations` with no batching bound. Returns the event, or nullopt
  // if idle.
  std::optional<EngineEvent> advance_one_event(int version);

  // The result of `advance_iterations`.
  struct IterationBatch {
    std::optional<EngineEvent> pending;  // the event left for the caller, if any
    int n_committed = 0;                 // ITERATION_DONE events committed here
    double last_committed_t = 0.0;       // time of the last of them
    size_t n_stats_committed = 0;        // step_stats rows that are committed
  };

  // Produce events the way the simulator's loop would, committing each
  // ITERATION_DONE that the loop would pop next anyway. Every event is
  // produced with an undo log open, unconditionally.
  //
  // `has_batch_until` false produces exactly one event and commits nothing.
  // When true, an event ends the batch undecided once it either is not
  // ITERATION_DONE or does not sort below (t_top, kind_top, id_top), the
  // nearest other pending entry in the shared queue, of any kind. The caller
  // passes t_top = infinity for "batch freely", which is the queue being
  // empty: that is not the same as has_batch_until false.
  IterationBatch advance_iterations(int version, bool has_batch_until,
                                    double t_top, ComponentKind kind_top,
                                    int id_top);

  void commit_last_event();
  void undo_last_event();

  // The instance's state, for a breakpoint. Throws std::runtime_error if an
  // event is in flight, since its journal is undecided state that cannot be
  // written down.
  InstanceState export_state() const;

  // Replace this instance's state. Throws std::invalid_argument and changes
  // nothing if `state` is inconsistent (see KvCacheManager::restore) or names a
  // null request, and std::runtime_error if an event is in flight.
  void restore_state(const InstanceState& state);

  std::vector<RequestPtr> abort_all(bool requeue = true);
  std::vector<RequestPtr> cancel(const std::vector<RequestPtr>& reqs,
                                 bool keep_tokens = true,
                                 bool requeue = true);

  std::tuple<std::vector<RequestPtr>, bool> advance_to(double t_limit,
                                                        int version,
                                                        int max_steps = 100000);

  std::vector<RequestPtr> run_until(double t_limit, int version);

 private:
  friend struct FieldSnapshot3;
  friend struct VectorRestore;
  friend struct VectorTruncate;

  // --- Internal engine methods ---

  int n_in_batch() const;
  bool can_run_more() const;
  bool can_schedule_new() const;
  void promote_ready();
  std::pair<std::vector<RequestPtr>, bool> decode_running_once(int version);
  int prefill_chunk(const Request& req, int prefilled, int budget, int free,
                    int state_held, int state_freed) const;
  // The cached prefix `req` could reuse right now, or nothing. Non-mutating in
  // the request: the admission gate needs the answer before it decides, and
  // vLLM reaches it the same way with one `get_computed_blocks` call whose
  // result is then handed to `allocate_slots`.
  PrefixHit prefix_hit_lookup(const RequestPtr& req);
  // `lookup` lets the caller pass an already-computed answer so the prefix
  // cache's query/hit counters advance once per admission, not twice.
  int apply_prefix_hit(const RequestPtr& req,
                       const PrefixHit* lookup = nullptr);
  std::pair<double, std::vector<RequestPtr>> engine_step(int version);
  std::pair<int, double> decode_batch() const;
  std::optional<int> kv_exhaustion_steps() const;
  // Simulate the first decode steps exactly, until state sharing is gone.
  // Returns (failed_step, occupancy_at_limit, limit).
  struct AlignPrefix {
    std::optional<int> failed_step;
    int occupancy = 0;
    int limit = 0;
  };
  AlignPrefix align_prefix_decode(int cap) const;
  // Steps where `req`'s blocks change under sequential decode, as
  // (step, start) pairs.
  std::vector<std::pair<int, int>> align_decode_steps(const Request& req,
                                                      int p0, int k) const;
  EngineEvent iteration_event(int version);
  void decode_segment(int version, int k);
  EngineEvent decode_segment_event(int version);
  bool deadlocked() const;
  std::vector<RequestPtr> preempt_for_progress();
  std::vector<RequestPtr> retire(const std::vector<RequestPtr>& reqs);
  RequestPtr preempt_one(RequestPtr victim = nullptr);
  std::vector<RequestPtr> preempt_until_decodable();
  RequestPtr pick_victim(const std::vector<RequestPtr>& victims) const;
  void release(const RequestPtr& req, bool keep_tokens);
  void open_log();
  StepQuote quote(const Schedule& rows) const;

  // --- Fields ---

  // Resolve the pricing contract once. The shared model owns neither the
  // instance history nor the history captured in its undo journal.
  std::shared_ptr<EngineCost> cost_;
  RolloutCostModel* const aggregate_;
  ScheduledCostModel* const scheduled_;
  HistoryPtr step_history_;
  EvictionFn eviction_;
  int M_;  // token_budget
  int kv_blocks_;
  int block_size_;
  int max_running_;      // -1 means no limit
  int max_concurrency_;  // -1 means no limit
  int chunk_cap_;        // -1 means no limit
  int instance_id_;
  int tp_;
  bool reject_if_kv_full_;
  bool reject_if_waiting_;
  bool reject_if_running_full_;
  bool enable_prefix_caching_;
  std::string mamba_cache_mode_;

  mutable KvCacheManager kv_;
  double t_local_ = 0.0;
  std::vector<RequestPtr> waiting_;
  std::vector<RequestPtr> running_;
  std::vector<StepStat> step_stats_;
  int n_preemptions_ = 0;
  std::vector<RequestPtr> completed_;
  bool last_decode_blocked_ = false;

  // Undo log for speculative events. nullptr when no event is in flight.
  std::unique_ptr<UndoLog> log_;
  // The last event's log, emptied and kept so the next event reuses its storage.
  std::unique_ptr<UndoLog> spare_log_;

  // End the in-flight event's journal and keep the log for reuse.
  void recycle_log() {
    if (log_) {
      log_->clear();
      spare_log_ = std::move(log_);
    }
  }
};

}  // namespace srl::engine
