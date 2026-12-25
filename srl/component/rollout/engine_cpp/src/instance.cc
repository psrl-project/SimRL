// srl/component/rollout/engine_cpp/src/instance.cc
#include "engine/instance.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace srl::engine {

// --- Constructor ---

RolloutInstance::RolloutInstance(
    std::shared_ptr<EngineCost> cost, int token_budget, int kv_blocks,
    int block_size, int max_running, int max_concurrency, int chunk_cap,
    int instance_id, int tp, bool reject_if_kv_full, bool reject_if_waiting,
    bool reject_if_running_full, bool enable_prefix_caching,
    std::string mamba_cache_mode, std::string scheduling_policy)
    : cost_(std::move(cost)),
      aggregate_(dynamic_cast<RolloutCostModel*>(cost_.get())),
      scheduled_(dynamic_cast<ScheduledCostModel*>(cost_.get())),
      M_(token_budget),
      kv_blocks_(kv_blocks),
      block_size_(block_size),
      max_running_(max_running),
      max_concurrency_(max_concurrency),
      chunk_cap_(chunk_cap),
      instance_id_(instance_id),
      tp_(tp),
      reject_if_kv_full_(reject_if_kv_full),
      reject_if_waiting_(reject_if_waiting),
      reject_if_running_full_(reject_if_running_full),
      enable_prefix_caching_(enable_prefix_caching),
      mamba_cache_mode_(std::move(mamba_cache_mode)),
      scheduling_policy_(scheduling_policy_from_string(scheduling_policy)),
      kv_(kv_blocks, block_size, enable_prefix_caching, mamba_cache_mode_),
      waiting_(create_request_queue(scheduling_policy_)) {
  if (mamba_cache_mode_ == "align") {
    // Align mode quantizes every prefill chunk onto the block grid, so a step
    // that cannot reach the next boundary runs no prefill at all. Capping below
    // one block livelocks the queue in silence.
    if (token_budget < block_size) {
      throw std::invalid_argument(
          "Align mode needs a token budget of at least one block, got "
          "token_budget=" + std::to_string(token_budget) +
          " with block_size=" + std::to_string(block_size) + ".");
    }
    if (chunk_cap > 0 && chunk_cap < block_size) {
      throw std::invalid_argument(
          "Align mode needs a chunk cap of at least one block, got chunk_cap=" +
          std::to_string(chunk_cap) +
          " with block_size=" + std::to_string(block_size) + ".");
    }
  }
  if (scheduled_) {
    step_history_ = scheduled_->new_step_history(tp_);
    if (!step_history_) {
      throw std::invalid_argument("A scheduled cost model must supply per-instance history.");
    }
  } else if (!aggregate_) {
    throw std::invalid_argument("Expected an aggregate or scheduled rollout cost model.");
  }
}

// --- Public accessors ---

InstanceLoad RolloutInstance::get_load() const {
  int total_ctx = 0;
  for (const auto& r : running_) {
    total_ctx += r->ctx();
  }
  return {
      instance_id_,
      static_cast<int>(waiting_->size()),
      static_cast<int>(running_.size()),
      static_cast<double>(blocks_used()) / std::max(1, kv_blocks_),
      total_ctx,
      tp_,
  };
}

int RolloutInstance::committed_blocks() const {
  int committed = 0;
  for (const auto& r : waiting_->list()) committed += r->ctx();
  for (const auto& r : running_) committed += r->ctx();
  int state = (mamba_cache_mode_ != "off")
                  ? static_cast<int>(waiting_->size() + running_.size())
                  : 0;
  return blocks_for(committed, block_size_) + state;
}

int RolloutInstance::state_peak() const {
  if (mamba_cache_mode_ == "align") return 2;
  if (mamba_cache_mode_ == "none") return 1;
  return 0;
}

StepQuote RolloutInstance::quote(const Schedule& rows) const {
  if (rows.empty()) return {0.0, step_history_};
  auto result = scheduled_->scheduled_time(rows, step_history_);
  if (!result.after || !(result.seconds > 0) || !std::isfinite(result.seconds)) {
    throw std::invalid_argument("Invalid scheduled step time or successor history.");
  }
  return result;
}

double RolloutInstance::step_time_delta(const RequestPtr& req) const {
  if (scheduled_) {
    Schedule rows;
    rows.reserve(running_.size() + 1);
    for (const auto& r : running_) {
      if (is_decoding(*r)) rows.emplace_back(r->rid, r->ctx(), r->prompt_len, 1);
    }
    double before = quote(rows).seconds;
    rows.emplace_back(req->rid, req->ctx(), req->prompt_len, 1);
    return std::max(0.0, quote(rows).seconds - before);
  }
  auto [n_d, ctxsum] = decode_batch();
  double before =
      (n_d > 0) ? aggregate_->step_time(n_d, 0, ctxsum, n_d) : 0.0;
  double after = aggregate_->step_time(n_d + 1, 0, ctxsum + req->ctx(), n_d + 1);
  return std::max(0.0, after - before);
}

// --- Snapshot / undo ---

void RolloutInstance::open_log() {
  if (spare_log_) {
    log_ = std::move(spare_log_);
  } else {
    log_ = std::make_unique<UndoLog>();
  }

  // Record instance scalar fields.
  log_->record(FieldSnapshot3{
      this, FieldSnapshot3::Kind::kInstanceScalars,
      t_local_, n_preemptions_, false, 0});

  if (scheduled_) {
    log_->record(HistoryRestore{&step_history_, step_history_});
  }

  // Record waiting and running list copies. `waiting` is captured in service
  // order and rebuilt fresh on restore.
  log_->record(VectorRestore{
      this, VectorRestore::Which::kWaiting, waiting_->list()});
  log_->record(VectorRestore{
      this, VectorRestore::Which::kRunning,
      std::vector<RequestPtr>(running_.begin(), running_.end())});

  // Record completed and step_stats lengths.
  log_->record(VectorTruncate{
      this, VectorTruncate::Which::kCompleted, completed_.size()});
  log_->record(VectorTruncate{
      this, VectorTruncate::Which::kStepStats, step_stats_.size()});

  // Record per-request snapshots.
  for (const auto& req : waiting_->list()) {
    log_->record_once(JournalKey::of(req.get(), JournalKey::kRequestFields),
                      [&]() -> UndoEntry { return RequestSnapshot::capture(req); });
  }
  for (const auto& req : running_) {
    log_->record_once(JournalKey::of(req.get(), JournalKey::kRequestFields),
                      [&]() -> UndoEntry { return RequestSnapshot::capture(req); });
  }
}

InstanceState RolloutInstance::export_state() const {
  if (log_) {
    throw std::runtime_error(
        "Cannot save an instance that holds a speculation: its last event is "
        "undecided. Commit or undo it first.");
  }
  InstanceState out;
  out.t_local = t_local_;
  out.n_preemptions = n_preemptions_;
  out.scheduling_policy = scheduling_policy_;
  out.step_history = step_history_;
  out.waiting = waiting_->list();
  out.running = running_;
  out.completed = completed_;
  out.step_stats = step_stats_;
  out.kv = kv_.state();
  return out;
}

void RolloutInstance::restore_state(const InstanceState& state) {
  if (log_) {
    throw std::runtime_error(
        "Cannot restore into an instance that holds a speculation.");
  }
  for (const auto* list : {&state.waiting, &state.running, &state.completed}) {
    for (const auto& req : *list) {
      if (!req) throw std::invalid_argument("Instance state holds a null request.");
    }
  }
  if (state.scheduling_policy != scheduling_policy_) {
    throw std::invalid_argument(
        "Instance state has a different scheduling policy.");
  }
  if (static_cast<bool>(state.step_history) != (scheduled_ != nullptr)) {
    throw std::invalid_argument("Submission history disagrees with the rollout cost model.");
  }
  kv_.restore(state.kv);
  step_history_ = state.step_history;
  t_local_ = state.t_local;
  n_preemptions_ = state.n_preemptions;
  waiting_ = create_request_queue(scheduling_policy_);
  for (const auto& req : state.waiting) waiting_->add_request(req);
  running_ = state.running;
  completed_ = state.completed;
  step_stats_ = state.step_stats;
}

void RolloutInstance::commit_last_event() {
  recycle_log();
}

void RolloutInstance::undo_last_event() {
  if (!log_) {
    throw std::runtime_error("No snapshot to undo.");
  }
  log_->rollback();
  recycle_log();
}

// --- Internal helpers ---

bool RolloutInstance::batch_full() const {
  return max_concurrency_ >= 0 &&
         static_cast<int>(running_.size()) >= max_concurrency_;
}

bool RolloutInstance::has_prefill_work() const {
  if (!waiting_->empty()) return true;
  for (const auto& r : running_) {
    if (!is_decoding(*r)) return true;
  }
  return false;
}

int RolloutInstance::align_chunk(const Request& req, int start, int chunk,
                                  int boundary) const {
  const int B = block_size_;
  const int total = req.prompt_len + req.generated;
  // Decode is exempt: `num_tokens - 1` extends the split to a resumed request
  // still replaying its own output tokens.
  if (start >= std::max(req.prompt_len, total - 1)) return chunk;
  const int last_cache_position = total - total % B;
  int end = start + chunk;
  // Below the last cacheable boundary every chunk end must land on the block
  // grid. The tail past it is a single unaligned chunk.
  if (end < last_cache_position) end = end / B * B;
  const int next_block_boundary = (start / B + 1) * B;
  const int stops[3] = {
      // Resumed mid-block: re-align to the grid before running on.
      (start % B != 0 && next_block_boundary <= last_cache_position)
          ? next_block_boundary
          : 0,
      // Never run past the last cacheable boundary mid-chunk.
      last_cache_position,
      // Marconi shared-prefix junction, block-floored: stop so this request
      // caches the state a sibling's attention hit already reaches, which is
      // what lets later siblings reuse it.
      (start < boundary && boundary < end) ? start + (boundary - start) / B * B
                                           : 0,
  };
  // The nearest stop strictly inside `(start, end)`, or no stop at all.
  int stopped = end;
  for (int s : stops) {
    if (start < s && s < end) stopped = std::min(stopped, s);
  }
  return std::max(stopped - start, 0);
}

int RolloutInstance::prefill_chunk(const Request& req, int start,
                                   int budget) const {
  int chunk = std::min(req.prompt_len + req.generated - start, budget);
  if (chunk_cap_ > 0) {
    chunk = std::min(chunk, chunk_cap_);
  }
  if (chunk <= 0 || mamba_cache_mode_ != "align") return std::max(0, chunk);
  return align_chunk(req, start, chunk, req.shared_prefix_boundary);
}

StepResult RolloutInstance::engine_step(int version) {
  // vLLM opens every `schedule()` this way: a snapshot the previous step
  // hashed becomes readable exactly here.
  kv_.new_step_starts();
  const bool history = scheduled_ != nullptr;
  int budget = M_;
  int n_decode = 0;
  int ctxsum = 0;
  int prefill_hit = 0;
  std::vector<RequestPtr> newly_done;
  std::vector<RequestPtr> preempted;
  Schedule decode_rows;
  // `(request, start, tokens)` per chunk, priced together below.
  std::vector<std::tuple<RequestPtr, int, int>> chunks;
  // What each request was granted here, `(tokens, was_decode)`, so an
  // already-scheduled victim's work can be withdrawn below.
  std::unordered_map<const Request*, std::pair<int, bool>> work;

  int req_index = 0;
  while (req_index < static_cast<int>(running_.size()) && budget > 0) {
    const RequestPtr req = running_[req_index];
    const bool decoding = is_decoding(*req);
    int n;
    if (decoding) {
      n = 1;
    } else {
      n = prefill_chunk(*req, req->prefilled, budget);
      if (n == 0) {
        // An alignment-starved chunk is skipped rather than ending the loop.
        ++req_index;
        continue;
      }
    }
    std::optional<std::vector<KvBlock*>> granted;
    while (true) {
      if (log_) {
        granted = kv_.allocate_slots(*req, n, PrefixHit{},
                                     /*full_sequence_must_fit=*/false, *log_);
      } else {
        granted = kv_.allocate_slots(*req, n, PrefixHit{},
                                     /*full_sequence_must_fit=*/false,
                                     kNullRecorder);
      }
      if (granted.has_value()) break;
      RequestPtr victim = choose_victim();
      auto vit = std::find(running_.begin(), running_.end(), victim);
      if (vit != running_.end()) {
        int victim_index = static_cast<int>(vit - running_.begin());
        if (victim_index < req_index) {
          // A strategy may name a victim this loop already passed, so the
          // cursor follows the shrinking list, as vLLM's `req_index -= 1` does
          // in its PRIORITY branch.
          --req_index;
        }
      }
      auto wit = work.find(victim.get());
      if (wit != work.end()) {
        int tokens = wit->second.first;
        bool was_decode = wit->second.second;
        work.erase(wit);
        // Undo the victim's grant so nothing is priced or retired for blocks
        // this step is about to free.
        budget += tokens;
        if (was_decode) {
          ctxsum -= victim->ctx();
          victim->undo_tokens(tokens);
          --n_decode;
          if (history) {
            decode_rows.erase(
                std::remove_if(decode_rows.begin(), decode_rows.end(),
                               [&victim](const ScheduledRequest& r) {
                                 return std::get<0>(r) == victim->rid;
                               }),
                decode_rows.end());
          }
          auto nit = std::find(newly_done.begin(), newly_done.end(), victim);
          if (nit != newly_done.end()) newly_done.erase(nit);
        } else {
          chunks.erase(
              std::remove_if(chunks.begin(), chunks.end(),
                             [&victim](const auto& c) {
                               return std::get<0>(c) == victim;
                             }),
              chunks.end());
        }
      }
      preempt_request(victim);
      preempted.push_back(victim);
      if (victim == req) break;
    }
    if (!granted.has_value()) break;
    if (decoding) {
      req->add_tokens(version, 1);
      ++req->prefilled;
      ++n_decode;
      ctxsum += req->ctx();
      if (history) {
        decode_rows.emplace_back(req->rid, req->prefilled - 1,
                                 req->prompt_len, 1);
      }
      if (req->remaining() <= 0) newly_done.push_back(req);
      work[req.get()] = {1, true};
    } else {
      chunks.emplace_back(req, req->prefilled, n);
      req->prefilled += n;
      work[req.get()] = {n, false};
    }
    budget -= n;
    ++req_index;
  }

  // vLLM refuses to admit anything in a step that had to preempt.
  while (preempted.empty() && !waiting_->empty() && budget > 0) {
    if (batch_full()) break;
    const RequestPtr req = waiting_->peek_request();
    PrefixHit hit;
    if (enable_prefix_caching_ && req->prefilled == 0) {
      hit = log_ ? kv_.get_computed_blocks(*req, *log_)
                 : kv_.get_computed_blocks(*req, kNullRecorder);
    }
    // Set from the lookup, not the allocation, so a request the pool refuses
    // still carries the junction into the next step.
    req->shared_prefix_boundary =
        (hit.attention_tokens > hit.tokens) ? hit.attention_tokens : 0;
    const int start = req->prefilled + hit.tokens;
    const int n = prefill_chunk(*req, start, budget);
    if (n <= 0) break;
    // vLLM's `scheduler_reserve_full_isl`, default true. A pool that funds only
    // the first chunk must not admit the request at all.
    std::optional<std::vector<KvBlock*>> granted;
    if (log_) {
      granted = kv_.allocate_slots(*req, n, hit, /*full_sequence_must_fit=*/true,
                                   *log_);
    } else {
      granted = kv_.allocate_slots(*req, n, hit,
                                   /*full_sequence_must_fit=*/true,
                                   kNullRecorder);
    }
    if (!granted.has_value()) break;
    waiting_->pop_request();
    running_.push_back(req);
    req->status = ReqStatus::kRunning;
    // The scheduler advances the computed count, not `allocate_slots`, which is
    // where vLLM draws the same line.
    req->prefilled = start + n;
    req->prefix_hit_tokens += hit.tokens;
    prefill_hit += hit.tokens;
    chunks.emplace_back(req, start, n);
    budget -= n;
  }

  double t2 = 0;
  double prefill_ctx = 0;
  double prefill_work = 0.0;
  int prefill_tokens = 0;
  Schedule prefill_rows;
  for (const auto& [req, start, n] : chunks) {
    // A chunk attends over the keys already written for this request as well as
    // its own, so the extent is `start + chunk`.
    double extent = static_cast<double>(start + n);
    prefill_ctx += extent;
    prefill_work += static_cast<double>(n) *
                    (static_cast<double>(start) + static_cast<double>(n) / 2.0);
    t2 += extent * extent;
    prefill_tokens += n;
    if (history) {
      prefill_rows.emplace_back(req->rid, start, req->ctx(), n);
    }
  }
  const int n_prefill_reqs = static_cast<int>(chunks.size());
  const int n_tokens = n_decode + prefill_tokens;
  const int n_reqs = n_decode + n_prefill_reqs;

  if (n_tokens == 0) {
    if (preempted.empty()) {
      throw std::invalid_argument(
          "No runnable request in a nonempty rollout instance.");
    }
    // A step that scheduled nothing ran no forward pass, so it costs nothing
    // and records no row.
    return {0.0, {}, std::move(preempted)};
  }
  double dt;
  double dt_prefill = 0.0;
  bool saturated = false;
  if (history) {
    Schedule rows = decode_rows;
    rows.insert(rows.end(), prefill_rows.begin(), prefill_rows.end());
    auto full = quote(rows);
    dt = full.seconds;
    // Both quotes start at the same history. Only the real step can advance it.
    if (n_prefill_reqs > 0) {
      dt_prefill = std::max(0.0, dt - quote(decode_rows).seconds);
    }
    step_history_ = std::move(full.after);
  } else {
    dt = aggregate_->step_time(n_tokens, t2, ctxsum, n_reqs, prefill_ctx,
                               prefill_work, n_prefill_reqs);
    saturated = aggregate_->saturated(n_tokens, t2, ctxsum, n_reqs);
  }
  if (!(dt > 0)) {
    throw std::invalid_argument(
        "Cost model returned non-positive step time.");
  }
  if (n_prefill_reqs > 0 && !history) {
    double decode_only = aggregate_->step_time(n_decode, 0.0, ctxsum, n_decode,
                                               0.0, 0.0, 0);
    dt_prefill = std::max(0.0, dt - decode_only);
  }

  step_stats_.emplace_back(
      n_tokens, n_decode, prefill_tokens, saturated, /*steps=*/1,
      /*saturated_steps=*/0, dt, history && !prefill_tokens ? "decode" : "mixed",
      /*t=*/t_local_ + dt, prefill_hit, prefill_tokens, dt_prefill);
  step_stats_.back().n_running_after = static_cast<int>(running_.size());
  step_stats_.back().n_waiting_after = static_cast<int>(waiting_->size());
  return {dt, std::move(newly_done), std::move(preempted)};
}

std::pair<int, double> RolloutInstance::decode_batch() const {
  int n_d = 0;
  double ctxsum = 0;
  for (const auto& r : running_) {
    if (is_decoding(*r)) {
      ++n_d;
      ctxsum += r->ctx();
    }
  }
  return {n_d, ctxsum};
}

EngineEvent RolloutInstance::iteration_event(int version) {
  StepResult result = engine_step(version);
  t_local_ += result.dt;
  if (!result.newly_done.empty()) {
    return {EventKind::kRequestComplete, instance_id_, t_local_,
            retire(result.newly_done), std::move(result.preempted)};
  }
  if (!result.preempted.empty()) {
    return {EventKind::kPreempt, instance_id_, t_local_, {},
            std::move(result.preempted)};
  }
  return {EventKind::kIterationDone, instance_id_, t_local_, {}, {}};
}

void RolloutInstance::decode_segment(int version, int k) {
  if (k <= 0) return;
  if (mamba_cache_mode_ != "align") {
    for (const auto& r : running_) {
      std::optional<std::vector<KvBlock*>> granted;
      if (log_) {
        granted = kv_.allocate_slots(*r, k, PrefixHit{},
                                     /*full_sequence_must_fit=*/false, *log_);
      } else {
        granted = kv_.allocate_slots(*r, k, PrefixHit{},
                                     /*full_sequence_must_fit=*/false,
                                     kNullRecorder);
      }
      if (!granted.has_value()) {
        throw std::runtime_error(
            "KV pool refused decode tokens for a request. The step count must "
            "be one the pool can satisfy for every request.");
      }
      r->add_tokens(version, k);
      r->prefilled += k;
    }
    return;
  }

  // Align mode prunes snapshots as decode crosses boundaries. One call for all
  // k tokens would hold a snapshot per boundary at once, so replay only the
  // steps that change blocks, in the per-token order.
  std::vector<int> starts(running_.size());
  for (size_t i = 0; i < running_.size(); ++i) {
    starts[i] = running_[i]->prefilled;
  }
  struct Event {
    int step;
    int order;
    size_t index;
    int start;
  };
  std::vector<Event> events;
  for (size_t order = 0; order < running_.size(); ++order) {
    for (const auto& [step, start] :
         decode_replay_steps(*running_[order], starts[order], k, block_size_,
                             kv_.linear())) {
      events.push_back({step, static_cast<int>(order), order, start});
    }
  }
  std::sort(events.begin(), events.end(), [](const Event& a, const Event& b) {
    return a.step != b.step ? a.step < b.step : a.order < b.order;
  });
  for (const auto& ev : events) {
    const auto& r = running_[ev.index];
    r->prefilled = ev.start;
    std::optional<std::vector<KvBlock*>> granted;
    if (log_) {
      granted = kv_.allocate_slots(*r, 1, PrefixHit{},
                                   /*full_sequence_must_fit=*/false, *log_);
    } else {
      granted = kv_.allocate_slots(*r, 1, PrefixHit{},
                                   /*full_sequence_must_fit=*/false,
                                   kNullRecorder);
    }
    if (!granted.has_value()) {
      throw std::runtime_error(
          "KV pool refused a decode token for a request. The step count must "
          "be one the pool can satisfy for every request.");
    }
    r->prefilled = ev.start + 1;
  }
  for (size_t i = 0; i < running_.size(); ++i) {
    const auto& r = running_[i];
    int p0 = starts[i];
    int remaining = p0 + k - r->prefilled;
    if (remaining > 0) {
      std::optional<std::vector<KvBlock*>> granted;
      if (log_) {
        granted = kv_.allocate_slots(*r, remaining, PrefixHit{},
                                     /*full_sequence_must_fit=*/false, *log_);
      } else {
        granted = kv_.allocate_slots(*r, remaining, PrefixHit{},
                                     /*full_sequence_must_fit=*/false,
                                     kNullRecorder);
      }
      if (!granted.has_value()) {
        throw std::runtime_error(
            "KV pool refused decode tokens for a request. The step count must "
            "be one the pool can satisfy for every request.");
      }
    }
    r->prefilled = p0 + k;
    r->add_tokens(version, k);
  }
}

EngineEvent RolloutInstance::decode_segment_event(int version) {
  auto [n_d, ctxsum] = decode_batch();
  std::vector<int> remaining_vec;
  remaining_vec.reserve(running_.size());
  for (const auto& r : running_) remaining_vec.push_back(r->remaining());
  auto [k_done, _] = next_completion(remaining_vec);
  auto k_kv = decode_segment_bound(kv_, running_, block_size_);
  // `decode_segment_bound` reports the first step that *overflows*, so the last
  // step that fits is one fewer.
  bool kv_bound = k_kv.has_value() && *k_kv <= k_done;
  int k = kv_bound ? std::max(0, *k_kv - 1) : k_done;
  if (kv_bound && k == 0) {
    // Nothing left to advance in closed form. One engine step preempts from
    // inside the allocation that fails.
    return iteration_event(version);
  }

  if (k > 0) {
    decode_segment(version, k);
    double dt = aggregate_->decode_segment_time(n_d, ctxsum, k);
    t_local_ += dt;
    int saturated_steps = aggregate_->decode_saturated_steps(n_d, ctxsum, k);
    step_stats_.emplace_back(
        n_d * k, n_d * k, 0, saturated_steps > 0, k, saturated_steps, dt,
        "decode", t_local_);
    step_stats_.back().n_running_after = static_cast<int>(running_.size());
    step_stats_.back().n_waiting_after = static_cast<int>(waiting_->size());
  }

  std::vector<RequestPtr> newly;
  for (const auto& r : running_) {
    if (r->remaining() <= 0) newly.push_back(r);
  }
  if (newly.empty()) {
    return {EventKind::kIterationDone, instance_id_, t_local_, {}, {}};
  }
  return {EventKind::kRequestComplete, instance_id_, t_local_, retire(newly), {}};
}

// --- Public interface ---

std::optional<EngineEvent> RolloutInstance::advance_one_event(int version) {
  auto out = advance_iterations(version, /*has_batch_until=*/false, 0.0,
                                ComponentKind::kRolloutInstance, 0);
  return std::move(out.pending);
}

RolloutInstance::IterationBatch RolloutInstance::advance_iterations(
    int version, bool has_batch_until, double t_top, ComponentKind kind_top,
    int id_top) {
  IterationBatch out;
  out.last_committed_t = t_local_;
  while (true) {
    out.n_stats_committed = step_stats_.size();
    if (running_.empty() && waiting_->empty()) {
      // Idle. Drop any log, so one exists exactly while an undecided event is
      // in flight.
      recycle_log();
      return out;
    }
    open_log();
    EngineEvent ev;
    try {
      ev = (has_prefill_work() || scheduled_ != nullptr)
               ? iteration_event(version)
               : decode_segment_event(version);
    } catch (...) {
      if (scheduled_ != nullptr) undo_last_event();
      throw;
    }
    if (!has_batch_until) {
      out.pending = std::move(ev);
      return out;
    }
    bool earliest =
        std::make_tuple(ev.t, ComponentKind::kRolloutInstance, instance_id_) <
        std::make_tuple(t_top, kind_top, id_top);
    if (ev.kind != EventKind::kIterationDone || !earliest) {
      out.pending = std::move(ev);
      return out;
    }
    commit_last_event();
    out.n_committed += 1;
    out.last_committed_t = ev.t;
  }
}

bool RolloutInstance::add_request(const RequestPtr& req, double t) {
  int need = blocks_for(req->prompt_len + req->target_len, block_size_) +
             state_peak();
  if (need > kv_blocks_) {
    throw std::invalid_argument(
        "Request " + std::to_string(req->rid) + " needs " +
        std::to_string(need) + " KV blocks but instance " +
        std::to_string(instance_id_) + " only has " +
        std::to_string(kv_blocks_) + " blocks. So it can never be admitted.");
  }
  if (max_running_ >= 0 && n_active() >= max_running_) return false;
  if (reject_if_waiting_ && !waiting_->empty()) return false;
  if (reject_if_running_full_ && batch_full()) return false;
  if (reject_if_kv_full_) {
    int committed = 0;
    for (const auto& r : waiting_->list()) committed += r->ctx();
    for (const auto& r : running_) committed += r->ctx();
    if (blocks_for(committed + req->prompt_len, block_size_) > kv_blocks_) {
      return false;
    }
  }
  req->status = ReqStatus::kWaiting;
  // PRIORITY breaks ties on arrival, which here is the dispatch that put the
  // request on this instance's queue.
  req->arrival_time = t;
  req->dispatch_time = t;
  req->instance_id = instance_id_;
  waiting_->add_request(req);
  return true;
}

std::vector<RequestPtr> RolloutInstance::run_until(double t_limit, int version) {
  std::vector<RequestPtr> done;
  while (t_local_ < t_limit) {
    auto [got, reached] = advance_to(t_limit, version);
    done.insert(done.end(), got.begin(), got.end());
    if (reached) break;
    if (running_.empty() && waiting_->empty()) break;
  }
  return done;
}

std::vector<RequestPtr> RolloutInstance::committed_step(int version) {
  StepResult result;
  if (scheduled_ != nullptr) {
    open_log();
    try {
      result = engine_step(version);
    } catch (...) {
      undo_last_event();
      throw;
    }
    commit_last_event();
  } else {
    result = engine_step(version);
  }
  t_local_ += result.dt;
  return retire(result.newly_done);
}

std::tuple<std::vector<RequestPtr>, bool> RolloutInstance::advance_to(
    double t_limit, int version, int max_steps) {
  std::vector<RequestPtr> done;
  int steps = 0;
  while (t_local_ < t_limit) {
    if (has_prefill_work() || (scheduled_ && !running_.empty())) {
      if (steps >= max_steps) return {std::move(done), false};
      ++steps;
      auto newly = committed_step(version);
      done.insert(done.end(), newly.begin(), newly.end());
      if (!newly.empty()) return {std::move(done), false};
      if (t_local_ >= t_limit) return {std::move(done), true};
      continue;
    }

    if (running_.empty()) {
      t_local_ = t_limit;
      return {std::move(done), true};
    }

    auto [n_d, ctxsum] = decode_batch();
    std::vector<int> remaining_vec;
    remaining_vec.reserve(running_.size());
    for (const auto& r : running_) remaining_vec.push_back(r->remaining());
    auto [k_done, _] = next_completion(remaining_vec);
    auto k_kv = decode_segment_bound(kv_, running_, block_size_);
    // One short of the first overflowing step, as in `_decode_segment_event`:
    // the pool is authoritative, so the segment must not advance into a block
    // it was never granted.
    bool kv_bound = k_kv.has_value() && *k_kv <= k_done;
    int k_int = kv_bound ? std::max(0, *k_kv - 1) : k_done;
    if (kv_bound && k_int == 0) {
      // The closed form has nothing left to advance, so hand the step to the
      // loop that preempts.
      if (steps >= max_steps) return {std::move(done), false};
      ++steps;
      auto newly = committed_step(version);
      done.insert(done.end(), newly.begin(), newly.end());
      return {std::move(done), false};
    }
    double budget_time = t_limit - t_local_;
    int k_budget = aggregate_->decode_steps_within(n_d, ctxsum, budget_time);

    int k = std::min(k_int, k_budget);
    if (k < k_int) {
      // The budget bounded the segment, not a completion: run one more step so
      // the advance ends just past `t_limit` instead of stopping short.
      ++k;
    }
    if (k > 0) {
      decode_segment(version, k);
      double dt = aggregate_->decode_segment_time(n_d, ctxsum, k);
      t_local_ += dt;
      int saturated_steps = aggregate_->decode_saturated_steps(n_d, ctxsum, k);
      step_stats_.emplace_back(
          n_d * k, n_d * k, 0, saturated_steps > 0, k, saturated_steps, dt,
          "decode", t_local_);
      step_stats_.back().n_running_after = static_cast<int>(running_.size());
      step_stats_.back().n_waiting_after = static_cast<int>(waiting_->size());
    }

    std::vector<RequestPtr> newly;
    for (const auto& r : running_) {
      if (r->remaining() <= 0) newly.push_back(r);
    }
    if (!newly.empty()) {
      auto retired = retire(newly);
      done.insert(done.end(), retired.begin(), retired.end());
      return {std::move(done), false};
    }
    if (kv_bound && k >= k_int) {
      // One step short of overflow. The next pass finds `k_int == 0` and runs
      // the step loop, which preempts.
      return {std::move(done), false};
    }
    if (k == 0) {
      t_local_ = t_limit;
      return {std::move(done), true};
    }
  }
  return {std::move(done), true};
}

// --- Preemption ---

std::vector<RequestPtr> RolloutInstance::retire(
    const std::vector<RequestPtr>& reqs) {
  std::vector<RequestPtr> out;
  for (const auto& r : reqs) {
    auto it = std::find(running_.begin(), running_.end(), r);
    if (it != running_.end()) {
      running_.erase(it);
    }
    if (log_) {
      kv_.free(*r, *log_);
    } else {
      kv_.free(*r, kNullRecorder);
    }
    r->status = ReqStatus::kDone;
    r->complete_time = t_local_;
    completed_.push_back(r);
    out.push_back(r);
  }
  return out;
}

RequestPtr RolloutInstance::choose_victim() const {
  if (scheduling_policy_ == SchedulingPolicy::kPriority) {
    return *std::max_element(
        running_.begin(), running_.end(),
        [](const RequestPtr& a, const RequestPtr& b) {
          if (a->priority != b->priority) return a->priority < b->priority;
          if (a->arrival_time != b->arrival_time) {
            return a->arrival_time < b->arrival_time;
          }
          return a->rid < b->rid;
        });
  }
  if (eviction_) {
    RequestPtr chosen = eviction_(running_, t_local_);
    if (chosen) return chosen;
  }
  return running_.back();
}

void RolloutInstance::preempt_request(const RequestPtr& victim) {
  auto it = std::find(running_.begin(), running_.end(), victim);
  if (it == running_.end()) {
    throw std::invalid_argument("Victim is not in the running queue.");
  }
  running_.erase(it);
  victim->status = ReqStatus::kPreempted;
  victim->num_preemptions += 1;
  victim->reprefill_tokens += victim->ctx();
  if (log_) {
    kv_.free(*victim, *log_);
  } else {
    kv_.free(*victim, kNullRecorder);
  }
  victim->prefilled = 0;
  waiting_->prepend_request(victim);
  n_preemptions_ += 1;
}

void RolloutInstance::release(const RequestPtr& req, bool keep_tokens) {
  req->num_aborts += 1;
  if (keep_tokens) {
    req->reprefill_tokens += req->ctx();
  }
  if (log_) {
    kv_.free(*req, *log_);
  } else {
    kv_.free(*req, kNullRecorder);
  }
  req->prefilled = 0;
}

std::vector<RequestPtr> RolloutInstance::abort_all(bool requeue) {
  std::vector<RequestPtr> aborted;
  std::vector<RequestPtr> queued = waiting_->list();
  aborted.reserve(running_.size() + queued.size());
  for (const auto& r : running_) aborted.push_back(r);
  for (const auto& r : queued) aborted.push_back(r);
  for (const auto& r : aborted) {
    release(r, /*keep_tokens=*/true);
    r->status = ReqStatus::kWaiting;
  }
  waiting_ = create_request_queue(scheduling_policy_);
  if (requeue) {
    for (const auto& r : aborted) waiting_->add_request(r);
  }
  running_.clear();
  if (log_) {
    kv_.reset_hashes(*log_);
  } else {
    kv_.reset_hashes(kNullRecorder);
  }
  return aborted;
}

std::vector<RequestPtr> RolloutInstance::cancel(
    const std::vector<RequestPtr>& reqs, bool keep_tokens, bool requeue) {
  std::vector<RequestPtr> canceled;
  for (const auto& r : reqs) {
    auto it_r = std::find(running_.begin(), running_.end(), r);
    if (it_r != running_.end()) {
      running_.erase(it_r);
    } else {
      std::vector<RequestPtr> queued = waiting_->list();
      auto it_w = std::find(queued.begin(), queued.end(), r);
      if (it_w != queued.end()) {
        waiting_->remove_request(r);
      } else {
        continue;
      }
    }
    release(r, keep_tokens);
    if (keep_tokens) {
      r->status = ReqStatus::kWaiting;
      if (requeue) {
        waiting_->add_request(r);
      }
    }
    canceled.push_back(r);
  }
  return canceled;
}

}  // namespace srl::engine
