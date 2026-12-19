// srl/component/rollout/engine_cpp/src/instance.cc
#include "engine/instance.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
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
    bool reject_if_running_full, bool enable_prefix_caching)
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
      kv_(kv_blocks, block_size, enable_prefix_caching) {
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
      static_cast<int>(waiting_.size()),
      static_cast<int>(running_.size()),
      static_cast<double>(blocks_used()) / std::max(1, kv_blocks_),
      total_ctx,
      tp_,
  };
}

int RolloutInstance::committed_blocks() const {
  int committed = 0;
  for (const auto& r : waiting_) committed += r->ctx();
  for (const auto& r : running_) committed += r->ctx();
  return blocks_for(committed, block_size_);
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
      rows.emplace_back(r->rid, r->ctx(), r->prompt_len, 1);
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
      t_local_, n_preemptions_, last_decode_blocked_, 0});

  if (scheduled_) {
    log_->record(HistoryRestore{&step_history_, step_history_});
  }

  // Record waiting and running list copies.
  log_->record(VectorRestore{
      this, VectorRestore::Which::kWaiting,
      std::vector<RequestPtr>(waiting_.begin(), waiting_.end())});
  log_->record(VectorRestore{
      this, VectorRestore::Which::kRunning,
      std::vector<RequestPtr>(running_.begin(), running_.end())});

  // Record completed and step_stats lengths.
  log_->record(VectorTruncate{
      this, VectorTruncate::Which::kCompleted, completed_.size()});
  log_->record(VectorTruncate{
      this, VectorTruncate::Which::kStepStats, step_stats_.size()});

  // Record per-request snapshots.
  for (const auto& req : waiting_) {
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
  out.last_decode_blocked = last_decode_blocked_;
  out.step_history = step_history_;
  out.waiting = waiting_;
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
  if (static_cast<bool>(state.step_history) != (scheduled_ != nullptr)) {
    throw std::invalid_argument("Submission history disagrees with the rollout cost model.");
  }
  kv_.restore(state.kv);
  step_history_ = state.step_history;
  t_local_ = state.t_local;
  n_preemptions_ = state.n_preemptions;
  last_decode_blocked_ = state.last_decode_blocked;
  waiting_ = state.waiting;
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

int RolloutInstance::n_in_batch() const {
  int count = static_cast<int>(running_.size());
  for (const auto& r : waiting_) {
    if (r->prefilled > 0) ++count;
  }
  return count;
}

bool RolloutInstance::can_run_more() const {
  return max_concurrency_ < 0 ||
         static_cast<int>(running_.size()) < max_concurrency_;
}

bool RolloutInstance::can_schedule_new() const {
  return max_concurrency_ < 0 || n_in_batch() < max_concurrency_;
}

void RolloutInstance::promote_ready() {
  auto it = waiting_.begin();
  while (it != waiting_.end()) {
    if (!can_run_more()) break;
    const auto& req = *it;
    if (req->prompt_len + req->generated - req->prefilled <= 0) {
      req->status = ReqStatus::kRunning;
      running_.push_back(req);
      it = waiting_.erase(it);
    } else {
      ++it;
    }
  }
}

std::pair<std::vector<KvBlock*>, int> RolloutInstance::prefix_hit_lookup(
    const RequestPtr& req) {
  if (!enable_prefix_caching_ || req->prefilled > 0) return {{}, 0};

  auto [hit_blocks, hit_tokens] =
      log_ ? kv_.computed_blocks(*req, *log_)
           : kv_.computed_blocks(*req, kNullRecorder);
  if (hit_tokens <= 0) return {{}, 0};
  // The same condition `apply_prefix_hit` refuses on. Crediting a hit the
  // allocation would then decline admits a request that cannot fund its next
  // token, and the instance stalls with nothing able to make progress.
  if (!kv_.can_allocate(*req, 1, hit_blocks)) return {{}, 0};
  return {std::move(hit_blocks), hit_tokens};
}

int RolloutInstance::apply_prefix_hit(
    const RequestPtr& req,
    const std::pair<std::vector<KvBlock*>, int>* lookup) {
  if (!enable_prefix_caching_ || req->prefilled > 0) return 0;

  std::vector<KvBlock*> hit_blocks;
  int hit_tokens = 0;
  if (lookup != nullptr) {
    hit_blocks = lookup->first;
    hit_tokens = lookup->second;
  } else {
    auto found = log_ ? kv_.computed_blocks(*req, *log_)
                      : kv_.computed_blocks(*req, kNullRecorder);
    hit_blocks = std::move(found.first);
    hit_tokens = found.second;
  }
  if (hit_tokens <= 0) return 0;
  if (!kv_.can_allocate(*req, 1, hit_blocks)) return 0;

  if (log_) {
    kv_.allocate(*req, 0, hit_blocks, *log_);
  } else {
    kv_.allocate(*req, 0, hit_blocks, kNullRecorder);
  }

  req->prefilled = hit_tokens;
  req->prefix_hit_tokens += hit_tokens;
  return hit_tokens;
}

std::pair<std::vector<RequestPtr>, bool> RolloutInstance::decode_running_once(
    int version) {
  int n_decode = std::min(static_cast<int>(running_.size()), M_);
  std::vector<RequestPtr> stepped;
  bool blocked = false;

  // Find oldest request for the decode-first guarantee.
  RequestPtr oldest;
  if (!running_.empty()) {
    oldest = *std::min_element(
        running_.begin(), running_.end(),
        [](const RequestPtr& a, const RequestPtr& b) {
          return std::tie(a->dispatch_time, a->rid) <
                 std::tie(b->dispatch_time, b->rid);
        });
  }

  int free = free_blocks();
  for (int i = 0; i < n_decode; ++i) {
    const auto& r = running_[i];
    bool grows = (r->prefilled % block_size_) == 0;
    if (grows && free <= 0 && r != oldest) {
      blocked = true;
      continue;
    }

    std::vector<KvBlock*> empty_hits;
    auto granted = log_ ? kv_.allocate(*r, 1, empty_hits, *log_)
                        : kv_.allocate(*r, 1, empty_hits, kNullRecorder);
    if (!granted.has_value()) {
      blocked = true;
      continue;
    }
    r->add_tokens(version, 1);
    r->prefilled += 1;
    if (grows) --free;
    stepped.push_back(r);
  }
  return {std::move(stepped), blocked};
}

int RolloutInstance::prefill_chunk(const Request& req, int prefilled, int budget,
                                 int free) const {
  int chunk = std::min(req.prompt_len + req.generated - prefilled, budget);
  if (chunk_cap_ > 0) {
    chunk = std::min(chunk, chunk_cap_);
  }
  int have = blocks_for(prefilled, block_size_);
  chunk = std::min(chunk, (have + std::max(0, free)) * block_size_ - prefilled);
  // Pool is the authority on capacity.
  std::vector<KvBlock*> empty_hits;
  while (chunk > 0 && !kv_.can_allocate(req, chunk, empty_hits)) {
    chunk -= block_size_;
  }
  return std::max(0, chunk);
}

std::pair<double, std::vector<RequestPtr>> RolloutInstance::engine_step(
    int version) {
  int n_d = static_cast<int>(running_.size());
  int n_decode = std::min(n_d, M_);
  int budget = M_ - n_decode;
  double t2 = 0;

  double prefill_ctx_sum = 0;
  double prefill_work = 0;
  int prefill_tokens = 0;
  int n_prefill_reqs = 0;
  int admitted_blocks = 0;
  std::vector<RequestPtr> finished_prefill;
  int batch_count = n_in_batch();

  auto [stepped, decode_blocked] = decode_running_once(version);
  Schedule rows;
  if (scheduled_) {
    n_d = n_decode = static_cast<int>(stepped.size());
    rows.reserve(stepped.size() + waiting_.size());
    for (const auto& r : stepped) {
      rows.emplace_back(r->rid, r->prefilled - 1, r->prompt_len, 1);
    }
  }
  std::vector<RequestPtr> newly_done;
  for (const auto& r : stepped) {
    if (r->remaining() <= 0) newly_done.push_back(r);
  }

  int free = free_blocks();
  int prefill_hit = 0;

  // Iterate over the waiting list. Copy the list to iterate safely since
  // requests may be moved during the loop.
  std::vector<RequestPtr> waiting_copy(waiting_.begin(), waiting_.end());
  for (const auto& req : waiting_copy) {
    if (budget <= 0) break;

    if (req->prefilled == 0) {
      if (decode_blocked) break;
      if (max_concurrency_ >= 0 && batch_count >= max_concurrency_) break;

      // One lookup, used by both the gate and the allocation, which is what
      // vLLM does with `get_computed_blocks` -> `allocate_slots`. The sequence
      // charged is net of what the prefix cache will serve; charging the whole
      // of it strands a re-admitted request behind blocks the cache is still
      // holding for it.
      auto lookup = prefix_hit_lookup(req);
      if (!running_.empty() || admitted_blocks > 0) {
        int want = req->prompt_len + req->generated;
        int need_blocks =
            blocks_for(want, block_size_) - blocks_for(lookup.second, block_size_);
        if (need_blocks > free_blocks() - admitted_blocks) {
          break;
        }
        admitted_blocks += need_blocks;
      }
      batch_count += 1;
      prefill_hit += apply_prefix_hit(req, &lookup);
      free = free_blocks();
    }

    int need = req->prompt_len + req->generated - req->prefilled;
    if (need <= 0) {
      finished_prefill.push_back(req);
      continue;
    }
    int have = blocks_for(req->prefilled, block_size_);
    int chunk = prefill_chunk(*req, req->prefilled, budget, free);
    if (chunk <= 0) break;

    std::vector<KvBlock*> empty_hits;
    auto granted = log_ ? kv_.allocate(*req, chunk, empty_hits, *log_)
                        : kv_.allocate(*req, chunk, empty_hits, kNullRecorder);
    if (!granted.has_value()) {
      throw std::runtime_error(
          "KV pool refused prefill tokens after can_allocate approved them.");
    }
    free -= blocks_for(req->prefilled + chunk, block_size_) - have;
    double extent = static_cast<double>(req->prefilled + chunk);
    prefill_ctx_sum += extent;
    prefill_work +=
        static_cast<double>(chunk) *
        (static_cast<double>(req->prefilled) + static_cast<double>(chunk) / 2.0);
    if (scheduled_) rows.emplace_back(req->rid, req->prefilled, req->ctx(), chunk);
    req->prefilled += chunk;
    prefill_tokens += chunk;
    n_prefill_reqs += 1;
    t2 += extent * extent;
    budget -= chunk;
    if (req->prefilled >= req->prompt_len + req->generated) {
      finished_prefill.push_back(req);
    }
  }

  double ctxsum = 0;
  for (const auto& r : running_) ctxsum += r->ctx();
  int n_tokens = n_decode + prefill_tokens;
  int n_reqs = n_d + n_prefill_reqs;
  double dt;
  double dt_prefill = 0.0;
  bool saturated = false;
  if (scheduled_) {
    if (rows.empty()) {
      last_decode_blocked_ = decode_blocked;
      if (deadlocked()) return {0.0, {}};
      throw std::invalid_argument("No runnable request in a nonempty rollout instance.");
    }
    auto full = quote(rows);
    dt = full.seconds;
    if (n_prefill_reqs > 0) {
      // Both quotes start at the same history. Only the real step can advance it.
      rows.resize(n_decode);
      dt_prefill = std::max(0.0, dt - quote(rows).seconds);
    }
    step_history_ = std::move(full.after);
  } else {
    dt = aggregate_->step_time(n_tokens, t2, ctxsum, n_reqs, prefill_ctx_sum,
                               prefill_work, n_prefill_reqs);
    if (dt <= 0) {
      throw std::runtime_error("Cost model returned non-positive step time.");
    }
    if (n_prefill_reqs > 0) {
      double decode = aggregate_->step_time(n_decode, 0.0, ctxsum, n_d, 0.0, 0.0, 0);
      dt_prefill = std::max(0.0, dt - decode);
    }
    saturated = aggregate_->saturated(n_tokens, t2, ctxsum, n_reqs);
  }

  step_stats_.emplace_back(
      n_tokens, n_decode, prefill_tokens, saturated, /*steps=*/1,
      /*saturated_steps=*/0, dt, scheduled_ && !prefill_tokens ? "decode" : "mixed",
      /*t=*/t_local_ + dt, prefill_hit, prefill_tokens, dt_prefill);

  for (const auto& req : finished_prefill) {
    if (!can_run_more()) break;
    auto it = std::find(waiting_.begin(), waiting_.end(), req);
    if (it != waiting_.end()) {
      waiting_.erase(it);
      req->status = ReqStatus::kRunning;
      running_.push_back(req);
    }
  }
  // Stamped below the promotion loop, mirroring the Python engine: a value taken
  // before the promotions reports the pre-step queues on every admission step.
  step_stats_.back().n_running_after = static_cast<int>(running_.size());
  step_stats_.back().n_waiting_after = static_cast<int>(waiting_.size());
  last_decode_blocked_ = decode_blocked;
  return {dt, std::move(newly_done)};
}

std::pair<int, double> RolloutInstance::decode_batch() const {
  int n_d = static_cast<int>(running_.size());
  double ctxsum = 0;
  for (const auto& r : running_) ctxsum += r->ctx();
  return {n_d, ctxsum};
}

std::optional<int> RolloutInstance::kv_exhaustion_steps() const {
  int B = block_size_;
  std::vector<int> residues(B, 0);
  for (const auto& r : running_) {
    residues[r->prefilled % B] += 1;
  }
  int base = blocks_used();
  if (base > kv_blocks_) return 0;

  int cap = 0;
  for (const auto& r : running_) {
    cap = std::max(cap, r->remaining());
  }
  if (cap == 0) return std::nullopt;

  int n_run = static_cast<int>(running_.size());
  int target = kv_blocks_ + 1;
  int best = cap + 1;
  int blocks_s = base;
  for (int s = 0; s < B; ++s) {
    int need = target - blocks_s;
    int steps;
    if (need <= 0) {
      steps = s;
    } else {
      // ceil(need / n_run) * B + s.
      steps = ((need + n_run - 1) / n_run) * B + s;
    }
    if (steps < best) best = steps;
    blocks_s += residues[(B - s) % B];
  }
  return (best <= cap) ? std::optional<int>(best) : std::nullopt;
}

double RolloutInstance::step_time_estimate() const {
  int n_d = static_cast<int>(running_.size());
  int n_decode = std::min(n_d, M_);
  int budget = M_ - n_decode;
  double t2 = 0;
  double prefill_ctx_sum = 0;
  double prefill_work = 0;
  int prefill_tokens = 0;
  int free = free_blocks();
  // Replay the decode pass's block demand, so the gates below see the pool and the
  // blocked flag of this step rather than the previous one.
  bool decode_blocked = false;
  Schedule rows;
  for (int i = 0; i < n_decode; ++i) {
    if (running_[i]->prefilled % block_size_ == 0) {
      if (free <= 0) {
        decode_blocked = true;
        if (scheduled_) continue;
      } else {
        --free;
      }
    }
    if (scheduled_) {
      const auto& r = running_[i];
      rows.emplace_back(r->rid, r->prefilled, r->prompt_len, 1);
    }
  }
  std::unordered_map<uintptr_t, int> effective;
  int n_prefill_reqs = 0;
  int admitted_blocks = 0;
  int batch_count = n_in_batch();

  for (const auto& req : waiting_) {
    if (budget <= 0) break;

    if (req->prefilled == 0) {
      if (decode_blocked) break;
      if (max_concurrency_ >= 0 && batch_count >= max_concurrency_) break;

      // The peek sits above the gate: the real step charges the sequence net of
      // what the cache serves, so pricing it at full length would refuse a step
      // the real one takes. `peek_hit_tokens` is used rather than the real
      // lookup because this path must not move the prefix cache's counters.
      const int served_tokens = kv_.peek_hit_tokens(*req);
      effective[reinterpret_cast<uintptr_t>(req.get())] = served_tokens;

      if (!running_.empty() || admitted_blocks > 0) {
        int want = req->prompt_len + req->generated;
        int need_blocks =
            blocks_for(want, block_size_) - blocks_for(served_tokens, block_size_);
        if (need_blocks > free - admitted_blocks) {
          break;
        }
        admitted_blocks += need_blocks;
      }
      batch_count += 1;
      // A hit costs blocks in the real step, where `apply_prefix_hit` allocates
      // them; leaving them out of the tally would price a chunk the step cannot
      // take.
      free -= blocks_for(served_tokens, block_size_);
    }

    uintptr_t key = reinterpret_cast<uintptr_t>(req.get());
    auto it = effective.find(key);
    int eff = (it != effective.end()) ? it->second : req->prefilled;
    if (eff == 0) {
      eff = kv_.peek_hit_tokens(*req);
      effective[key] = eff;
      free -= blocks_for(eff, block_size_);
    }
    int need = req->prompt_len + req->generated - eff;
    if (need <= 0) continue;

    int have = blocks_for(eff, block_size_);
    int chunk = prefill_chunk(*req, eff, budget, free);
    if (chunk <= 0) break;

    free -= blocks_for(eff + chunk, block_size_) - have;
    effective[key] = eff + chunk;
    if (scheduled_) rows.emplace_back(req->rid, eff, req->ctx(), chunk);
    double extent = static_cast<double>(eff + chunk);
    prefill_ctx_sum += extent;
    prefill_work +=
        static_cast<double>(chunk) *
        (static_cast<double>(eff) + static_cast<double>(chunk) / 2.0);
    prefill_tokens += chunk;
    n_prefill_reqs += 1;
    t2 += extent * extent;
    budget -= chunk;
  }

  if (scheduled_) return quote(rows).seconds;
  double ctxsum = 0;
  for (const auto& r : running_) ctxsum += r->ctx();
  int n_tokens = n_decode + prefill_tokens;
  return aggregate_->step_time(n_tokens, t2, ctxsum, n_d + n_prefill_reqs,
                          prefill_ctx_sum, prefill_work, n_prefill_reqs);
}

EngineEvent RolloutInstance::iteration_event(int version) {
  auto [dt, newly] = engine_step(version);
  t_local_ += dt;
  if (!newly.empty()) {
    auto done = retire(newly);
    std::vector<RequestPtr> evicted;
    if (deadlocked()) {
      evicted = preempt_for_progress();
    }
    return {EventKind::kRequestComplete, instance_id_, t_local_,
            std::move(done), std::move(evicted)};
  }
  if (deadlocked()) {
    return {EventKind::kPreempt, instance_id_, t_local_, {},
            preempt_for_progress()};
  }
  return {EventKind::kIterationDone, instance_id_, t_local_, {}, {}};
}

void RolloutInstance::decode_segment(int version, int k) {
  std::vector<KvBlock*> empty_hits;
  for (const auto& r : running_) {
    auto granted = log_ ? kv_.allocate(*r, k, empty_hits, *log_)
                        : kv_.allocate(*r, k, empty_hits, kNullRecorder);
    if (!granted.has_value()) {
      throw std::runtime_error(
          "KV pool refused decode tokens for a request. The step count must "
          "be one the pool can satisfy for every request.");
    }
    r->add_tokens(version, k);
    r->prefilled += k;
  }
}

EngineEvent RolloutInstance::decode_segment_event(int version) {
  auto [n_d, ctxsum] = decode_batch();
  std::vector<int> remaining_vec;
  remaining_vec.reserve(running_.size());
  for (const auto& r : running_) remaining_vec.push_back(r->remaining());
  auto [k_done, _] = next_completion(remaining_vec);
  auto k_kv = kv_exhaustion_steps();

  bool kv_bound = k_kv.has_value() && *k_kv <= k_done;
  int k = kv_bound ? std::max(0, *k_kv - 1) : k_done;

  if (k > 0) {
    decode_segment(version, k);
    double dt = aggregate_->decode_segment_time(n_d, ctxsum, k);
    t_local_ += dt;
    int saturated_steps = aggregate_->decode_saturated_steps(n_d, ctxsum, k);
    step_stats_.emplace_back(
        n_d * k, n_d * k, 0,
        saturated_steps > 0,
        k, saturated_steps, dt, "decode", t_local_);
    step_stats_.back().n_running_after = static_cast<int>(running_.size());
    step_stats_.back().n_waiting_after = static_cast<int>(waiting_.size());
  }

  if (kv_bound) {
    return {EventKind::kPreempt, instance_id_, t_local_, {},
            preempt_until_decodable()};
  }

  std::vector<RequestPtr> newly;
  for (const auto& r : running_) {
    if (r->remaining() <= 0) newly.push_back(r);
  }
  auto done = retire(newly);
  return {EventKind::kRequestComplete, instance_id_, t_local_,
          std::move(done), {}};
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
    // promote_ready() runs before the log opens, so its reclassification of
    // fully-prefilled waiting requests is not recorded. Safe because it is
    // idempotent: after an undo the request is no longer in waiting_.
    promote_ready();
    if (running_.empty() && waiting_.empty()) {
      // Idle. Drop any log, so one exists exactly while an undecided event is
      // in flight.
      recycle_log();
      return out;
    }
    open_log();
    EngineEvent ev;
    try {
      ev = (scheduled_ || !waiting_.empty()) ? iteration_event(version)
                                             : decode_segment_event(version);
    } catch (...) {
      undo_last_event();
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
  int need = blocks_for(req->prompt_len + req->target_len, block_size_);
  if (need > kv_blocks_) {
    throw std::invalid_argument(
        "Request " + std::to_string(req->rid) + " needs " +
        std::to_string(need) + " KV blocks but instance " +
        std::to_string(instance_id_) + " only has " +
        std::to_string(kv_blocks_) + " blocks. So it can never be admitted.");
  }
  if (max_running_ >= 0 && n_active() >= max_running_) return false;
  if (reject_if_waiting_ && !waiting_.empty()) return false;
  if (reject_if_running_full_ && !can_schedule_new()) return false;
  if (reject_if_kv_full_) {
    int committed = 0;
    for (const auto& r : waiting_) committed += r->ctx();
    for (const auto& r : running_) committed += r->ctx();
    if (blocks_for(committed + req->prompt_len, block_size_) > kv_blocks_) {
      return false;
    }
  }
  req->status = ReqStatus::kWaiting;
  req->dispatch_time = t;
  req->instance_id = instance_id_;
  waiting_.push_back(req);
  return true;
}

std::vector<RequestPtr> RolloutInstance::run_until(double t_limit, int version) {
  std::vector<RequestPtr> done;
  while (t_local_ < t_limit) {
    auto [got, reached] = advance_to(t_limit, version);
    done.insert(done.end(), got.begin(), got.end());
    if (reached) break;
    if (running_.empty() && waiting_.empty()) break;
  }
  return done;
}

std::tuple<std::vector<RequestPtr>, bool> RolloutInstance::advance_to(
    double t_limit, int version, int max_steps) {
  std::vector<RequestPtr> done;
  int steps = 0;
  while (t_local_ < t_limit) {
    promote_ready();
    if (!waiting_.empty() || (scheduled_ && !running_.empty())) {
      if (steps >= max_steps) return {std::move(done), false};
      ++steps;
      // Run the step even when it cannot finish before `t_limit`, and let the
      // clock overshoot. Snapping `t_local_` to the limit instead consumes the
      // interval without executing the work; with a tool return every fraction
      // of a second aligning the fleet, a step longer than the gap would never
      // run and an instance with a full waiting queue idled for the run. The
      // clock moves by the latency of the step that ran, the same `dt` the event
      // path charges, so one instance keeps one clock whichever path advances
      // it. Scheduled pricing can reject a layout after KV allocation. Keep that
      // iteration reversible and use its actual quote exactly once.
      if (scheduled_) open_log();
      std::vector<RequestPtr> newly;
      double dt = 0.0;
      try {
        auto step = engine_step(version);
        dt = step.first;
        newly = std::move(step.second);
        if (scheduled_) commit_last_event();
      } catch (...) {
        if (scheduled_) undo_last_event();
        throw;
      }
      t_local_ += dt;
      auto retired = retire(newly);
      done.insert(done.end(), retired.begin(), retired.end());
      if (!newly.empty()) return {std::move(done), false};
      if (t_local_ >= t_limit) return {std::move(done), true};
      if (deadlocked()) {
        if (preempt_for_progress().empty()) {
          t_local_ = t_limit;
          return {std::move(done), true};
        }
      }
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
    auto k_kv = kv_exhaustion_steps();
    bool kv_bound = k_kv.has_value() && *k_kv <= k_done;
    int k_int = kv_bound ? std::max(0, *k_kv - 1) : k_done;
    double budget_time = t_limit - t_local_;
    int k_budget = aggregate_->decode_steps_within(n_d, ctxsum, budget_time);

    int k = std::min(k_int, k_budget);
    if (k < k_int) {
      // The budget bounded the segment, not a completion: run one more step so
      // the advance ends just past `t_limit` instead of stopping short. Snapping
      // the clock to the limit instead leaves that interval unexecuted.
      ++k;
    }
    if (k > 0) {
      decode_segment(version, k);
      double dt = aggregate_->decode_segment_time(n_d, ctxsum, k);
      t_local_ += dt;
      int saturated_steps = aggregate_->decode_saturated_steps(n_d, ctxsum, k);
      step_stats_.emplace_back(
          n_d * k, n_d * k, 0,
          saturated_steps > 0,
          k, saturated_steps, dt, "decode", t_local_);
      step_stats_.back().n_running_after = static_cast<int>(running_.size());
      step_stats_.back().n_waiting_after = static_cast<int>(waiting_.size());
    }

    if (blocks_used() > kv_blocks_) {
      preempt_until_decodable();
      return {std::move(done), false};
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
      preempt_until_decodable();
      return {std::move(done), false};
    }
    if (k == 0) {
      t_local_ = t_limit;
      return {std::move(done), true};
    }
  }
  return {std::move(done), true};
}

// --- Deadlock and preemption ---

bool RolloutInstance::deadlocked() const {
  if (running_.empty() || free_blocks() > 0) return false;
  bool prefill_blocked = false;
  for (const auto& r : waiting_) {
    if (r->prompt_len + r->generated - r->prefilled > 0) {
      prefill_blocked = true;
      break;
    }
  }
  return last_decode_blocked_ &&
         (prefill_blocked || static_cast<int>(running_.size()) > 1);
}

std::vector<RequestPtr> RolloutInstance::preempt_for_progress() {
  return preempt_until_decodable();
}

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

RequestPtr RolloutInstance::preempt_one(RequestPtr victim) {
  if (running_.empty()) return nullptr;
  if (!victim) {
    victim = running_.back();
  }
  auto it = std::find(running_.begin(), running_.end(), victim);
  if (it != running_.end()) {
    running_.erase(it);
  }
  victim->status = ReqStatus::kPreempted;
  victim->num_preemptions += 1;
  victim->reprefill_tokens += victim->ctx();
  if (log_) {
    kv_.free(*victim, *log_);
  } else {
    kv_.free(*victim, kNullRecorder);
  }
  victim->prefilled = 0;
  waiting_.insert(waiting_.begin(), victim);
  n_preemptions_ += 1;
  return victim;
}

std::vector<RequestPtr> RolloutInstance::preempt_until_decodable() {
  std::vector<RequestPtr> evicted;
  while (!running_.empty()) {
    int needed = 0;
    for (const auto& r : running_) {
      if ((r->prefilled % block_size_) == 0) ++needed;
    }
    if (free_blocks() >= needed) break;

    // Find oldest across both lists.
    RequestPtr oldest;
    for (const auto& r : running_) {
      if (!oldest ||
          std::tie(r->dispatch_time, r->rid) <
              std::tie(oldest->dispatch_time, oldest->rid)) {
        oldest = r;
      }
    }
    for (const auto& r : waiting_) {
      if (!oldest ||
          std::tie(r->dispatch_time, r->rid) <
              std::tie(oldest->dispatch_time, oldest->rid)) {
        oldest = r;
      }
    }

    std::vector<RequestPtr> victims;
    for (const auto& r : running_) {
      if (r != oldest) victims.push_back(r);
    }
    if (victims.empty()) break;

    auto victim = preempt_one(pick_victim(victims));
    if (!victim) break;
    evicted.push_back(victim);
  }
  return evicted;
}

RequestPtr RolloutInstance::pick_victim(
    const std::vector<RequestPtr>& victims) const {
  if (eviction_) {
    RequestPtr chosen = eviction_(victims, t_local_);
    if (chosen) return chosen;
  }
  // The default is newest-dispatched first, vLLM's reverse arrival order.
  return *std::max_element(
      victims.begin(), victims.end(),
      [](const RequestPtr& a, const RequestPtr& b) {
        return std::tie(a->dispatch_time, a->rid) <
               std::tie(b->dispatch_time, b->rid);
      });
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
  aborted.reserve(running_.size() + waiting_.size());
  for (const auto& r : running_) aborted.push_back(r);
  for (const auto& r : waiting_) aborted.push_back(r);
  for (const auto& r : aborted) {
    release(r, /*keep_tokens=*/true);
    r->status = ReqStatus::kWaiting;
  }
  if (requeue) {
    waiting_.assign(aborted.begin(), aborted.end());
  } else {
    waiting_.clear();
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
      auto it_w = std::find(waiting_.begin(), waiting_.end(), r);
      if (it_w != waiting_.end()) {
        waiting_.erase(it_w);
      } else {
        continue;
      }
    }
    release(r, keep_tokens);
    if (keep_tokens) {
      r->status = ReqStatus::kWaiting;
      if (requeue) {
        waiting_.push_back(r);
      }
    }
    canceled.push_back(r);
  }
  return canceled;
}

}  // namespace srl::engine
