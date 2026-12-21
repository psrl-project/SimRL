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
    std::string mamba_cache_mode)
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
      kv_(kv_blocks, block_size, enable_prefix_caching, mamba_cache_mode_) {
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
  int state = (mamba_cache_mode_ != "off")
                  ? static_cast<int>(waiting_.size() + running_.size())
                  : 0;
  return blocks_for(committed, block_size_) + state;
}

int RolloutInstance::state_peak() const {
  if (mamba_cache_mode_ == "align") return 2;
  if (mamba_cache_mode_ == "none") return 1;
  return 0;
}

int RolloutInstance::boundary_cost() const {
  return 1 + (mamba_cache_mode_ == "align" ? 1 : 0);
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

PrefixHit RolloutInstance::prefix_hit_lookup(const RequestPtr& req) {
  if (!enable_prefix_caching_ || req->prefilled > 0) return PrefixHit{};

  PrefixHit hit = log_ ? kv_.computed_blocks(*req, *log_)
                       : kv_.computed_blocks(*req, kNullRecorder);
  if (hit.tokens <= 0) return PrefixHit{};
  // The same condition `apply_prefix_hit` refuses on. Crediting a hit the
  // allocation would then decline admits a request that cannot fund its next
  // token, and the instance stalls with nothing able to make progress.
  if (!kv_.can_allocate(*req, 1, hit)) return PrefixHit{};
  return hit;
}

int RolloutInstance::apply_prefix_hit(const RequestPtr& req,
                                      const PrefixHit* lookup) {
  if (!enable_prefix_caching_ || req->prefilled > 0) return 0;

  PrefixHit hit;
  if (lookup != nullptr) {
    hit = *lookup;
  } else {
    hit = log_ ? kv_.computed_blocks(*req, *log_)
               : kv_.computed_blocks(*req, kNullRecorder);
  }
  if (hit.tokens <= 0) return 0;
  if (!kv_.can_allocate(*req, 1, hit)) return 0;

  if (log_) {
    kv_.allocate(*req, 0, hit, *log_);
  } else {
    kv_.allocate(*req, 0, hit, kNullRecorder);
  }

  req->prefilled = hit.tokens;
  req->prefix_hit_tokens += hit.tokens;
  return hit.tokens;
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
    // `blocks_for(p + 1) - blocks_for(p) == 1` exactly when
    // `p % block_size == 0`. A boundary crossing also allocates a state block
    // in align mode, which `boundary_cost` accounts for.
    bool grows = (r->prefilled % block_size_) == 0;
    int needed = grows ? boundary_cost() : 0;
    // Stale state snapshots this allocation will prune return to the free
    // list, so the gate credits them exactly as the slow path and the twin do.
    int freed = 0;
    if (mamba_cache_mode_ == "align" && kv_.linear() != nullptr) {
      freed = kv_.linear()->freed_by_prune(*r, r->prefilled);
    }
    if (grows && free + freed < needed && r != oldest) {
      blocked = true;
      continue;
    }

    auto granted = log_ ? kv_.allocate(*r, 1, PrefixHit{}, *log_)
                        : kv_.allocate(*r, 1, PrefixHit{}, kNullRecorder);
    if (!granted.has_value()) {
      blocked = true;
      continue;
    }
    r->add_tokens(version, 1);
    r->prefilled += 1;
    free = free_blocks();
    stepped.push_back(r);
  }
  return {std::move(stepped), blocked};
}

int RolloutInstance::prefill_chunk(const Request& req, int prefilled,
                                    int budget, int free, int state_held,
                                    int state_freed) const {
  const int B = block_size_;
  int chunk = std::min(req.prompt_len + req.generated - prefilled, budget);
  if (chunk_cap_ > 0) {
    chunk = std::min(chunk, chunk_cap_);
  }
  if (chunk <= 0) return 0;
  int lo = blocks_for(prefilled, B);
  int free_eff = std::max(0, free);
  int allowed;
  if (mamba_cache_mode_ == "align") {
    if (prefilled > 0) free_eff += std::max(0, state_freed);
    allowed = free_eff / 2;
  } else if (mamba_cache_mode_ == "none") {
    allowed = free_eff - (state_held > 0 ? 0 : 1);
  } else {
    allowed = free_eff;
  }
  if (allowed < 0) return 0;
  chunk = std::min(chunk, (lo + allowed) * B - prefilled);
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
        int served = blocks_for(lookup.tokens, block_size_);
        int need_blocks =
            blocks_for(want, block_size_) - served + state_peak();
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
    int state_held = 0;
    int state_freed = 0;
    if (const LinearStateManager* linear = kv_.linear()) {
      state_held = linear->blocks_held(*req);
      state_freed = linear->freed_by_prune(*req, req->prefilled);
    }
    int chunk = prefill_chunk(*req, req->prefilled, budget, free, state_held,
                              state_freed);
    if (chunk <= 0) break;

    auto granted = log_ ? kv_.allocate(*req, chunk, PrefixHit{}, *log_)
                        : kv_.allocate(*req, chunk, PrefixHit{}, kNullRecorder);
    if (!granted.has_value()) {
      throw std::runtime_error(
          "KV pool refused prefill tokens after can_allocate approved them.");
    }
    free = free_blocks();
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

RolloutInstance::AlignPrefix RolloutInstance::align_prefix_decode(
    int cap) const {
  const int B = block_size_;
  const LinearStateManager* linear = kv_.linear();
  std::unordered_map<int, int> holders;
  for (const auto& req : waiting_) {
    for (KvBlock* block : linear->held_blocks(*req)) {
      holders[block->block_id] += 1;
    }
  }
  for (const auto& req : running_) {
    for (KvBlock* block : linear->held_blocks(*req)) {
      holders[block->block_id] += 1;
    }
  }
  std::vector<std::map<int, int>> held_maps;
  std::vector<int> shared_tcs;
  for (const auto& req : running_) {
    std::vector<int> indices = linear->held_indices(*req);
    std::vector<KvBlock*> blocks = linear->held_blocks(*req);
    std::map<int, int> held;
    for (size_t i = 0; i < indices.size(); ++i) {
      held[indices[i]] = blocks[i]->block_id;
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
  int occupancy = blocks_used();
  for (int step = 1; step <= limit; ++step) {
    for (size_t i = 0; i < running_.size(); ++i) {
      int p = running_[i]->prefilled + step - 1;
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
      if (needed > (kv_blocks_ - occupancy) + static_cast<int>(prunable.size())) {
        return {step, occupancy, limit};
      }
      for (int j : prunable) {
        int bid = held[j];
        held.erase(j);
        holders[bid] -= 1;
        if (holders[bid] == 0) occupancy -= 1;
      }
      if (needed > kv_blocks_ - occupancy) {
        return {step, occupancy, limit};
      }
      if (state_new) {
        int fresh = -(step * static_cast<int>(running_.size()) +
                      static_cast<int>(i) + 1);
        held[blocks_for(p, B)] = fresh;
        holders[fresh] = 1;
        occupancy += 1;
      }
      occupancy += attn_new;
    }
  }
  return {std::nullopt, occupancy, limit};
}

std::optional<int> RolloutInstance::kv_exhaustion_steps() const {
  const int B = block_size_;
  const int n_run = static_cast<int>(running_.size());
  std::vector<int> residues(B, 0);
  for (const auto& r : running_) {
    residues[r->prefilled % B] += 1;
  }
  if (blocks_used() > kv_blocks_) return 0;
  int cap = 0;
  for (const auto& r : running_) {
    cap = std::max(cap, r->remaining());
  }
  if (cap == 0) return std::nullopt;
  const int target = kv_blocks_ + 1;
  const bool align = mamba_cache_mode_ == "align";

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
    AlignPrefix prefix = align_prefix_decode(cap);
    if (prefix.failed_step.has_value()) return *prefix.failed_step;
    if (prefix.limit >= cap) return std::nullopt;
    min_t = prefix.limit + 1;
    int qT = prefix.limit / B;
    int sT = prefix.limit % B;
    base = prefix.occupancy - (qT * n_run + attn_cum[sT] + state_extra[sT]);
    // Peak occupancy inside a steady step, relative to occupancy(t - 1).
    std::vector<int> phase_cum(B, 0);
    phase_peak.assign(B, 0);
    for (const auto& r : running_) {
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
    base = blocks_used();
    min_t = 1;
    phase_peak = crossing_at;
  }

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

double RolloutInstance::step_time_estimate() const {
  int n_d = static_cast<int>(running_.size());
  int n_decode = std::min(n_d, M_);
  int budget = M_ - n_decode;
  double t2 = 0;
  double prefill_ctx_sum = 0;
  double prefill_work = 0;
  int prefill_tokens = 0;
  int free = free_blocks();
  const LinearStateManager* linear = kv_.linear();
  std::unordered_map<const Request*, int> held_state;
  if (linear != nullptr) {
    for (const auto& req : waiting_) {
      held_state[req.get()] = linear->blocks_held(*req);
    }
    for (const auto& req : running_) {
      held_state[req.get()] = linear->blocks_held(*req);
    }
  }
  // Net reference-count change this replayed step has already applied to each
  // state block, keyed by block id. The twin does not mutate the pool, so a
  // snapshot shared by two holders would otherwise report `ref_cnt == 1` to
  // both prunes and its freeing would be credited twice.
  std::unordered_map<int, int> state_ref_delta;
  auto pruned_states = [&](const Request& req,
                           int start) -> std::vector<KvBlock*> {
    if (linear == nullptr || mamba_cache_mode_ != "align") return {};
    return linear->prunable_blocks(req, start);
  };
  auto freed_states = [&](const std::vector<KvBlock*>& blocks) {
    int n = 0;
    for (const auto* b : blocks) {
      auto it = state_ref_delta.find(b->block_id);
      int delta = (it != state_ref_delta.end()) ? it->second : 0;
      if (b->ref_cnt + delta == 1) ++n;
    }
    return n;
  };
  // Replay the decode pass's block demand, so the gates below see the pool and the
  // blocked flag of this step rather than the previous one.
  bool decode_blocked = false;
  Schedule rows;
  for (int i = 0; i < n_decode; ++i) {
    const auto& r = running_[i];
    int p = r->prefilled;
    bool grows = (p % block_size_) == 0;
    int needed = grows ? boundary_cost() : 0;
    auto pruned = pruned_states(*r, p);
    int freed = freed_states(pruned);
    bool blocked = false;
    if (grows) {
      if (free + freed < needed) {
        blocked = true;
      } else {
        free -= needed;
        free += freed;
      }
    } else {
      free += freed;
    }
    if (blocked) {
      decode_blocked = true;
      if (scheduled_) continue;
    } else {
      for (const auto* b : pruned) --state_ref_delta[b->block_id];
    }
    if (scheduled_) rows.emplace_back(r->rid, p, r->prompt_len, 1);
  }

  std::unordered_map<const Request*, int> effective;
  int n_prefill_reqs = 0;
  int admitted_blocks = 0;
  int batch_count = n_in_batch();

  for (const auto& req : waiting_) {
    if (budget <= 0) break;
    const Request* key = req.get();

    if (req->prefilled == 0) {
      if (decode_blocked) break;
      if (max_concurrency_ >= 0 && batch_count >= max_concurrency_) break;

      // The peek sits above the gate: the real step charges the sequence net of
      // what the cache serves, so pricing it at full length would refuse a step
      // the real one takes.
      PrefixHit hit = kv_.preview_hit(*req);
      int eff0 = hit.tokens;
      effective[key] = eff0;
      if (!running_.empty() || admitted_blocks > 0) {
        int want = req->prompt_len + req->generated;
        int served = blocks_for(eff0, block_size_);
        int need_blocks =
            blocks_for(want, block_size_) - served + state_peak();
        if (need_blocks > free - admitted_blocks) {
          break;
        }
        admitted_blocks += need_blocks;
      }
      batch_count += 1;
      // A hit costs blocks in the real step, where `apply_prefix_hit` allocates
      // them; leaving them out of the tally would price a chunk the step cannot
      // take.
      free -= blocks_for(eff0, block_size_) +
              (hit.state_block != nullptr ? 1 : 0);
      if (hit.state_block != nullptr) {
        held_state[key] = 1;
        state_ref_delta[hit.state_block->block_id] += 1;
      }
    }

    auto eit = effective.find(key);
    int eff = (eit != effective.end()) ? eit->second : req->prefilled;
    int need = req->prompt_len + req->generated - eff;
    if (need <= 0) continue;

    int have = blocks_for(eff, block_size_);
    auto pruned = pruned_states(*req, eff);
    int state_freed = freed_states(pruned);
    auto hit = held_state.find(key);
    int state_held = (hit != held_state.end()) ? hit->second : 0;
    int chunk = prefill_chunk(*req, eff, budget, free, state_held, state_freed);
    if (chunk <= 0) break;
    for (const auto* b : pruned) --state_ref_delta[b->block_id];

    int pre = state_held;
    int new_state = 0;
    if (linear == nullptr) {
      new_state = 0;
    } else if (mamba_cache_mode_ == "none") {
      int post = 1;
      new_state = post - pre;
      held_state[key] = post;
    } else {
      int lo = blocks_for(eff, block_size_);
      int hi = blocks_for(eff + chunk, block_size_);
      int post = (eff > 0 ? 1 : 0) + (hi - lo);
      new_state = hi - lo;
      held_state[key] = post;
    }
    free -= blocks_for(eff + chunk, block_size_) - have + new_state -
            state_freed;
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

std::vector<std::pair<int, int>> RolloutInstance::align_decode_steps(
    const Request& req, int p0, int k) const {
  const int B = block_size_;
  const LinearStateManager* linear = kv_.linear();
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
    steps.insert(s);
    if (s + 1 <= k) steps.insert(s + 1);
    s += B;
  }
  std::vector<std::pair<int, int>> out;
  out.reserve(steps.size());
  for (int step : steps) out.emplace_back(step, p0 + step - 1);
  return out;
}

void RolloutInstance::decode_segment(int version, int k) {
  if (k <= 0) return;
  if (mamba_cache_mode_ != "align") {
    for (const auto& r : running_) {
      auto granted = log_ ? kv_.allocate(*r, k, PrefixHit{}, *log_)
                          : kv_.allocate(*r, k, PrefixHit{}, kNullRecorder);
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
         align_decode_steps(*running_[order], starts[order], k)) {
      events.push_back({step, static_cast<int>(order), order, start});
    }
  }
  std::sort(events.begin(), events.end(), [](const Event& a, const Event& b) {
    return a.step != b.step ? a.step < b.step : a.order < b.order;
  });
  for (const auto& ev : events) {
    const auto& r = running_[ev.index];
    r->prefilled = ev.start;
    auto granted = log_ ? kv_.allocate(*r, 1, PrefixHit{}, *log_)
                        : kv_.allocate(*r, 1, PrefixHit{}, kNullRecorder);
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
      auto granted = log_ ? kv_.allocate(*r, remaining, PrefixHit{}, *log_)
                          : kv_.allocate(*r, remaining, PrefixHit{}, kNullRecorder);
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
  if (running_.empty() || free_blocks() >= boundary_cost()) return false;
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
      if ((r->prefilled % block_size_) == 0) needed += boundary_cost();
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
