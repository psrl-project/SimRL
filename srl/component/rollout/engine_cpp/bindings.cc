// srl/component/rollout/engine_cpp/bindings.cc
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "engine/cost_model.h"
#include "engine/event.h"
#include "engine/instance.h"
#include "engine/request.h"
#include "engine/version.h"

namespace py = pybind11;

void bind_replay(py::module_& m);

namespace {

// CPython's `float // float`, step for step (`_float_div_mod` in
// `Objects/floatobject.c`). `std::floor(a / b)` disagrees with it near integers.
double py_floordiv(double vx, double wx) {
  double mod = std::fmod(vx, wx);
  double div = (vx - mod) / wx;
  if (mod != 0.0) {
    if ((wx < 0) != (mod < 0)) div -= 1.0;
  }
  double floordiv;
  if (div != 0.0) {
    floordiv = std::floor(div);
    if (div - floordiv > 0.5) floordiv += 1.0;
  } else {
    floordiv = std::copysign(0.0, vx / wx);
  }
  return floordiv;
}

// CPython's one-argument `round(float)`, which rounds half to even.
double py_round(double x) {
  double rounded = std::round(x);
  if (std::fabs(x - rounded) == 0.5) rounded = 2.0 * std::round(x / 2.0);
  return rounded;
}

// `int(x)` for the finite, non-negative values these keys take.
int64_t py_int(double x) { return static_cast<int64_t>(x); }

struct GemmKey {
  int64_t tokens;
  int64_t requests;
  // A decode step prices its collective from the graph-timed table, so the same
  // (tokens, requests) is a different sum in a prefill step. Mirrors
  // `ComposedRollout._gemm_comm_sum`'s key.
  bool decode;
  bool operator==(const GemmKey& o) const {
    return tokens == o.tokens && requests == o.requests && decode == o.decode;
  }
};
struct GemmKeyHash {
  size_t operator()(const GemmKey& k) const {
    return std::hash<int64_t>{}(k.tokens * 1000003 + k.requests * 2 + (k.decode ? 1 : 0));
  }
};

// Mirrors `ComposedRollout._attention_key`, where context is
// `(seq_len, prefill_reqs)` and either part may be None.
struct AttentionKey {
  bool has_context;
  int64_t seq_len;
  int64_t prefill_reqs;
  bool has_generation;
  int64_t generation;
  int64_t decode_requests;
  bool operator==(const AttentionKey& o) const {
    return has_context == o.has_context && seq_len == o.seq_len &&
           prefill_reqs == o.prefill_reqs && has_generation == o.has_generation &&
           generation == o.generation && decode_requests == o.decode_requests;
  }
};
struct AttentionKeyHash {
  size_t operator()(const AttentionKey& k) const {
    size_t h = std::hash<int64_t>{}(k.seq_len);
    auto mix = [&h](int64_t v) {
      h ^= std::hash<int64_t>{}(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(k.prefill_reqs);
    mix(k.generation);
    mix(k.decode_requests);
    mix((k.has_context ? 1 : 0) | (k.has_generation ? 2 : 0));
    return h;
  }
};

// The bit pattern of a double, so a memo key separates values exactly. Two doubles
// that compare equal but differ in bits, such as 0.0 and -0.0, are different keys.
uint64_t double_bits(double value) {
  uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

// The arguments of `decode_segment_time` and `decode_saturated_steps`.
struct SegmentKey {
  int64_t n_d;
  uint64_t ctxsum_bits;
  int64_t k;

  bool operator==(const SegmentKey& other) const {
    return n_d == other.n_d && ctxsum_bits == other.ctxsum_bits && k == other.k;
  }
};

struct SegmentKeyHash {
  size_t operator()(const SegmentKey& key) const {
    size_t seed = std::hash<int64_t>{}(key.n_d);
    seed ^= std::hash<uint64_t>{}(key.ctxsum_bits) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    seed ^= std::hash<int64_t>{}(key.k) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    return seed;
  }
};

// Entries are exact, so dropping them only costs recomputation.
constexpr size_t kMaxTermEntries = size_t{1} << 18;

}  // namespace

struct PyStepHistory final : srl::engine::StepHistory {
  explicit PyStepHistory(py::object state) : value(std::move(state)) {
    if (value.is_none()) {
      throw std::invalid_argument("A scheduled cost model must supply per-instance history.");
    }
  }
  py::object value;
};

py::object history_to_py(const srl::engine::HistoryPtr& history) {
  if (!history) return py::none();
  return dynamic_cast<const PyStepHistory&>(*history).value;
}

// One shared Python program. Each instance owns the immutable input to its next quote.
class PyScheduledCostModel final : public srl::engine::ScheduledCostModel {
 public:
  explicit PyScheduledCostModel(py::object cost)
      : cost_(std::move(cost)), price_(cost_.attr("cpp_step_pricer")()) {}

  py::object py_cost() const { return cost_; }

  srl::engine::HistoryPtr new_step_history(int tp) const override {
    py::gil_scoped_acquire gil;
    return std::make_shared<PyStepHistory>(cost_.attr("new_step_history")(tp));
  }

  srl::engine::StepQuote scheduled_time(
      const srl::engine::Schedule& rows,
      const srl::engine::HistoryPtr& history) const override {
    py::gil_scoped_acquire gil;
    auto [seconds, after] = price_(rows, history_to_py(history))
                                .cast<std::pair<double, py::object>>();
    return {seconds, std::make_shared<PyStepHistory>(std::move(after))};
  }

 private:
  py::object cost_;
  py::object price_;
};

// Trampoline: wraps any Python RolloutCostModel so C++ can call it.
//
// NOTE(claude): A model that publishes `cpp_term_spec()` has `step_time`
// assembled here from two term memos, so Python is called once per distinct key
// rather than once per step. Keys use CPython's float semantics and terms are
// summed in `predict`'s order, so the result is bit-identical to `predict`.
class PyRolloutCostModel : public srl::engine::RolloutCostModel {
 public:
  PyRolloutCostModel(py::object py_cost) : py_cost_(std::move(py_cost)) {
    py::object spec_fn = py::getattr(py_cost_, "cpp_term_spec", py::none());
    if (!spec_fn.is_none()) {
      py::object spec = spec_fn();
      if (!spec.is_none()) {
        term_fast_path_ = true;
        attention_layers_ = spec["attention_layers"].cast<int64_t>();
        std::string mode =
            spec.attr("get")("prefill_attention", "mean_extent").cast<std::string>();
        chunk_work_mode_ = (mode == "chunk_work");
        gemm_fn_ = py_cost_.attr("_gemm_comm_sum");
        attention_fn_ = py_cost_.attr("_attention_from_key");
      }
    }
  }

  bool term_fast_path() const { return term_fast_path_; }

  // The wrapped Python cost object, which is all a pickle needs to rebuild this wrapper.
  py::object py_cost() const { return py_cost_; }

  // `phase` is unused because the Python model derives it from the step
  // arguments itself, and passing ours would let the two disagree.
  double predict(const std::string& /*phase*/, double n_tokens, double sum_l2,
                 double ctxsum, int n_reqs, double prefill_ctx,
                 double prefill_work, int prefill_reqs) override {
    py::gil_scoped_acquire gil;
    return py_cost_
        .attr("step_time")(n_tokens, sum_l2, ctxsum, n_reqs, prefill_ctx,
                           prefill_work, prefill_reqs)
        .cast<double>();
  }

  std::tuple<double, double, double> decode_coeffs(int n_d,
                                                   double ctxsum) override {
    py::gil_scoped_acquire gil;
    py::tuple result = py_cost_.attr("decode_coeffs")(n_d, ctxsum);
    return {result[0].cast<double>(), result[1].cast<double>(),
            result[2].cast<double>()};
  }

  bool saturated(double n_tokens, double t2, double ctxsum,
                 int n_reqs) override {
    py::gil_scoped_acquire gil;
    return py_cost_.attr("saturated")(n_tokens, t2, ctxsum, n_reqs)
        .cast<bool>();
  }

  // The segment queries are forwarded too. The C++ defaults rebuild them from
  // `decode_coeffs`, a secant approximation of what the Python model integrates.
  // `decode_segment_time` and `decode_saturated_steps` are memoised on their exact
  // arguments, so a repeated query returns the value Python returned for it.

  double step_time(double n_tokens, double t2, double ctxsum, int n_reqs,
                   double prefill_ctx, double prefill_work,
                   int prefill_reqs) override {
    if (term_fast_path_) {
      double extent_sum = (prefill_ctx != 0.0) ? prefill_ctx : n_tokens;
      // Inputs Python would reject or divide by zero on go to Python, so it raises.
      bool invalid = n_tokens < 0 || t2 < 0 || ctxsum < 0 || n_reqs < 0 ||
                     prefill_ctx < 0 || prefill_work < 0 || prefill_reqs < 0 ||
                     (t2 > 0 && extent_sum == 0.0);
      if (!invalid) {
        return step_time_from_terms(n_tokens, t2, ctxsum, n_reqs, extent_sum,
                                    prefill_work, prefill_reqs);
      }
    }
    py::gil_scoped_acquire gil;
    return py_cost_
        .attr("step_time")(n_tokens, t2, ctxsum, n_reqs, prefill_ctx,
                           prefill_work, prefill_reqs)
        .cast<double>();
  }

  double decode_segment_time(int n_d, double ctxsum, int k) override {
    SegmentKey key{static_cast<int64_t>(n_d), double_bits(ctxsum), static_cast<int64_t>(k)};
    auto it = segment_memo_.find(key);
    if (it != segment_memo_.end()) return it->second;
    double value;
    {
      py::gil_scoped_acquire gil;
      value = py_cost_.attr("decode_segment_time")(n_d, ctxsum, k).cast<double>();
    }
    if (segment_memo_.size() >= kMaxTermEntries) segment_memo_.clear();
    segment_memo_.emplace(key, value);
    return value;
  }

  int decode_steps_within(int n_d, double ctxsum, double budget) override {
    py::gil_scoped_acquire gil;
    return py_cost_.attr("decode_steps_within")(n_d, ctxsum, budget).cast<int>();
  }

  int decode_saturated_steps(int n_d, double ctxsum, int k) override {
    SegmentKey key{static_cast<int64_t>(n_d), double_bits(ctxsum), static_cast<int64_t>(k)};
    auto it = saturated_memo_.find(key);
    if (it != saturated_memo_.end()) return it->second;
    int value;
    {
      py::gil_scoped_acquire gil;
      value = py_cost_.attr("decode_saturated_steps")(n_d, ctxsum, k).cast<int>();
    }
    if (saturated_memo_.size() >= kMaxTermEntries) saturated_memo_.clear();
    saturated_memo_.emplace(key, value);
    return value;
  }

 private:
  // `ComposedRollout.predict` for a dense model, whose expert term is zero.
  double step_time_from_terms(double n_tokens, double t2, double ctxsum,
                              int n_reqs, double extent_sum, double prefill_work,
                              int prefill_reqs) {
    int64_t requests = std::max<int64_t>(n_reqs, 1);
    int64_t tokens = std::max<int64_t>(py_int(py_round(n_tokens)), 1);

    AttentionKey akey{false, 0, 0, false, 0, requests};
    if (t2 > 0) {
      akey.has_context = true;
      if (chunk_work_mode_) {
        // Mirrors `ComposedRollout._context_extent` in work mode: keep the measured
        // request count and reduce the lengths to the work-preserving length.
        int64_t count = prefill_reqs > 0
                            ? prefill_reqs
                            : std::max<int64_t>(
                                  py_int(py_round(std::pow(extent_sum, 2.0) / t2)), 1);
        double work = prefill_work > 0.0 ? prefill_work : t2 / 2.0;
        akey.seq_len = std::max<int64_t>(
            py_int(py_round(std::sqrt(2.0 * work / static_cast<double>(count)))), 1);
        akey.prefill_reqs = count;
      } else {
        akey.seq_len = std::max<int64_t>(py_int(py_floordiv(t2, extent_sum)), 1);
        akey.prefill_reqs = std::max<int64_t>(
            py_int(py_round(std::pow(extent_sum, 2.0) / t2)), 1);
      }
    }
    // The generation query runs over the decoding requests only; the prefilling ones are
    // the context query, so counting them here reads the decode kernel's KV history
    // `(n_d + n_p) / n_d` times over. Mirrors `ComposedRollout._attention_key`.
    akey.decode_requests = std::max<int64_t>(requests - akey.prefill_reqs, 1);
    if (ctxsum > 0) {
      akey.has_generation = true;
      akey.generation = std::max<int64_t>(
          py_int(py_floordiv(ctxsum, static_cast<double>(akey.decode_requests))), 1);
    }

    // A pure decode step has no prefilling extent; that is the same condition
    // `RolloutWorkload.from_step` uses to name the phase.
    double total = gemm_term(GemmKey{tokens, requests, t2 == 0.0});
    total += static_cast<double>(attention_layers_) * attention_term(akey);
    return total;
  }

  double gemm_term(const GemmKey& key) {
    auto it = gemm_memo_.find(key);
    if (it != gemm_memo_.end()) return it->second;
    double value;
    {
      py::gil_scoped_acquire gil;
      value = gemm_fn_(key.tokens, key.requests, key.decode).cast<double>();
    }
    if (gemm_memo_.size() >= kMaxTermEntries) gemm_memo_.clear();
    gemm_memo_.emplace(key, value);
    return value;
  }

  double attention_term(const AttentionKey& key) {
    auto it = attention_memo_.find(key);
    if (it != attention_memo_.end()) return it->second;
    double value;
    {
      py::gil_scoped_acquire gil;
      py::object context = key.has_context
                               ? py::object(py::make_tuple(key.seq_len, key.prefill_reqs))
                               : py::object(py::none());
      py::object generation = key.has_generation ? py::object(py::int_(key.generation))
                                                 : py::object(py::none());
      value = attention_fn_(context, generation, key.decode_requests).cast<double>();
    }
    if (attention_memo_.size() >= kMaxTermEntries) attention_memo_.clear();
    attention_memo_.emplace(key, value);
    return value;
  }

  py::object py_cost_;
  bool term_fast_path_ = false;
  bool chunk_work_mode_ = false;
  int64_t attention_layers_ = 0;
  py::object gemm_fn_;
  py::object attention_fn_;
  std::unordered_map<GemmKey, double, GemmKeyHash> gemm_memo_;
  std::unordered_map<AttentionKey, double, AttentionKeyHash> attention_memo_;
  std::unordered_map<SegmentKey, double, SegmentKeyHash> segment_memo_;
  std::unordered_map<SegmentKey, int, SegmentKeyHash> saturated_memo_;
};

namespace {

// The engine's eviction hook for a Python strategy, or an empty function for None,
// which restores the vLLM default. Shared by `set_eviction` and the unpickler, so a
// loaded instance consults its strategy exactly as a configured one does.
//
// Lifetime constraint: the function captures `strategy` as a py::object, and
// pybind11's garbage collector support does not traverse what a std::function
// captures. The collector therefore cannot see the edge from the instance to its
// strategy. A strategy that holds a reference back to the instance it is installed
// on forms a cycle the collector cannot break, so that instance is never freed.
// Strategies must not keep a reference to their instance. The four shipped ones
// (vllm_lru, longest_ctx, shortest_ctx, latest_deadline) do not.
srl::engine::RolloutInstance::EvictionFn make_eviction_fn(const py::object& strategy) {
  if (strategy.is_none()) return nullptr;
  return [strategy](const std::vector<srl::engine::RequestPtr>& victims,
                    double now) -> srl::engine::RequestPtr {
    py::gil_scoped_acquire gil;
    py::object chosen = strategy.attr("select")(victims, now);
    if (chosen.is_none()) return nullptr;
    return chosen.cast<srl::engine::RequestPtr>();
  };
}

py::object hash_to_py(const srl::engine::BlockHash& h) {
  return py::make_tuple(h.is_shared, h.id, h.index, h.is_state);
}

srl::engine::BlockHash hash_from_py(const py::handle& obj) {
  auto t = py::cast<py::tuple>(obj);
  if (t.size() != 4) throw std::invalid_argument("A block hash is a 4-tuple.");
  return {t[0].cast<bool>(), t[3].cast<bool>(), t[1].cast<int>(),
          t[2].cast<int>()};
}

// Every key the saved KV state carries. Maps are lists of pairs, so a duplicate key
// stays visible to the restore's checks instead of vanishing into a dict.
py::dict kv_state_to_py(const srl::engine::KvState& kv) {
  py::list blocks;
  for (const auto& b : kv.pool.blocks) {
    blocks.append(py::make_tuple(
        b.ref_cnt, b.block_hash.has_value() ? hash_to_py(*b.block_hash) : py::object(py::none())));
  }
  py::list hash_map;
  for (const auto& [h, id] : kv.pool.hash_map) hash_map.append(py::make_tuple(hash_to_py(h), id));
  py::list held;
  for (const auto& [rid, ids] : kv.held) held.append(py::make_tuple(rid, py::cast(ids)));
  py::list n_cached;
  for (const auto& [rid, n] : kv.n_cached) n_cached.append(py::make_tuple(rid, n));
  py::dict out;
  out["blocks"] = blocks;
  out["free_list"] = kv.pool.free_list;
  out["hash_map"] = hash_map;
  out["eviction_count"] = kv.pool.eviction_count;
  out["held"] = held;
  out["n_cached"] = n_cached;
  out["mamba_cache_mode"] = kv.mamba_cache_mode;
  py::list linear_held;
  for (const auto& [rid, entries] : kv.linear_held) {
    py::list items;
    for (const auto& [index, id] : entries) {
      items.append(py::make_tuple(index, id));
    }
    linear_held.append(py::make_tuple(rid, items));
  }
  out["linear_held"] = linear_held;
  py::list linear_cached;
  for (const auto& [rid, n] : kv.linear_cached) {
    linear_cached.append(py::make_tuple(rid, n));
  }
  out["linear_cached"] = linear_cached;
  out["queries"] = kv.queries;
  out["hits"] = kv.hits;
  return out;
}

srl::engine::KvState kv_state_from_py(const py::dict& d) {
  srl::engine::KvState kv;
  for (auto item : d["blocks"]) {
    auto t = py::cast<py::tuple>(item);
    srl::engine::BlockRecord rec;
    rec.ref_cnt = t[0].cast<int>();
    if (!t[1].is_none()) rec.block_hash = hash_from_py(t[1]);
    kv.pool.blocks.push_back(rec);
  }
  kv.pool.free_list = d["free_list"].cast<std::vector<int>>();
  for (auto item : d["hash_map"]) {
    auto t = py::cast<py::tuple>(item);
    kv.pool.hash_map.emplace_back(hash_from_py(t[0]), t[1].cast<int>());
  }
  kv.pool.eviction_count = d["eviction_count"].cast<int>();
  for (auto item : d["held"]) {
    auto t = py::cast<py::tuple>(item);
    kv.held.emplace_back(t[0].cast<int>(), t[1].cast<std::vector<int>>());
  }
  for (auto item : d["n_cached"]) {
    auto t = py::cast<py::tuple>(item);
    kv.n_cached.emplace_back(t[0].cast<int>(), t[1].cast<int>());
  }
  kv.mamba_cache_mode = d["mamba_cache_mode"].cast<std::string>();
  for (auto item : d["linear_held"]) {
    auto t = py::cast<py::tuple>(item);
    std::vector<std::pair<int, int>> entries;
    for (auto entry : t[1]) {
      auto e = py::cast<py::tuple>(entry);
      entries.emplace_back(e[0].cast<int>(), e[1].cast<int>());
    }
    kv.linear_held.emplace_back(t[0].cast<int>(), std::move(entries));
  }
  for (auto item : d["linear_cached"]) {
    auto t = py::cast<py::tuple>(item);
    kv.linear_cached.emplace_back(t[0].cast<int>(), t[1].cast<int>());
  }
  kv.queries = d["queries"].cast<int>();
  kv.hits = d["hits"].cast<int>();
  return kv;
}

// The constructor's arguments, by the names the constructor takes them under.
py::dict instance_config_to_py(const srl::engine::RolloutInstance& inst) {
  py::dict out;
  out["token_budget"] = inst.token_budget();
  out["kv_blocks"] = inst.kv_blocks();
  out["block_size"] = inst.block_size();
  out["max_running"] = inst.max_running();
  out["max_concurrency"] = inst.max_concurrency();
  out["chunk_cap"] = inst.chunk_cap();
  out["instance_id"] = inst.instance_id();
  out["tp"] = inst.tp();
  out["reject_if_kv_full"] = inst.reject_if_kv_full();
  out["reject_if_waiting"] = inst.reject_if_waiting();
  out["reject_if_running_full"] = inst.reject_if_running_full();
  out["enable_prefix_caching"] = inst.enable_prefix_caching();
  out["mamba_cache_mode"] = inst.mamba_cache_mode();
  out["scheduling_policy"] = inst.scheduling_policy();
  return out;
}

// Pickle form for CppRolloutInstance. The instance has a Python `__dict__` (it holds
// the eviction strategy), so the state carries it and `__setstate__` returns the new
// instance together with that dict, which pybind11 puts back on the object. A
// RolloutInstance cannot move, so it is built on the heap and handed over by pointer.
py::dict instance_getstate(const py::object& self_obj) {
  const auto& self = self_obj.cast<const srl::engine::RolloutInstance&>();
  auto st = self.export_state();
  py::dict out;
  out["config"] = instance_config_to_py(self);
  // The one wrapper every instance on the simulator shares, so pickle's memo keeps
  // them sharing it.
  out["cost"] = py::cast(self.cost());
  out["t_local"] = st.t_local;
  out["n_preemptions"] = st.n_preemptions;
  if (st.step_history) out["step_history"] = history_to_py(st.step_history);
  // The requests themselves, not copies: the inventory and the router hold the same
  // objects, and pickle's memo only keeps that true if they are saved as objects.
  out["waiting"] = py::cast(st.waiting);
  out["running"] = py::cast(st.running);
  out["completed"] = py::cast(st.completed);
  out["step_stats"] = py::cast(st.step_stats);
  out["kv"] = kv_state_to_py(st.kv);
  out["attrs"] = self_obj.attr("__dict__");
  return out;
}

std::pair<std::unique_ptr<srl::engine::RolloutInstance>, py::dict> instance_setstate(
    const py::dict& state) {
  auto config = py::cast<py::dict>(state["config"]);
  // The constructor parses this too, and throws there first on a spelling
  // neither engine knows.
  auto policy = config["scheduling_policy"].cast<std::string>();
  auto inst = std::make_unique<srl::engine::RolloutInstance>(
      state["cost"].cast<std::shared_ptr<srl::engine::EngineCost>>(),
      config["token_budget"].cast<int>(), config["kv_blocks"].cast<int>(),
      config["block_size"].cast<int>(), config["max_running"].cast<int>(),
      config["max_concurrency"].cast<int>(), config["chunk_cap"].cast<int>(),
      config["instance_id"].cast<int>(), config["tp"].cast<int>(),
      config["reject_if_kv_full"].cast<bool>(), config["reject_if_waiting"].cast<bool>(),
      config["reject_if_running_full"].cast<bool>(),
      config["enable_prefix_caching"].cast<bool>(),
      config["mamba_cache_mode"].cast<std::string>(), policy);
  srl::engine::InstanceState st;
  st.t_local = state["t_local"].cast<double>();
  st.n_preemptions = state["n_preemptions"].cast<int>();
  st.scheduling_policy = srl::engine::scheduling_policy_from_string(policy);
  if (state.contains("step_history")) {
    st.step_history = std::make_shared<PyStepHistory>(state["step_history"]);
  }
  st.waiting = state["waiting"].cast<std::vector<srl::engine::RequestPtr>>();
  st.running = state["running"].cast<std::vector<srl::engine::RequestPtr>>();
  st.completed = state["completed"].cast<std::vector<srl::engine::RequestPtr>>();
  st.step_stats = state["step_stats"].cast<std::vector<srl::engine::StepStat>>();
  st.kv = kv_state_from_py(py::cast<py::dict>(state["kv"]));
  inst->restore_state(st);
  auto attrs = py::cast<py::dict>(state["attrs"]);
  if (attrs.contains("eviction")) inst->set_eviction(make_eviction_fn(attrs["eviction"]));
  return {std::move(inst), attrs};
}

}  // namespace

PYBIND11_MODULE(_engine_cpp, m) {
  bind_replay(m);
  m.doc() = "C++ rollout engine backend for SimRL";
  m.def("version", &srl::engine::version, "Engine version string");

  py::enum_<srl::engine::ReqStatus>(m, "ReqStatus")
      .value("QUEUED", srl::engine::ReqStatus::kQueued)
      .value("WAITING", srl::engine::ReqStatus::kWaiting)
      .value("RUNNING", srl::engine::ReqStatus::kRunning)
      .value("PREEMPTED", srl::engine::ReqStatus::kPreempted)
      .value("RECOMPUTING", srl::engine::ReqStatus::kRecomputing)
      .value("DONE", srl::engine::ReqStatus::kDone)
      .value("CONSUMED", srl::engine::ReqStatus::kConsumed)
      .value("DROPPED", srl::engine::ReqStatus::kDropped);

  py::class_<srl::engine::Segment>(m, "CppSegment")
      .def(py::init<int, int>(), py::arg("version"), py::arg("tokens") = 0)
      .def_readwrite("version", &srl::engine::Segment::version)
      .def_readwrite("tokens", &srl::engine::Segment::tokens)
      .def(py::pickle(
          [](const srl::engine::Segment& self) {
            return py::make_tuple(self.version, self.tokens);
          },
          [](py::tuple t) {
            if (t.size() != 2) throw std::runtime_error("Invalid CppSegment state.");
            return srl::engine::Segment{t[0].cast<int>(), t[1].cast<int>()};
          }));

  py::class_<srl::engine::Request,
             std::shared_ptr<srl::engine::Request>>(m, "CppRequest")
      .def(py::init([](int rid, int prompt_len, int target_len, int v_traj,
                       int group_id, int group_index, int source_group_id) {
             auto r = std::make_shared<srl::engine::Request>();
             r->rid = rid;
             r->prompt_len = prompt_len;
             r->target_len = target_len;
             r->v_traj = v_traj;
             r->group_id = group_id;
             r->group_index = group_index;
             r->source_group_id = source_group_id;
             return r;
           }),
           py::arg("rid"), py::arg("prompt_len"), py::arg("target_len"),
           py::arg("v_traj"), py::arg("group_id") = srl::engine::kNoGroupId,
           py::arg("group_index") = 0, py::arg("source_group_id") = 0)
      .def_readwrite("rid", &srl::engine::Request::rid)
      .def_readwrite("prompt_len", &srl::engine::Request::prompt_len)
      .def_readwrite("target_len", &srl::engine::Request::target_len)
      .def_readwrite("v_traj", &srl::engine::Request::v_traj)
      .def_readwrite("group_id", &srl::engine::Request::group_id)
      .def_readwrite("group_index", &srl::engine::Request::group_index)
      .def_readwrite("source_group_id",
                     &srl::engine::Request::source_group_id)
      .def_readwrite("instance_id", &srl::engine::Request::instance_id)
      .def_readwrite("admit_time", &srl::engine::Request::admit_time)
      .def_readwrite("dispatch_time", &srl::engine::Request::dispatch_time)
      .def_readwrite("priority", &srl::engine::Request::priority)
      .def_readwrite("arrival_time", &srl::engine::Request::arrival_time)
      .def_readwrite("generated", &srl::engine::Request::generated)
      .def_readwrite("prefilled", &srl::engine::Request::prefilled)
      // Accept both the C++ ReqStatus and the Python ReqStatus by name.
      .def_property("status",
          [](const srl::engine::Request& self) { return self.status; },
          [](srl::engine::Request& self, py::object val) {
            try {
              self.status = val.cast<srl::engine::ReqStatus>();
              return;
            } catch (py::cast_error&) {}
            static const std::unordered_map<std::string,
                                            srl::engine::ReqStatus>
                name_map = {
                    {"QUEUED", srl::engine::ReqStatus::kQueued},
                    {"WAITING", srl::engine::ReqStatus::kWaiting},
                    {"RUNNING", srl::engine::ReqStatus::kRunning},
                    {"PREEMPTED", srl::engine::ReqStatus::kPreempted},
                    {"RECOMPUTING", srl::engine::ReqStatus::kRecomputing},
                    {"DONE", srl::engine::ReqStatus::kDone},
                    {"CONSUMED", srl::engine::ReqStatus::kConsumed},
                    {"DROPPED", srl::engine::ReqStatus::kDropped},
                };
            auto name = val.attr("name").cast<std::string>();
            auto it = name_map.find(name);
            if (it == name_map.end()) {
              throw py::value_error("Unknown ReqStatus: " + name);
            }
            self.status = it->second;
          })
      .def_readwrite("complete_time", &srl::engine::Request::complete_time)
      .def_readwrite("consume_version",
                     &srl::engine::Request::consume_version)
      .def_readwrite("num_aborts", &srl::engine::Request::num_aborts)
      .def_readwrite("num_preemptions",
                     &srl::engine::Request::num_preemptions)
      .def_readwrite("num_reroutes", &srl::engine::Request::num_reroutes)
      .def_readwrite("router_enqueue_time",
                     &srl::engine::Request::router_enqueue_time)
      .def_readwrite("reprefill_tokens",
                     &srl::engine::Request::reprefill_tokens)
      .def_readwrite("prefix_hit_tokens",
                     &srl::engine::Request::prefix_hit_tokens)
      .def_readwrite("shared_prefix_boundary",
                     &srl::engine::Request::shared_prefix_boundary)
      .def_readwrite("segments", &srl::engine::Request::segments)
      .def_property_readonly("remaining", &srl::engine::Request::remaining)
      .def_property_readonly("ctx", &srl::engine::Request::ctx)
      .def_property_readonly("v_min", &srl::engine::Request::v_min)
      .def_property_readonly("v_max", &srl::engine::Request::v_max)
      .def("add_tokens", &srl::engine::Request::add_tokens)
      .def("staleness_true",
           [](const srl::engine::Request& self) -> int {
             if (!self.consume_version.has_value()) {
               throw std::runtime_error("Request was never consumed.");
             }
             return *self.consume_version - self.v_min();
           })
      .def("staleness_reported",
           [](const srl::engine::Request& self) -> int {
             if (!self.consume_version.has_value()) {
               throw std::runtime_error("Request was never consumed.");
             }
             return *self.consume_version - self.v_max();
           })
      // The state tuple lists every field of `srl::engine::Request`, in declaration
      // order. A field left out comes back as its default and nothing else notices, so
      // `tests/test_engine_cpp_pickle.py` enumerates the writable properties of this
      // class and fails when one has no sample value. Add a new field to getstate,
      // setstate, the size check and that test together. The pickle returns a
      // `shared_ptr` because the class is held by one.
      .def(py::pickle(
          [](const srl::engine::Request& r) {
            std::vector<std::pair<int, int>> segments;
            segments.reserve(r.segments.size());
            for (const auto& seg : r.segments) {
              segments.emplace_back(seg.version, seg.tokens);
            }
            return py::make_tuple(
                r.rid, r.prompt_len, r.target_len, r.v_traj, r.group_id,
                r.group_index, r.source_group_id, r.instance_id, r.admit_time,
                r.dispatch_time, r.priority, r.arrival_time, segments, r.generated,
                r.prefilled,
                static_cast<int>(r.status), r.complete_time, r.consume_version,
                r.num_aborts, r.num_preemptions, r.num_reroutes,
                r.router_enqueue_time, r.reprefill_tokens, r.prefix_hit_tokens,
                r.shared_prefix_boundary);
          },
          [](py::tuple t) {
            if (t.size() != 25) throw std::runtime_error("Invalid CppRequest state.");
            auto r = std::make_shared<srl::engine::Request>();
            r->rid = t[0].cast<int>();
            r->prompt_len = t[1].cast<int>();
            r->target_len = t[2].cast<int>();
            r->v_traj = t[3].cast<int>();
            r->group_id = t[4].cast<int>();
            r->group_index = t[5].cast<int>();
            r->source_group_id = t[6].cast<int>();
            r->instance_id = t[7].cast<std::optional<int>>();
            r->admit_time = t[8].cast<double>();
            r->dispatch_time = t[9].cast<double>();
            r->priority = t[10].cast<int>();
            r->arrival_time = t[11].cast<double>();
            for (const auto& seg : t[12].cast<std::vector<std::pair<int, int>>>()) {
              r->segments.push_back({seg.first, seg.second});
            }
            r->generated = t[13].cast<int>();
            r->prefilled = t[14].cast<int>();
            r->status = static_cast<srl::engine::ReqStatus>(t[15].cast<int>());
            r->complete_time = t[16].cast<std::optional<double>>();
            r->consume_version = t[17].cast<std::optional<int>>();
            r->num_aborts = t[18].cast<int>();
            r->num_preemptions = t[19].cast<int>();
            r->num_reroutes = t[20].cast<int>();
            r->router_enqueue_time = t[21].cast<double>();
            r->reprefill_tokens = t[22].cast<int>();
            r->prefix_hit_tokens = t[23].cast<int>();
            r->shared_prefix_boundary = t[24].cast<int>();
            return r;
          }));

  py::enum_<srl::engine::EventKind>(m, "EventKind")
      .value("ITERATION_DONE", srl::engine::EventKind::kIterationDone)
      .value("REQUEST_COMPLETE", srl::engine::EventKind::kRequestComplete)
      .value("PREEMPT", srl::engine::EventKind::kPreempt);

  py::class_<srl::engine::EngineEvent>(m, "CppEngineEvent")
      .def(py::init<>())
      .def_readwrite("kind", &srl::engine::EngineEvent::kind)
      .def_readwrite("instance_id", &srl::engine::EngineEvent::instance_id)
      .def_readwrite("t", &srl::engine::EngineEvent::t)
      .def_readwrite("completed", &srl::engine::EngineEvent::completed)
      .def_readwrite("preempted", &srl::engine::EngineEvent::preempted);

  // --- StepStat ---

  py::class_<srl::engine::StepStat>(m, "CppStepStat")
      .def(py::init<>())
      .def_readwrite("n_tokens", &srl::engine::StepStat::n_tokens)
      .def_readwrite("n_decode", &srl::engine::StepStat::n_decode)
      .def_readwrite("n_prefill", &srl::engine::StepStat::n_prefill)
      .def_readwrite("saturated", &srl::engine::StepStat::saturated)
      .def_readwrite("steps", &srl::engine::StepStat::steps)
      .def_readwrite("saturated_steps",
                     &srl::engine::StepStat::saturated_steps)
      .def_readwrite("dt", &srl::engine::StepStat::dt)
      .def_readwrite("dt_prefill", &srl::engine::StepStat::dt_prefill)
      .def_readwrite("phase", &srl::engine::StepStat::phase)
      .def_readwrite("t", &srl::engine::StepStat::t)
      .def_readwrite("n_prefill_hit",
                     &srl::engine::StepStat::n_prefill_hit)
      .def_readwrite("n_prefill_computed",
                     &srl::engine::StepStat::n_prefill_computed)
      .def_readwrite("n_running_after",
                     &srl::engine::StepStat::n_running_after)
      .def_readwrite("n_waiting_after",
                     &srl::engine::StepStat::n_waiting_after)
      // Lists every field of `srl::engine::StepStat`. The pickle test enumerates the
      // properties of this class, so a field added here must be added to getstate,
      // setstate and the size check as well.
      .def(py::pickle(
          [](const srl::engine::StepStat& s) {
            return py::make_tuple(s.n_tokens, s.n_decode, s.n_prefill,
                                  s.saturated, s.steps, s.saturated_steps, s.dt,
                                  s.dt_prefill, s.phase, s.t, s.n_prefill_hit,
                                  s.n_prefill_computed, s.n_running_after,
                                  s.n_waiting_after);
          },
          [](py::tuple t) {
            if (t.size() != 14) throw std::runtime_error("Invalid CppStepStat state.");
            srl::engine::StepStat s;
            s.n_tokens = t[0].cast<int>();
            s.n_decode = t[1].cast<int>();
            s.n_prefill = t[2].cast<int>();
            s.saturated = t[3].cast<bool>();
            s.steps = t[4].cast<int>();
            s.saturated_steps = t[5].cast<int>();
            s.dt = t[6].cast<double>();
            s.dt_prefill = t[7].cast<double>();
            s.phase = t[8].cast<std::string>();
            s.t = t[9].cast<double>();
            s.n_prefill_hit = t[10].cast<int>();
            s.n_prefill_computed = t[11].cast<int>();
            s.n_running_after = t[12].cast<int>();
            s.n_waiting_after = t[13].cast<int>();
            return s;
          }));

  // --- Cost models ---

  py::class_<srl::engine::EngineCost, std::shared_ptr<srl::engine::EngineCost>>(
      m, "_EngineCost");

  py::class_<PyScheduledCostModel, srl::engine::EngineCost,
             std::shared_ptr<PyScheduledCostModel>>(m, "PyScheduledCostModel")
      .def(py::init<py::object>(), py::arg("py_cost"))
      .def(py::pickle(
          [](const PyScheduledCostModel& self) { return self.py_cost(); },
          [](py::object cost) {
            return std::make_shared<PyScheduledCostModel>(std::move(cost));
          }));

  py::class_<srl::engine::RolloutCostModel, srl::engine::EngineCost,
             std::shared_ptr<srl::engine::RolloutCostModel>>(
      m, "CppRolloutCostModel")
      .def("step_time", &srl::engine::RolloutCostModel::step_time,
           py::arg("n_tokens"), py::arg("t2"), py::arg("ctxsum"),
           py::arg("n_reqs") = 0, py::arg("prefill_ctx") = 0.0,
           py::arg("prefill_work") = 0.0, py::arg("prefill_reqs") = 0)
      .def("decode_segment_time",
           &srl::engine::RolloutCostModel::decode_segment_time)
      .def("decode_steps_within",
           &srl::engine::RolloutCostModel::decode_steps_within)
      .def("decode_saturated_steps",
           &srl::engine::RolloutCostModel::decode_saturated_steps);

  // Trampoline: wraps any Python RolloutCostModel so C++ RolloutInstance can call it.
  py::class_<PyRolloutCostModel, srl::engine::RolloutCostModel,
             std::shared_ptr<PyRolloutCostModel>>(m, "PyWrappedCostModel")
      .def(py::init<py::object>(), py::arg("py_cost"))
      .def_property_readonly("term_fast_path",
                             &PyRolloutCostModel::term_fast_path)
      // Only the wrapped object is state. The memos are exact caches that
      // refill on demand, so a rebuilt wrapper differs from the original in speed alone.
      .def(py::pickle(
          [](const PyRolloutCostModel& self) { return self.py_cost(); },
          [](py::object py_cost) {
            return std::make_shared<PyRolloutCostModel>(std::move(py_cost));
          }));

  py::class_<srl::engine::PsrlCostModel,
             srl::engine::RolloutCostModel,
             std::shared_ptr<srl::engine::PsrlCostModel>>(
      m, "PsrlCostModel")
      .def(py::init<double, double, double, double, double, double, bool>(),
           py::arg("prefill_other_b"), py::arg("prefill_attn_k"),
           py::arg("prefill_other_k"), py::arg("decode_other_b"),
           py::arg("decode_attn_k"), py::arg("decode_other_k"),
           py::arg("chunk_work_mode") = true);

  py::class_<srl::engine::UnifiedRooflineCostModel,
             srl::engine::RolloutCostModel,
             std::shared_ptr<srl::engine::UnifiedRooflineCostModel>>(
      m, "UnifiedRooflineCostModel")
      .def(py::init<double, double, double, double, double, int, bool>(),
           py::arg("F"), py::arg("W") = 0.0, py::arg("G") = 0.0,
           py::arg("A_p") = 0.0, py::arg("A_d") = 0.0, py::arg("b") = 16,
           py::arg("chunk_work_mode") = true);

  // --- Advance module functions ---

  m.def("crossing_step", &srl::engine::crossing_step, py::arg("F"),
        py::arg("alpha"), py::arg("beta"), py::arg("k_cap") = -1);
  m.def("elapsed", &srl::engine::elapsed, py::arg("F"), py::arg("alpha"),
        py::arg("beta"), py::arg("k"));
  m.def("steps_within", &srl::engine::steps_within, py::arg("F"),
        py::arg("alpha"), py::arg("beta"), py::arg("budget"));
  m.def("next_completion", &srl::engine::next_completion,
        py::arg("remaining"));

  // --- Instance ---

  py::class_<srl::engine::InstanceLoad>(m, "CppInstanceLoad")
      .def_readwrite("instance_id",
                     &srl::engine::InstanceLoad::instance_id)
      .def_readwrite("n_waiting", &srl::engine::InstanceLoad::n_waiting)
      .def_readwrite("n_running", &srl::engine::InstanceLoad::n_running)
      .def_readwrite("kv_utilization",
                     &srl::engine::InstanceLoad::kv_utilization)
      .def_readwrite("total_ctx", &srl::engine::InstanceLoad::total_ctx)
      .def_readwrite("tp", &srl::engine::InstanceLoad::tp)
      .def_property_readonly("n_active",
                             &srl::engine::InstanceLoad::n_active);

  py::class_<srl::engine::RolloutInstance>(m, "CppRolloutInstance", py::dynamic_attr())
      .def(py::init([](std::shared_ptr<srl::engine::EngineCost> cost,
                       int token_budget, int kv_blocks, int block_size,
                       int max_concurrency, bool enable_prefix_caching,
                       std::string mamba_cache_mode,
                       int instance_id, int tp, int max_running,
                       int chunk_cap, bool reject_if_kv_full,
                       bool reject_if_waiting,
                       bool reject_if_running_full,
                       std::string scheduling_policy) {
             return std::make_unique<srl::engine::RolloutInstance>(
                 std::move(cost), token_budget, kv_blocks, block_size,
                 max_running, max_concurrency, chunk_cap, instance_id, tp,
                 reject_if_kv_full, reject_if_waiting, reject_if_running_full,
                 enable_prefix_caching, std::move(mamba_cache_mode),
                 std::move(scheduling_policy));
           }),
           py::arg("cost"), py::arg("token_budget"), py::arg("kv_blocks"),
           py::arg("block_size") = 16, py::arg("max_concurrency") = -1,
           py::arg("enable_prefix_caching") = true,
           py::arg("mamba_cache_mode") = "off",
           py::arg("instance_id") = 0, py::arg("tp") = 1,
           py::arg("max_running") = -1, py::arg("chunk_cap") = -1,
           py::arg("reject_if_kv_full") = false,
           py::arg("reject_if_waiting") = false,
           py::arg("reject_if_running_full") = false,
           py::arg("scheduling_policy") = "fcfs")
      // The whole KV state as plain Python data, so tests can compare it at block
      // level. Counters alone miss a wrong free-list order or a stale hash.
      .def("debug_kv_state",
           [](const srl::engine::RolloutInstance& self) {
             const auto& kv = self.kv();
             const auto& pool = kv.pool();
             py::dict out;
             out["free_list"] = pool.free_list_ids();
             out["free_list_reverse"] = pool.free_list_ids_reversed();
             py::dict held;
             for (const auto& [rid, blocks] : kv.held()) {
               py::list ids;
               for (const auto* b : blocks) ids.append(b->block_id);
               held[py::int_(rid)] = ids;
             }
             out["held"] = held;
             py::dict n_cached;
             for (const auto& [rid, n] : kv.n_cached()) n_cached[py::int_(rid)] = n;
             out["n_cached"] = n_cached;
             py::dict hashes;
             for (const auto& [h, b] : pool.hash_map()) {
               hashes[hash_to_py(h)] = b->block_id;
             }
             out["hash_map"] = hashes;
             py::list blocks;
             for (const auto& b : pool.blocks()) {
               py::object hash = py::none();
               if (b.block_hash.has_value()) {
                 hash = hash_to_py(*b.block_hash);
               }
               blocks.append(py::make_tuple(b.ref_cnt, hash));
             }
             out["blocks"] = blocks;
             out["eviction_count"] = pool.eviction_count;
             py::dict linear_held;
             py::dict linear_cached;
             if (const auto* linear = kv.linear()) {
               for (const auto& [rid, held_map] : linear->held()) {
                 py::list items;
                 for (const auto& [index, block] : held_map) {
                   items.append(py::make_tuple(index, block->block_id));
                 }
                 linear_held[py::int_(rid)] = items;
               }
               for (const auto& [rid, n] : linear->cached()) {
                 linear_cached[py::int_(rid)] = n;
               }
             }
             out["linear_held"] = linear_held;
             out["linear_cached"] = linear_cached;
             return out;
           })
      // Test only. Points one free-list link of `block_id` at `target_id`, which
      // builds a list the restore's checks never let through, so a test can show
      // that a walk over a corrupt list raises. `forward` picks `next_free`,
      // otherwise `prev_free`.
      .def(
          "_debug_set_free_link",
          [](const srl::engine::RolloutInstance& self, int block_id, int target_id,
             bool forward) {
            const auto& blocks = self.kv().pool().blocks();
            auto& block = const_cast<srl::engine::KvBlock&>(blocks.at(block_id));
            auto* target = const_cast<srl::engine::KvBlock*>(&blocks.at(target_id));
            (forward ? block.next_free : block.prev_free) = target;
          },
          py::arg("block_id"), py::arg("target_id"), py::arg("forward"))
      // Lists everything an instance holds at a settled boundary. A field added to
      // `srl::engine::InstanceState` or to the constructor must be added to the
      // state here as well, and to the tests of the whole instance.
      .def(py::pickle(&instance_getstate, &instance_setstate))
      .def_property("t_local",
                    &srl::engine::RolloutInstance::t_local,
                    &srl::engine::RolloutInstance::set_t_local)
      // The strategy is the same Python object the native engine uses, so both
      // backends pick the same victim. It is also stored as `inst.eviction`,
      // which the router binds a valuator to. None restores the vLLM default.
      .def(
          "set_eviction",
          [](py::object self_obj, py::object strategy) {
            auto& self = self_obj.cast<srl::engine::RolloutInstance&>();
            self_obj.attr("eviction") = strategy;
            self.set_eviction(make_eviction_fn(strategy));
          },
          py::arg("strategy"))
      .def_property_readonly("instance_id",
                             &srl::engine::RolloutInstance::instance_id)
      .def_property_readonly("tp", &srl::engine::RolloutInstance::tp)
      .def_property_readonly("kv_blocks",
                             &srl::engine::RolloutInstance::kv_blocks)
      .def_property_readonly(
          "block_size",
          [](const srl::engine::RolloutInstance& self) {
            return self.block_size();
          })
      .def_property_readonly("mamba_cache_mode",
                             &srl::engine::RolloutInstance::mamba_cache_mode)
      .def_property_readonly("scheduling_policy",
                             &srl::engine::RolloutInstance::scheduling_policy)
      .def_property_readonly("n_preemptions",
                             &srl::engine::RolloutInstance::n_preemptions)
      .def_property_readonly("kv_queries",
                             &srl::engine::RolloutInstance::kv_queries)
      .def_property_readonly("kv_hits",
                             &srl::engine::RolloutInstance::kv_hits)
      .def_property_readonly("has_speculation",
                             &srl::engine::RolloutInstance::has_speculation)
      // NOTE(claude): pybind's `stl.h` converts a `std::vector` into a new list on
      // every read, whatever the return-value policy. Prefer the size queries and
      // `step_stats_since` below in any per-event path.
      .def_property_readonly("waiting",
                             &srl::engine::RolloutInstance::waiting)
      .def_property_readonly("running",
                             &srl::engine::RolloutInstance::running)
      .def_property_readonly("completed",
                             &srl::engine::RolloutInstance::completed)
      .def_property_readonly("step_stats",
                             &srl::engine::RolloutInstance::step_stats)
      // sizes without converting the vectors
      .def_property_readonly("n_active",
                             &srl::engine::RolloutInstance::n_active)
      .def_property_readonly(
          "n_running",
          [](const srl::engine::RolloutInstance& self) {
            return self.running().size();
          })
      .def_property_readonly(
          "n_waiting",
          [](const srl::engine::RolloutInstance& self) {
            return self.waiting_size();
          })
      .def_property_readonly(
          "n_step_stats",
          [](const srl::engine::RolloutInstance& self) {
            return self.step_stats().size();
          })
      // only the entries from `start` on, for a reader holding a cursor
      .def(
          "step_stats_since",
          [](const srl::engine::RolloutInstance& self, std::size_t start) {
            const auto& all = self.step_stats();
            if (start >= all.size()) return std::vector<srl::engine::StepStat>{};
            return std::vector<srl::engine::StepStat>(all.begin() + start,
                                                         all.end());
          },
          py::arg("start"))
      .def("blocks_used", &srl::engine::RolloutInstance::blocks_used)
      .def("free_blocks", &srl::engine::RolloutInstance::free_blocks)
      .def("committed_blocks",
           &srl::engine::RolloutInstance::committed_blocks)
      .def("get_load", &srl::engine::RolloutInstance::get_load)
      .def_property_readonly("_step_history", [](const srl::engine::RolloutInstance& self) {
        return history_to_py(self.step_history());
      })
      .def("step_time_delta",
           &srl::engine::RolloutInstance::step_time_delta)
      .def("peek_hit_tokens",
           &srl::engine::RolloutInstance::peek_hit_tokens,
           py::arg("req"))
      .def("add_request", &srl::engine::RolloutInstance::add_request,
           py::arg("req"), py::arg("t"))
      .def(
          "advance_one_event",
          [](srl::engine::RolloutInstance& self,
             int version) -> py::object {
            auto ev = self.advance_one_event(version);
            if (!ev.has_value()) return py::none();
            return py::cast(*ev);
          },
          py::arg("version"))
      .def(
          "advance_iterations",
          [](srl::engine::RolloutInstance& self, int version,
             py::object batch_until) -> py::tuple {
            // None means "produce one event, commit nothing". A tuple is a
            // bound; the caller passes t = infinity for "batch freely".
            bool has_batch_until = !batch_until.is_none();
            double t_top = 0.0;
            auto kind_top = srl::engine::ComponentKind::kRolloutInstance;
            int id_top = 0;
            if (has_batch_until) {
              auto tup = batch_until.cast<py::tuple>();
              t_top = tup[0].cast<double>();
              kind_top = static_cast<srl::engine::ComponentKind>(tup[1].cast<int>());
              id_top = tup[2].cast<int>();
            }
            auto batch = self.advance_iterations(version, has_batch_until,
                                                 t_top, kind_top, id_top);
            py::object pending = batch.pending.has_value()
                                     ? py::cast(*batch.pending)
                                     : py::object(py::none());
            return py::make_tuple(pending, batch.n_committed,
                                  batch.last_committed_t,
                                  batch.n_stats_committed);
          },
          py::arg("version"), py::arg("batch_until") = py::none())
      .def("commit_last_event",
           &srl::engine::RolloutInstance::commit_last_event)
      .def("undo_last_event",
           &srl::engine::RolloutInstance::undo_last_event)
      .def("abort_all", &srl::engine::RolloutInstance::abort_all,
           py::arg("requeue") = true)
      .def("cancel", &srl::engine::RolloutInstance::cancel,
           py::arg("reqs"), py::arg("keep_tokens") = true,
           py::arg("requeue") = true)
      .def(
          "advance_to",
          [](srl::engine::RolloutInstance& self, double t_limit, int version,
             int max_steps) {
            return self.advance_to(t_limit, version, max_steps);
          },
          py::arg("t_limit"), py::arg("version"),
          py::arg("max_steps") = 100000);
}
