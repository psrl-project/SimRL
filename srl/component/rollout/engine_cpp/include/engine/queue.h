// srl/component/rollout/engine_cpp/include/engine/queue.h
//
// The engine's waiting queue, in vLLM's shape.
//
// Port of srl/component/rollout/engine/queue.py. The scheduling policy is a
// property of the queue object, not an `if` inside the scheduler. `kFcfs` is a
// deque. `kPriority` is a heap ordered by `(priority, arrival_time, rid)`.
#pragma once

#include <cstddef>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include "engine/request.h"

namespace srl::engine {

// The order in which a `RequestQueue` serves waiting requests.
enum class SchedulingPolicy {
  kFcfs,
  kPriority,
};

// Parse the config string `"fcfs"` or `"priority"`. Throws
// std::invalid_argument for anything else.
SchedulingPolicy scheduling_policy_from_string(const std::string& name);

// The config spelling of `policy`, for the pickle.
const char* scheduling_policy_name(SchedulingPolicy policy);

// Abstract base class for waiting queues.
class RequestQueue {
 public:
  virtual ~RequestQueue() = default;

  virtual void add_request(const RequestPtr& request) = 0;
  virtual RequestPtr pop_request() = 0;
  virtual RequestPtr peek_request() const = 0;
  virtual void prepend_request(const RequestPtr& request) = 0;
  virtual void prepend_requests(const std::vector<RequestPtr>& requests) = 0;
  virtual void remove_request(const RequestPtr& request) = 0;
  virtual void remove_requests(const std::vector<RequestPtr>& requests) = 0;
  // Requests in service order. For read-only readers and undo snapshots.
  virtual std::vector<RequestPtr> list() const = 0;
  virtual bool empty() const = 0;
  virtual size_t size() const = 0;
};

// A first-come-first-served queue backed by a deque.
class FcfsRequestQueue : public RequestQueue {
 public:
  void add_request(const RequestPtr& request) override;
  RequestPtr pop_request() override;
  RequestPtr peek_request() const override;
  void prepend_request(const RequestPtr& request) override;
  void prepend_requests(const std::vector<RequestPtr>& requests) override;
  void remove_request(const RequestPtr& request) override;
  void remove_requests(const std::vector<RequestPtr>& requests) override;
  std::vector<RequestPtr> list() const override;
  bool empty() const override { return items_.empty(); }
  size_t size() const override { return items_.size(); }

 private:
  std::deque<RequestPtr> items_;
};

// A queue ordered by `(priority, arrival_time, rid)`.
//
// Lower `priority` values are served first. Ties break on the earlier
// `arrival_time`, then on the smaller `rid`.
class PriorityRequestQueue : public RequestQueue {
 public:
  void add_request(const RequestPtr& request) override;
  RequestPtr pop_request() override;
  RequestPtr peek_request() const override;
  void prepend_request(const RequestPtr& request) override;
  void prepend_requests(const std::vector<RequestPtr>& requests) override;
  void remove_request(const RequestPtr& request) override;
  void remove_requests(const std::vector<RequestPtr>& requests) override;
  std::vector<RequestPtr> list() const override;
  bool empty() const override { return heap_.empty(); }
  size_t size() const override { return heap_.size(); }

 private:
  struct Entry {
    int priority;
    double arrival_time;
    int rid;
    RequestPtr request;
  };
  // min-heap: `std::push_heap` puts the "largest" under `operator<` at the
  // front, so a heap that serves the smallest key uses the greater predicate.
  struct EntryGreater {
    bool operator()(const Entry& a, const Entry& b) const;
  };
  struct EntryLess {
    bool operator()(const Entry& a, const Entry& b) const;
  };

  std::vector<Entry> heap_;
};

// Build the queue a policy asks for.
std::unique_ptr<RequestQueue> create_request_queue(SchedulingPolicy policy);

}  // namespace srl::engine
