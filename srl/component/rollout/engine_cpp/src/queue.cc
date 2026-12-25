// srl/component/rollout/engine_cpp/src/queue.cc
#include "engine/queue.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace srl::engine {

namespace {

bool entry_less(int priority_a, double arrival_a, int rid_a, int priority_b,
                double arrival_b, int rid_b) {
  if (priority_a != priority_b) return priority_a < priority_b;
  if (arrival_a != arrival_b) return arrival_a < arrival_b;
  return rid_a < rid_b;
}

}  // namespace

SchedulingPolicy scheduling_policy_from_string(const std::string& name) {
  if (name == "fcfs") return SchedulingPolicy::kFcfs;
  if (name == "priority") return SchedulingPolicy::kPriority;
  throw std::invalid_argument("Unknown scheduling policy: '" + name + "'.");
}

const char* scheduling_policy_name(SchedulingPolicy policy) {
  switch (policy) {
    case SchedulingPolicy::kFcfs:
      return "fcfs";
    case SchedulingPolicy::kPriority:
      return "priority";
  }
  throw std::invalid_argument("Unknown scheduling policy.");
}

// --- FcfsRequestQueue ---

void FcfsRequestQueue::add_request(const RequestPtr& request) {
  items_.push_back(request);
}

RequestPtr FcfsRequestQueue::pop_request() {
  if (items_.empty()) throw std::out_of_range("pop from an empty queue.");
  RequestPtr req = std::move(items_.front());
  items_.pop_front();
  return req;
}

RequestPtr FcfsRequestQueue::peek_request() const {
  if (items_.empty()) throw std::out_of_range("peek from an empty queue.");
  return items_.front();
}

void FcfsRequestQueue::prepend_request(const RequestPtr& request) {
  items_.push_front(request);
}

void FcfsRequestQueue::prepend_requests(
    const std::vector<RequestPtr>& requests) {
  // Push each element onto the head in turn, as `deque.extendleft` does, so the
  // last input element ends up first: `[1]` + `[2, 3]` becomes `[3, 2, 1]`.
  for (const auto& req : requests) {
    items_.push_front(req);
  }
}

void FcfsRequestQueue::remove_request(const RequestPtr& request) {
  auto it = std::find(items_.begin(), items_.end(), request);
  if (it == items_.end()) {
    throw std::invalid_argument("Request is not in queue.");
  }
  items_.erase(it);
}

void FcfsRequestQueue::remove_requests(
    const std::vector<RequestPtr>& requests) {
  std::deque<RequestPtr> kept;
  for (const auto& req : items_) {
    bool doomed = false;
    for (const auto& r : requests) {
      if (r == req) {
        doomed = true;
        break;
      }
    }
    if (!doomed) kept.push_back(req);
  }
  items_ = std::move(kept);
}

std::vector<RequestPtr> FcfsRequestQueue::list() const {
  return std::vector<RequestPtr>(items_.begin(), items_.end());
}

// --- PriorityRequestQueue ---

bool PriorityRequestQueue::EntryGreater::operator()(const Entry& a,
                                                    const Entry& b) const {
  return entry_less(b.priority, b.arrival_time, b.rid, a.priority,
                    a.arrival_time, a.rid);
}

bool PriorityRequestQueue::EntryLess::operator()(const Entry& a,
                                                 const Entry& b) const {
  return entry_less(a.priority, a.arrival_time, a.rid, b.priority,
                    b.arrival_time, b.rid);
}

void PriorityRequestQueue::add_request(const RequestPtr& request) {
  heap_.push_back(
      Entry{request->priority, request->arrival_time, request->rid, request});
  std::push_heap(heap_.begin(), heap_.end(), EntryGreater{});
}

RequestPtr PriorityRequestQueue::pop_request() {
  if (heap_.empty()) throw std::out_of_range("pop from empty heap.");
  std::pop_heap(heap_.begin(), heap_.end(), EntryGreater{});
  RequestPtr req = std::move(heap_.back().request);
  heap_.pop_back();
  return req;
}

RequestPtr PriorityRequestQueue::peek_request() const {
  if (heap_.empty()) throw std::out_of_range("peek from an empty queue.");
  return heap_.front().request;
}

void PriorityRequestQueue::prepend_request(const RequestPtr& request) {
  add_request(request);
}

void PriorityRequestQueue::prepend_requests(
    const std::vector<RequestPtr>& requests) {
  for (const auto& request : requests) add_request(request);
}

void PriorityRequestQueue::remove_request(const RequestPtr& request) {
  for (auto it = heap_.begin(); it != heap_.end(); ++it) {
    if (it->request == request) {
      heap_.erase(it);
      std::make_heap(heap_.begin(), heap_.end(), EntryGreater{});
      return;
    }
  }
  throw std::invalid_argument("Request is not in queue.");
}

void PriorityRequestQueue::remove_requests(
    const std::vector<RequestPtr>& requests) {
  heap_.erase(
      std::remove_if(heap_.begin(), heap_.end(),
                     [&requests](const Entry& entry) {
                       for (const auto& r : requests) {
                         if (r == entry.request) return true;
                       }
                       return false;
                     }),
      heap_.end());
  std::make_heap(heap_.begin(), heap_.end(), EntryGreater{});
}

std::vector<RequestPtr> PriorityRequestQueue::list() const {
  std::vector<Entry> sorted = heap_;
  std::sort(sorted.begin(), sorted.end(), EntryLess{});
  std::vector<RequestPtr> out;
  out.reserve(sorted.size());
  for (auto& entry : sorted) out.push_back(std::move(entry.request));
  return out;
}

// --- Factory ---

std::unique_ptr<RequestQueue> create_request_queue(SchedulingPolicy policy) {
  if (policy == SchedulingPolicy::kPriority) {
    return std::make_unique<PriorityRequestQueue>();
  }
  if (policy == SchedulingPolicy::kFcfs) {
    return std::make_unique<FcfsRequestQueue>();
  }
  throw std::invalid_argument("Unknown scheduling policy.");
}

}  // namespace srl::engine
