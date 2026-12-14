// Evaluate a prebound decode graph. Python owns graph selection and interpolation policy.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

// Match the summation order of Python's `sum` on the finite floating point terms
// in `distance` and `ReplaySchedule.evaluate`. CPython 3.12 added compensation.
struct Sum {
  double high = 0.0;
  double low = 0.0;

  void add(double term) {
    const double next = high + term;
#if PY_VERSION_HEX >= 0x030C0000
    low += std::abs(high) >= std::abs(term) ? (high - next) + term : (term - next) + high;
#endif
    high = next;
  }

  double value() const { return high + low; }
};

using Coordinate = std::vector<std::optional<double>>;
using Surface = std::pair<Coordinate, std::vector<Coordinate>>;
using Neighbors = std::vector<std::pair<double, size_t>>;
using Paths = std::vector<std::pair<size_t, double>>;
using Stencil = std::vector<std::pair<size_t, double>>;
using Instruction = std::tuple<Paths, size_t, std::vector<double>, double, double>;

double distance(const Coordinate& query, const Coordinate& point) {
  if (query.size() != point.size()) throw std::invalid_argument("Mismatched replay coordinates.");
  Sum total;
  for (size_t i = 0; i < query.size(); ++i) {
    if (!query[i] || !point[i]) continue;
    double ratio = std::max(1.0, *query[i]) / std::max(1.0, *point[i]);
    total.add(std::abs(std::log2(ratio)));
  }
  return total.value();
}

double arrival(const Paths& paths, const std::vector<double>& clock) {
  double value = 0.0;
  for (const auto& [source, shift] : paths) value = std::max(value, clock.at(source) + shift);
  return value;
}

struct ReplayPlan {
  std::vector<Instruction> instructions;
  std::vector<Paths> exits;
  std::vector<Surface> surfaces;

  // Include the next point beyond the cutoff so Python can detect boundary ties.
  std::vector<Neighbors> nearest(const Coordinate& context, size_t count) const {
    std::vector<Neighbors> result;
    result.reserve(surfaces.size());
    for (const auto& [scale, points] : surfaces) {
      Coordinate query = context;
      query.insert(query.end(), scale.begin(), scale.end());
      auto& order = result.emplace_back();
      order.reserve(points.size());
      for (size_t i = 0; i < points.size(); ++i) order.emplace_back(distance(query, points[i]), i);
      const size_t n = std::min(count, order.size());
      std::partial_sort(order.begin(), order.begin() + n, order.end());
      order.resize(n);
    }
    return result;
  }

  std::vector<double> evaluate(const std::vector<Stencil>& stencils) const {
    std::vector<double> clock{0.0};
    clock.reserve(instructions.size() + 1);
    for (const auto& [paths, index, prices, factor, submitted] : instructions) {
      Sum price;
      for (const auto& [j, weight] : stencils.at(index)) price.add(prices.at(j) * weight);
      clock.push_back(std::max(submitted, arrival(paths, clock) + price.value() * factor));
    }
    std::vector<double> times;
    times.reserve(exits.size());
    for (const auto& paths : exits) times.push_back(arrival(paths, clock) / 1000.0);
    return times;
  }
};

}  // namespace

void bind_replay(py::module_& m) {
  py::class_<ReplayPlan>(m, "_ReplayPlan")
      .def(py::init<std::vector<Instruction>, std::vector<Paths>, std::vector<Surface>>())
      .def("nearest", &ReplayPlan::nearest)
      .def("evaluate", &ReplayPlan::evaluate);
}
