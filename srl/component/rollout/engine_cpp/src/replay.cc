// Link one immutable operator order to independent replay prices at evaluation time.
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
// in `distance` and `ReplayPrices.lookup`. CPython 3.12 added compensation.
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
using Edges = std::vector<std::vector<size_t>>;
using Stencil = std::vector<std::pair<size_t, double>>;
using Price = std::pair<double, double>;
using Term = std::tuple<size_t, std::vector<double>, double, double, double>;
using VariablePrice = std::pair<size_t, std::vector<Term>>;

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

struct ReplayPrices {
  std::vector<Price> fixed;
  std::vector<VariablePrice> dynamic;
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

  std::vector<Price> lookup(const std::vector<Stencil>& stencils) const {
    auto quotes = fixed;
    for (const auto& [slot, terms] : dynamic) {
      double service = 0.0, earliest = 0.0;
      for (const auto& [index, samples, factor, first, last] : terms) {
        Sum price;
        for (const auto& [j, weight] : stencils.at(index)) price.add(samples.at(j) * weight);
        const double duration = price.value() * factor;
        service += duration;
        earliest = std::max(last, std::max(earliest, first) + duration);
      }
      quotes.at(slot) = {service, earliest};
    }
    return quotes;
  }
};

struct ReplayPlan {
  Edges parents;
  Edges exits;

  std::vector<double> evaluate(const ReplayPrices& prices, const std::vector<Stencil>& stencils) const {
    auto quotes = prices.lookup(stencils);
    if (quotes.size() != parents.size()) throw std::invalid_argument("Incomplete replay prices.");
    std::vector<double> clock;
    clock.reserve(parents.size());
    auto ready = [&clock](const auto& edges) {
      double value = 0;
      for (size_t i : edges) value = std::max(value, clock.at(i));
      return value;
    };
    for (size_t i = 0; i < parents.size(); ++i) {
      auto [service, earliest] = quotes[i];
      clock.push_back(std::max(earliest, ready(parents[i]) + service));
    }
    std::vector<double> times;
    for (const auto& indices : exits) times.push_back(ready(indices) / 1000.0);
    return times;
  }
};

}  // namespace

void bind_replay(py::module_& m) {
  py::class_<ReplayPrices>(m, "_ReplayPrices")
      .def(py::init<std::vector<Price>, std::vector<VariablePrice>, std::vector<Surface>>())
      .def("nearest", &ReplayPrices::nearest);
  py::class_<ReplayPlan>(m, "_ReplayPlan")
      .def(py::init<Edges, Edges>())
      .def("evaluate", &ReplayPlan::evaluate);
}
