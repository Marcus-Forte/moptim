#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "moptim/ExecutionContext.hh"
#include "moptim/ICost.hh"

namespace moptim {

/**
 * @brief Several costs of one problem evaluated together, in one dispatch.
 *
 * Every evaluation of a cost is dispatched through the ExecutionContext, which has a fixed price (a
 * function call inline, a task-arena hand-off when it runs on several threads) that small problems pay many
 * times over: a scan registration with a point-to-plane cost and an IMU factor dispatches twice per
 * evaluation. A FusedCost holds such costs and evaluates them in a single dispatch: each worker works
 * through the partitions of the first cost, then of the second, and so on. Each cost keeps its own
 * partitions, partial sums, scratch and model, so its linear system and cost are bit-identical to its own
 * evaluation's, and the FusedCost adds them in the
 * order the costs were given. Added to an optimizer in place of its parts, it gives the same `x`, the
 * same iterations and the same final cost, bit for bit, with one dispatch per evaluation instead of one
 * per cost.
 *
 * `Costs` are ChunkedCost types (AnalyticalCost, NumericalCost*), all built on the same
 * ExecutionContext and the same parameter space (the same manifold object, or plain
 * dimensions of the same size). The sub-costs stay usable on their own (the FusedCost shares them),
 * but must not be added to the optimizer as well.
 */
template <class T, class... Costs>
class FusedCost final : public ICost<T> {
  static_assert(sizeof...(Costs) >= 1, "a FusedCost needs at least one cost");

 public:
  /// @throws std::invalid_argument if a cost is null, or the costs do not share their execution context
  ///   and parameter space.
  explicit FusedCost(std::shared_ptr<Costs>... costs)
      : ICost<T>(0, 0, spaceOfFirst(costs...), (checkNotNull(costs)->numElements() + ...),
                 std::max({checkNotNull(costs)->activeParamDim()...})),
        costs_(std::move(costs)...),
        context_(std::get<0>(costs_)->context()) {
    std::apply(
        [this](const auto&... cost) {
          const bool same = ((cost->context() == context_ && cost->manifold() == this->manifold() &&
                              cost->paramDim() == this->paramDim() && cost->tangentDim() == this->tangentDim()) &&
                             ...);
          if (!same) {
            throw std::invalid_argument(
                "moptim: the costs of a FusedCost must share their ExecutionContext and parameter space");
          }
        },
        costs_);
    hessian_.resize(this->tangent_dim_, this->tangent_dim_);
    gradient_.resize(this->tangent_dim_);
  }

  T computeCost(const T* x) override {
    evaluate<false>(x, std::index_sequence_for<Costs...>{});
    T total{0};
    std::apply([&](const auto&... cost) { ((total += cost->template reduce<false>(nullptr, nullptr)), ...); }, costs_);
    return total;
  }

  void computeLinearSystem(const T* x, T* JTJ, T* JTb, T& cost) override {
    evaluate<true>(x, std::index_sequence_for<Costs...>{});
    Eigen::Map<MatrixT> hessian(JTJ, this->tangent_dim_, this->tangent_dim_);
    Eigen::Map<VectorT> gradient(JTb, this->tangent_dim_);
    hessian.setZero();
    gradient.setZero();
    cost = T{0};
    const auto add = [&](const auto& part) {
      cost += part.template reduce<true>(hessian_.data(), gradient_.data());
      hessian += hessian_;
      gradient += gradient_;
    };
    std::apply([&](const auto&... part) { (add(*part), ...); }, costs_);
  }

  /// The `I`-th cost.
  template <size_t I>
  const auto& cost() const {
    return std::get<I>(costs_);
  }

  const std::shared_ptr<ExecutionContext>& context() const { return context_; }

 private:
  using MatrixT = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
  using VectorT = Eigen::Matrix<T, Eigen::Dynamic, 1>;
  static constexpr size_t kCount = sizeof...(Costs);

  template <class C>
  static const std::shared_ptr<C>& checkNotNull(const std::shared_ptr<C>& cost) {
    if (!cost) {
      throw std::invalid_argument("moptim: null cost given to a FusedCost");
    }
    return cost;
  }

  template <class First, class... Rest>
  static typename ICost<T>::ParamSpace spaceOfFirst(const std::shared_ptr<First>& first,
                                                    const std::shared_ptr<Rest>&... /*rest*/) {
    checkNotNull(first);
    return {first->paramDim(), first->tangentDim(), first->sharedManifold()};
  }

  /// Runs the partitions of every cost in one dispatch; each cost's reduce() then gives its result.
  template <bool kLinearSystem, size_t... Is>
  void evaluate(const T* x, std::index_sequence<Is...> /*costs*/) {
    const size_t width = std::max({std::get<Is>(costs_)->template chunkedWidth<kLinearSystem>()...});
    const std::array<bool, kCount> active = {std::get<Is>(costs_)->template prepareFused<kLinearSystem>(x, width)...};
    if (!(active[Is] || ...)) {
      return;  // no elements anywhere
    }
    const std::tuple<typename Costs::FusedRef...> refs{std::get<Is>(costs_)->fusedRef()...};
    detail::submit(*context_, width, [refs, active](size_t worker) {
      ((active[Is] ? Costs::template runFused<kLinearSystem>(std::get<Is>(refs), worker) : void()), ...);
    });
  }

  std::tuple<std::shared_ptr<Costs>...> costs_;
  std::shared_ptr<ExecutionContext> context_;
  MatrixT hessian_;  ///< Where each cost writes its linear system before it is added to the total.
  VectorT gradient_;
};

/// Builds a FusedCost from shared costs, deducing their types.
template <class T, class... Costs>
std::shared_ptr<FusedCost<T, Costs...>> makeFusedCost(std::shared_ptr<Costs>... costs) {
  return std::make_shared<FusedCost<T, Costs...>>(std::move(costs)...);
}

}  // namespace moptim
