#include "benchmarks/support/xva_savine_adapter.hpp"

#include "execution/aggregator.hpp"
#include "rates/xva/csa.hpp"
#include "rates/xva/default_weights.hpp"
#include "rates/xva/xva_valuation.hpp"

#ifdef RATES_AAD_ENABLE_SAVINE_AAD
#include "gaussians.h"
#include "mcBase.h"
#include "sobol.hpp"
#endif

namespace xva_bench {

#ifdef RATES_AAD_ENABLE_SAVINE_AAD
inline double savine_scalar_value(double value) { return value; }
inline double savine_scalar_value(const Number& value) { return value.value(); }

bool savine_xva_supports_config(const rates::XvaConfig& xva_config) {
  for (std::size_t i = 0; i < xva_config.csa_by_netting_set.size(); ++i) {
    if (rates::csa_terms_for_netting_set(
            xva_config, i, xva_config.csa_by_netting_set.size())
            .mode !=
        rates::CollateralizationMode::Uncollateralized) {
      return false;
    }
  }
  return true;
}

std::size_t savine_workload_netting_set_id(
    const rates::CompiledRatesWorkload& workload) {
  if (!workload.products.empty()) {
    return workload.products.front().netting_set_id;
  }
  if (!workload.cashflows.empty()) {
    return workload.cashflows.front().netting_set_id;
  }
  if (!workload.exercises.empty()) {
    return workload.exercises.front().netting_set_id;
  }
  return 0;
}

std::size_t savine_netting_set_count(const MixedXvaBook& book) {
  std::size_t max_id = 0;
  const auto scan = [&max_id](const std::vector<rates::CompiledRatesWorkload>& workloads) {
    for (const rates::CompiledRatesWorkload& workload : workloads) {
      max_id = std::max(max_id, savine_workload_netting_set_id(workload));
    }
  };
  scan(book.swaps);
  scan(book.swaptions);
  scan(book.bermudans);
  return max_id + 1;
}

class SavineThreadPoolScope final {
 public:
  explicit SavineThreadPoolScope(std::size_t requested_threads) {
    ThreadPool* pool = ThreadPool::getInstance();
    pool->stop();
    const std::size_t worker_count =
        requested_threads == 0 ? 0 : requested_threads - 1;
    pool->start(worker_count);
  }

  ~SavineThreadPoolScope() {
    ThreadPool::getInstance()->stop();
  }

  SavineThreadPoolScope(const SavineThreadPoolScope&) = delete;
  SavineThreadPoolScope& operator=(const SavineThreadPoolScope&) = delete;
};

std::vector<double> savine_union_timeline(const MixedXvaBook& book) {
  std::vector<double> timeline;
  const auto append = [&timeline](const rates::CompiledRatesWorkload& workload) {
    timeline.insert(timeline.end(), workload.grid.times.begin(),
                    workload.grid.times.end());
  };
  for (const rates::CompiledRatesWorkload& workload : book.swaps) {
    append(workload);
  }
  for (const rates::CompiledRatesWorkload& workload : book.swaptions) {
    append(workload);
  }
  for (const rates::CompiledRatesWorkload& workload : book.bermudans) {
    append(workload);
  }
  std::sort(timeline.begin(), timeline.end());
  timeline.erase(std::unique(timeline.begin(), timeline.end(),
                             [](double lhs, double rhs) {
                               return std::fabs(lhs - rhs) <= 1.0e-12;
                             }),
                 timeline.end());
  return timeline;
}

std::size_t savine_timeline_index(const std::vector<double>& timeline,
                                  double t) {
  const auto it = std::lower_bound(timeline.begin(), timeline.end(), t - 1.0e-12);
  if (it == timeline.end() || std::fabs(*it - t) > 1.0e-10) {
    throw std::invalid_argument("Savine product timeline missing event");
  }
  return static_cast<std::size_t>(it - timeline.begin());
}

template <class T>
class SavineHullWhiteRatesModel final : public Model<T> {
 public:
  explicit SavineHullWhiteRatesModel(const MixedXvaBook& book)
      : curve_(book.curve),
        model_(book.model),
        zero_rates_(book.curve.zero_rates.begin(), book.curve.zero_rates.end()),
        parameter_ptrs_(book.curve.zero_rates.size()),
        parameter_labels_(book.curve.zero_rates.size()) {
    set_parameter_ptrs();
    for (std::size_t i = 0; i < parameter_labels_.size(); ++i) {
      parameter_labels_[i] = "zero_" + std::to_string(i);
    }
  }

  void allocate(const vector<Time>& product_timeline,
                const vector<SampleDef>& defline) override {
    timeline_ = product_timeline;
    sparse_path_ = rates::make_sparse_path_data(
        curve_, model_, curve_.zero_rates.size(), timeline_);
    timeline_path_indices_.resize(timeline_.size());
    for (std::size_t event = 0; event < timeline_.size(); ++event) {
      timeline_path_indices_[event] =
          rates::sparse_path_time_index(sparse_path_.grid, timeline_[event]);
    }
    (void)defline;
  }

  void init(const vector<Time>& product_timeline,
            const vector<SampleDef>& defline) override {
    allocate(product_timeline, defline);
  }

  size_t simDim() const override {
    return sparse_path_.grid.sobol_dimension();
  }

  void generatePath(const vector<double>& gauss_vec,
                    Scenario<T>& path) const override {
    const auto log_discount_point = [this](std::size_t point) {
      const rates::SparsePathPointData& p = sparse_path_.points[point];
      T zero_rate = zero_rates_[p.left];
      if (p.left != p.right) {
        zero_rate = p.w_left * zero_rates_[p.left] +
                    p.w_right * zero_rates_[p.right];
      }
      return -sparse_path_.grid.times[point] * zero_rate;
    };

    double factor = 0.0;
    T log_df(0.0);
    T previous_log_d0(0.0);
    std::size_t timeline_cursor = 0;
    for (std::size_t interval = 0; interval < sparse_path_.intervals.size();
         ++interval) {
      const rates::SparsePathIntervalData& step = sparse_path_.intervals[interval];
      const double z1 = gauss_vec[2 * interval];
      const double z2 = gauss_vec[2 * interval + 1];
      const double eta = step.eta_z1 * z1;
      const double integral_x =
          step.beta * factor + step.integral_z1 * z1 + step.integral_z2 * z2;
      factor = step.phi * factor + eta;

      const T next_log_d0 = log_discount_point(interval + 1);
      log_df = log_df + next_log_d0 - previous_log_d0 - integral_x;
      while (timeline_cursor < timeline_path_indices_.size() &&
             timeline_path_indices_[timeline_cursor] == interval + 1) {
        path[timeline_cursor].discounts.front() = exp(log_df);
        ++timeline_cursor;
      }
      previous_log_d0 = next_log_d0;
    }
  }

  unique_ptr<Model<T>> clone() const override {
    auto cloned = make_unique<SavineHullWhiteRatesModel<T>>(*this);
    cloned->set_parameter_ptrs();
    return cloned;
  }

  const vector<T*>& parameters() override { return parameter_ptrs_; }

  const vector<string>& parameterLabels() const override {
    return parameter_labels_;
  }

 private:
  void set_parameter_ptrs() {
    for (std::size_t i = 0; i < zero_rates_.size(); ++i) {
      parameter_ptrs_[i] = &zero_rates_[i];
    }
  }

  rates::CurveDefinition curve_;
  rates::ShortRateModel model_;
  rates::SparsePathData sparse_path_;
  std::vector<T> zero_rates_;
  std::vector<T*> parameter_ptrs_;
  std::vector<string> parameter_labels_;
  std::vector<Time> timeline_;
  std::vector<std::uint32_t> timeline_path_indices_;
};

template <class T>
class SavineMixedXvaProduct final : public Product<T> {
 public:
  SavineMixedXvaProduct(const MixedXvaBook& book,
                        const rates::XvaConfig& xva_config)
      : book_(book),
        xva_config_(xva_config),
        default_weights_(rates::make_xva_default_weights(xva_config)),
        timeline_(savine_union_timeline(book)),
        labels_(1 + 2 * xva_config.exposure_times.size()),
        netting_sets_(savine_netting_set_count(book)) {
    defline_.resize(timeline_.size());
    for (SampleDef& sample : defline_) {
      sample.numeraire = false;
      sample.discountMats.push_back(0.0);
    }
    labels_[0] = "bva_path_objective";
    for (std::size_t i = 0; i < xva_config_.exposure_times.size(); ++i) {
      labels_[1 + i] = "epe_" + std::to_string(i);
      labels_[1 + xva_config_.exposure_times.size() + i] =
          "ene_" + std::to_string(i);
    }
    build_event_maps();
  }

  const vector<Time>& timeline() const override { return timeline_; }
  const vector<SampleDef>& defline() const override { return defline_; }
  const vector<string>& payoffLabels() const override { return labels_; }

  unique_ptr<Product<T>> clone() const override {
    return make_unique<SavineMixedXvaProduct<T>>(*this);
  }

  void payoffs(const Scenario<T>& path, vector<T>& payoffs) const override {
    const std::size_t exposures = xva_config_.exposure_times.size();
    std::fill(payoffs.begin(), payoffs.end(), T(0.0));
    const double lgd_c = 1.0 - xva_config_.counterparty.recovery;
    const double lgd_o = 1.0 - xva_config_.own.recovery;
    thread_local std::vector<T> net_values;
    if (net_values.size() != netting_sets_) {
      net_values.assign(netting_sets_, T(0.0));
    }
    for (std::size_t exposure = 0; exposure < exposures; ++exposure) {
      std::fill(net_values.begin(), net_values.end(), T(0.0));
      for (std::size_t trade = 0; trade < book_.swaps.size(); ++trade) {
        net_values[swap_netting_set_ids_[trade]] =
            net_values[swap_netting_set_ids_[trade]] +
            swap_future_mtm(book_.swaps[trade], swap_event_maps_[trade],
                            swap_exposure_events_[trade][exposure], path);
      }
      for (std::size_t trade = 0; trade < book_.swaptions.size(); ++trade) {
        net_values[swaption_netting_set_ids_[trade]] =
            net_values[swaption_netting_set_ids_[trade]] +
            european_future_mtm(book_.swaptions[trade],
                                swaption_event_maps_[trade],
                                swaption_exposure_events_[trade][exposure],
                                path);
      }
      for (std::size_t trade = 0; trade < book_.bermudans.size(); ++trade) {
        net_values[bermudan_netting_set_ids_[trade]] =
            net_values[bermudan_netting_set_ids_[trade]] +
            bermudan_future_mtm(book_.bermudans[trade],
                                book_.bermudan_policies[trade],
                                bermudan_event_maps_[trade],
                                bermudan_exposure_events_[trade][exposure],
                                path);
      }
      for (T& net : net_values) {
        const double net_value = savine_scalar_value(net);
        if (net_value > 0.0) {
          payoffs[1 + exposure] = payoffs[1 + exposure] + net;
          payoffs[0] = payoffs[0] +
                       lgd_c * default_weights_.cva_default_weights[exposure] *
                           net;
        } else if (net_value < 0.0) {
          payoffs[1 + exposures + exposure] =
              payoffs[1 + exposures + exposure] - net;
          payoffs[0] = payoffs[0] +
                       lgd_o * default_weights_.dva_default_weights[exposure] *
                           net;
        }
      }
    }
  }

 private:
  using EventMap = std::vector<std::size_t>;

  void build_event_maps() {
    const auto build = [this](const rates::CompiledRatesWorkload& workload) {
      EventMap map;
      map.reserve(workload.grid.times.size());
      for (double t : workload.grid.times) {
        map.push_back(savine_timeline_index(timeline_, t));
      }
      return map;
    };
    for (const rates::CompiledRatesWorkload& workload : book_.swaps) {
      swap_event_maps_.push_back(build(workload));
      swap_netting_set_ids_.push_back(savine_workload_netting_set_id(workload));
      swap_exposure_events_.push_back(
          xva_bench::exposure_event_indices(workload, xva_config_.exposure_times));
    }
    for (const rates::CompiledRatesWorkload& workload : book_.swaptions) {
      swaption_event_maps_.push_back(build(workload));
      swaption_netting_set_ids_.push_back(
          savine_workload_netting_set_id(workload));
      swaption_exposure_events_.push_back(
          xva_bench::exposure_event_indices(workload, xva_config_.exposure_times));
    }
    for (const rates::CompiledRatesWorkload& workload : book_.bermudans) {
      bermudan_event_maps_.push_back(build(workload));
      bermudan_netting_set_ids_.push_back(
          savine_workload_netting_set_id(workload));
      bermudan_exposure_events_.push_back(
          xva_bench::exposure_event_indices(workload, xva_config_.exposure_times));
    }
  }

  T event_df(const EventMap& event_map,
             std::size_t event,
             const Scenario<T>& path) const {
    return path[event_map[event]].discounts.front();
  }

  T swap_future_mtm(const rates::CompiledRatesWorkload& workload,
                    const EventMap& event_map,
                    std::uint32_t exposure_event,
                    const Scenario<T>& path) const {
    const std::uint32_t exposure_step =
        workload.grid.step_index[exposure_event];
    const rates::ProductDefinition& product = workload.products.front();
    if (exposure_step >= product.maturity_step) {
      return T(0.0);
    }
    T mtm = product.value_offset * event_df(event_map, exposure_event, path);
    for (const rates::CashflowEvent& cashflow : workload.cashflows) {
      if (cashflow.event_step > exposure_step) {
        mtm = mtm + cashflow.amount *
                        event_df(event_map, cashflow.event_index, path);
      }
    }
    return mtm;
  }

  T european_future_mtm(const rates::CompiledRatesWorkload& workload,
                        const EventMap& event_map,
                        std::uint32_t exposure_event,
                        const Scenario<T>& path) const {
    const rates::ExerciseEvent& exercise = workload.exercises.front();
    if (workload.grid.step_index[exposure_event] >= exercise.event_step) {
      return T(0.0);
    }
    T intrinsic(0.0);
    const std::size_t begin = exercise.first_underlying_cashflow;
    const std::size_t end = begin + exercise.underlying_cashflow_count;
    for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
      const rates::CashflowEvent& event = workload.cashflows[cashflow];
      intrinsic = intrinsic + event.amount *
                                  event_df(event_map, event.event_index, path);
    }
    return savine_scalar_value(intrinsic) > 0.0 ? intrinsic : T(0.0);
  }

  T bermudan_future_mtm(const rates::CompiledRatesWorkload& workload,
                        const rates::FrozenExercisePolicy& policy,
                        const EventMap& event_map,
                        std::uint32_t exposure_event,
                        const Scenario<T>& path) const {
    const std::uint32_t exposure_step =
        workload.grid.step_index[exposure_event];
    for (std::size_t exercise_index = 0;
         exercise_index < workload.exercises.size(); ++exercise_index) {
      const rates::ExerciseEvent& exercise = workload.exercises[exercise_index];
      if (exercise.event_step <= exposure_step) {
        continue;
      }
      T intrinsic(0.0);
      const std::size_t begin = exercise.first_underlying_cashflow;
      const std::size_t end = begin + exercise.underlying_cashflow_count;
      for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
        const rates::CashflowEvent& event = workload.cashflows[cashflow];
        intrinsic = intrinsic + event.amount *
                                    event_df(event_map, event.event_index, path);
      }
      const double continuation =
          rates::continuation_value(policy, exercise_index,
                                    savine_scalar_value(intrinsic));
      if (savine_scalar_value(intrinsic) > 0.0 &&
          savine_scalar_value(intrinsic) > continuation) {
        return intrinsic;
      }
    }
    return T(0.0);
  }

  const MixedXvaBook& book_;
  rates::XvaConfig xva_config_;
  rates::XvaDefaultWeights default_weights_;
  vector<Time> timeline_;
  vector<SampleDef> defline_;
  vector<string> labels_;
  std::size_t netting_sets_ = 1;
  std::vector<EventMap> swap_event_maps_;
  std::vector<EventMap> swaption_event_maps_;
  std::vector<EventMap> bermudan_event_maps_;
  std::vector<std::size_t> swap_netting_set_ids_;
  std::vector<std::size_t> swaption_netting_set_ids_;
  std::vector<std::size_t> bermudan_netting_set_ids_;
  std::vector<std::vector<std::uint32_t>> swap_exposure_events_;
  std::vector<std::vector<std::uint32_t>> swaption_exposure_events_;
  std::vector<std::vector<std::uint32_t>> bermudan_exposure_events_;
};

template <class T>
class SavineOptimizedMixedXvaProduct final : public Product<T> {
 public:
  SavineOptimizedMixedXvaProduct(const MixedXvaBook& book,
                                 const rates::XvaConfig& xva_config)
      : book_(book),
        xva_config_(xva_config),
        default_weights_(rates::make_xva_default_weights(xva_config)),
        timeline_(savine_union_timeline(book)),
        labels_(1 + 2 * xva_config.exposure_times.size()),
        exposures_(xva_config.exposure_times.size()),
        netting_sets_(netting_set_count(book)),
        net_values_(netting_sets_ * exposures_, T(0.0)) {
    defline_.resize(timeline_.size());
    for (SampleDef& sample : defline_) {
      sample.numeraire = false;
      sample.discountMats.push_back(0.0);
    }
    labels_[0] = "bva_path_objective";
    for (std::size_t i = 0; i < xva_config_.exposure_times.size(); ++i) {
      labels_[1 + i] = "epe_" + std::to_string(i);
      labels_[1 + xva_config_.exposure_times.size() + i] =
          "ene_" + std::to_string(i);
    }
    build_schedules();
    swap_running_.assign(swaps_.size(), T(0.0));
    swap_cursor_.assign(swaps_.size(), 0);
  }

  const vector<Time>& timeline() const override { return timeline_; }
  const vector<SampleDef>& defline() const override { return defline_; }
  const vector<string>& payoffLabels() const override { return labels_; }

  unique_ptr<Product<T>> clone() const override {
    return make_unique<SavineOptimizedMixedXvaProduct<T>>(*this);
  }

  void payoffs(const Scenario<T>& path, vector<T>& payoffs) const override {
    std::fill(payoffs.begin(), payoffs.end(), T(0.0));
    std::fill(net_values_.begin(), net_values_.end(), T(0.0));

    add_swap_profiles(path);
    add_european_profiles(path);
    add_bermudan_profiles(path);

    const double lgd_c = 1.0 - xva_config_.counterparty.recovery;
    const double lgd_o = 1.0 - xva_config_.own.recovery;
    for (std::size_t exposure = 0; exposure < exposures_; ++exposure) {
      for (std::size_t netting_set = 0; netting_set < netting_sets_;
           ++netting_set) {
        T net = net_value(netting_set, exposure);
        const double scalar_net = savine_scalar_value(net);
        if (scalar_net > 0.0) {
          payoffs[1 + exposure] = payoffs[1 + exposure] + net;
          payoffs[0] =
              payoffs[0] +
              lgd_c * default_weights_.cva_default_weights[exposure] * net;
        } else if (scalar_net < 0.0) {
          payoffs[1 + exposures_ + exposure] =
              payoffs[1 + exposures_ + exposure] - net;
          payoffs[0] =
              payoffs[0] +
              lgd_o * default_weights_.dva_default_weights[exposure] * net;
        }
      }
    }
  }

 private:
  struct CashflowRef {
    std::uint32_t event_step = 0;
    std::size_t timeline_event = 0;
    double amount = 0.0;
  };

  struct SwapSchedule {
    std::uint32_t netting_set_id = 0;
    std::vector<std::uint32_t> exposure_steps;
    std::vector<std::size_t> exposure_timeline_events;
    std::vector<CashflowRef> cashflows_desc;
    std::uint32_t maturity_step = 0;
    double value_offset = 0.0;
  };

  struct EuropeanSchedule {
    std::uint32_t netting_set_id = 0;
    std::vector<std::uint32_t> exposure_steps;
    std::uint32_t exercise_step = 0;
    std::uint32_t first_live_exposure_count = 0;
    std::vector<CashflowRef> underlying_cashflows;
  };

  struct BermudanExerciseSchedule {
    std::uint32_t exercise_step = 0;
    std::uint32_t exercise_index = 0;
    std::vector<CashflowRef> underlying_cashflows;
  };

  struct BermudanSchedule {
    std::uint32_t netting_set_id = 0;
    std::vector<std::uint32_t> exposure_steps;
    std::vector<std::uint32_t> first_future_exercise_by_exposure;
    const rates::FrozenExercisePolicy* policy = nullptr;
    std::vector<BermudanExerciseSchedule> exercises;
  };

  static std::uint32_t workload_netting_set_id(
      const rates::CompiledRatesWorkload& workload) {
    return workload.products.empty() ? 0 : workload.products.front().netting_set_id;
  }

  static std::size_t netting_set_count(const MixedXvaBook& book) {
    std::uint32_t max_id = 0;
    const auto scan = [&max_id](const std::vector<rates::CompiledRatesWorkload>& workloads) {
      for (const rates::CompiledRatesWorkload& workload : workloads) {
        max_id = std::max(max_id, workload_netting_set_id(workload));
      }
    };
    scan(book.swaps);
    scan(book.swaptions);
    scan(book.bermudans);
    return static_cast<std::size_t>(max_id) + 1;
  }

  T& net_value(std::size_t netting_set, std::size_t exposure) const {
    return net_values_[netting_set * exposures_ + exposure];
  }

  void build_schedules() {
    for (const rates::CompiledRatesWorkload& workload : book_.swaps) {
      swaps_.push_back(make_swap_schedule(workload));
    }
    for (const rates::CompiledRatesWorkload& workload : book_.swaptions) {
      europeans_.push_back(make_european_schedule(workload));
    }
    for (std::size_t i = 0; i < book_.bermudans.size(); ++i) {
      bermudans_.push_back(
          make_bermudan_schedule(book_.bermudans[i],
                                 book_.bermudan_policies[i]));
    }
  }

  std::size_t timeline_event(const rates::CompiledRatesWorkload& workload,
                             std::uint32_t event_index) const {
    return savine_timeline_index(timeline_, workload.grid.times[event_index]);
  }

  std::vector<std::uint32_t> exposure_steps(
      const rates::CompiledRatesWorkload& workload) const {
    const std::vector<std::uint32_t> exposure_events =
        xva_bench::exposure_event_indices(workload, xva_config_.exposure_times);
    std::vector<std::uint32_t> steps;
    steps.reserve(exposure_events.size());
    for (std::uint32_t event : exposure_events) {
      steps.push_back(workload.grid.step_index[event]);
    }
    return steps;
  }

  SwapSchedule make_swap_schedule(
      const rates::CompiledRatesWorkload& workload) const {
    SwapSchedule schedule;
    schedule.netting_set_id = workload_netting_set_id(workload);
    const std::vector<std::uint32_t> exposure_events =
        xva_bench::exposure_event_indices(workload, xva_config_.exposure_times);
    schedule.exposure_steps.reserve(exposure_events.size());
    schedule.exposure_timeline_events.reserve(exposure_events.size());
    for (std::uint32_t event : exposure_events) {
      schedule.exposure_steps.push_back(workload.grid.step_index[event]);
      schedule.exposure_timeline_events.push_back(timeline_event(workload, event));
    }
    const rates::ProductDefinition& product = workload.products.front();
    schedule.maturity_step = product.maturity_step;
    schedule.value_offset = product.value_offset;
    schedule.cashflows_desc.reserve(workload.cashflows.size());
    for (const rates::CashflowEvent& cashflow : workload.cashflows) {
      schedule.cashflows_desc.push_back(CashflowRef{
          cashflow.event_step, timeline_event(workload, cashflow.event_index),
          cashflow.amount});
    }
    std::sort(schedule.cashflows_desc.begin(), schedule.cashflows_desc.end(),
              [](const CashflowRef& lhs, const CashflowRef& rhs) {
                return lhs.event_step > rhs.event_step;
              });
    return schedule;
  }

  EuropeanSchedule make_european_schedule(
      const rates::CompiledRatesWorkload& workload) const {
    EuropeanSchedule schedule;
    schedule.netting_set_id = workload_netting_set_id(workload);
    schedule.exposure_steps = exposure_steps(workload);
    const rates::ExerciseEvent& exercise = workload.exercises.front();
    schedule.exercise_step = exercise.event_step;
    const auto first_expired = std::lower_bound(
        schedule.exposure_steps.begin(), schedule.exposure_steps.end(),
        schedule.exercise_step);
    schedule.first_live_exposure_count =
        static_cast<std::uint32_t>(first_expired - schedule.exposure_steps.begin());
    schedule.underlying_cashflows.reserve(exercise.underlying_cashflow_count);
    const std::size_t begin = exercise.first_underlying_cashflow;
    const std::size_t end = begin + exercise.underlying_cashflow_count;
    for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
      const rates::CashflowEvent& event = workload.cashflows[cashflow];
      schedule.underlying_cashflows.push_back(CashflowRef{
          event.event_step, timeline_event(workload, event.event_index),
          event.amount});
    }
    return schedule;
  }

  BermudanSchedule make_bermudan_schedule(
      const rates::CompiledRatesWorkload& workload,
      const rates::FrozenExercisePolicy& policy) const {
    BermudanSchedule schedule;
    schedule.netting_set_id = workload_netting_set_id(workload);
    schedule.exposure_steps = exposure_steps(workload);
    schedule.policy = &policy;
    schedule.exercises.reserve(workload.exercises.size());
    for (std::size_t exercise_index = 0;
         exercise_index < workload.exercises.size(); ++exercise_index) {
      const rates::ExerciseEvent& exercise = workload.exercises[exercise_index];
      BermudanExerciseSchedule exercise_schedule;
      exercise_schedule.exercise_step = exercise.event_step;
      exercise_schedule.exercise_index =
          static_cast<std::uint32_t>(exercise_index);
      exercise_schedule.underlying_cashflows.reserve(
          exercise.underlying_cashflow_count);
      const std::size_t begin = exercise.first_underlying_cashflow;
      const std::size_t end = begin + exercise.underlying_cashflow_count;
      for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
        const rates::CashflowEvent& event = workload.cashflows[cashflow];
        exercise_schedule.underlying_cashflows.push_back(CashflowRef{
            event.event_step, timeline_event(workload, event.event_index),
            event.amount});
      }
      schedule.exercises.push_back(std::move(exercise_schedule));
    }
    schedule.first_future_exercise_by_exposure.reserve(
        schedule.exposure_steps.size());
    for (std::uint32_t exposure_step : schedule.exposure_steps) {
      const auto it = std::upper_bound(
          schedule.exercises.begin(), schedule.exercises.end(), exposure_step,
          [](std::uint32_t step, const BermudanExerciseSchedule& exercise) {
            return step < exercise.exercise_step;
          });
      schedule.first_future_exercise_by_exposure.push_back(
          static_cast<std::uint32_t>(it - schedule.exercises.begin()));
    }
    return schedule;
  }

  T event_df(std::size_t timeline_event, const Scenario<T>& path) const {
    return path[timeline_event].discounts.front();
  }

  void add_swap_profiles(const Scenario<T>& path) const {
    std::fill(swap_running_.begin(), swap_running_.end(), T(0.0));
    std::fill(swap_cursor_.begin(), swap_cursor_.end(), 0);
    for (std::size_t exposure = exposures_;
         exposure > 0; --exposure) {
      const std::size_t exposure_index = exposure - 1;
      for (std::size_t trade = 0; trade < swaps_.size(); ++trade) {
        const SwapSchedule& schedule = swaps_[trade];
        const std::uint32_t exposure_step =
            schedule.exposure_steps[exposure_index];
        std::size_t& cursor = swap_cursor_[trade];
        while (cursor < schedule.cashflows_desc.size() &&
               schedule.cashflows_desc[cursor].event_step > exposure_step) {
          const CashflowRef& cashflow = schedule.cashflows_desc[cursor];
          swap_running_[trade] =
              swap_running_[trade] +
              cashflow.amount * event_df(cashflow.timeline_event, path);
          ++cursor;
        }
        if (exposure_step < schedule.maturity_step) {
          net_value(schedule.netting_set_id, exposure_index) =
              net_value(schedule.netting_set_id, exposure_index) +
              swap_running_[trade] +
              schedule.value_offset *
                  event_df(schedule.exposure_timeline_events[exposure_index],
                           path);
        }
      }
    }
  }

  void add_european_profiles(const Scenario<T>& path) const {
    for (const EuropeanSchedule& schedule : europeans_) {
      add_european_profile(schedule, path);
    }
  }

  void add_european_profile(const EuropeanSchedule& schedule,
                            const Scenario<T>& path) const {
    T intrinsic(0.0);
    for (const CashflowRef& cashflow : schedule.underlying_cashflows) {
      intrinsic = intrinsic +
                  cashflow.amount * event_df(cashflow.timeline_event, path);
    }
    if (savine_scalar_value(intrinsic) <= 0.0) {
      return;
    }
    for (std::size_t exposure = 0;
         exposure < schedule.first_live_exposure_count; ++exposure) {
      net_value(schedule.netting_set_id, exposure) =
          net_value(schedule.netting_set_id, exposure) + intrinsic;
    }
  }

  void add_bermudan_profiles(const Scenario<T>& path) const {
    for (const BermudanSchedule& schedule : bermudans_) {
      add_bermudan_profile(schedule, path);
    }
  }

  void add_bermudan_profile(const BermudanSchedule& schedule,
                            const Scenario<T>& path) const {
    bermudan_intrinsics_.assign(schedule.exercises.size(), T(0.0));
    for (std::size_t exercise_index = 0;
         exercise_index < schedule.exercises.size(); ++exercise_index) {
      const BermudanExerciseSchedule& exercise =
          schedule.exercises[exercise_index];
      T intrinsic(0.0);
      for (const CashflowRef& cashflow : exercise.underlying_cashflows) {
        intrinsic = intrinsic +
                    cashflow.amount * event_df(cashflow.timeline_event, path);
      }
      bermudan_intrinsics_[exercise_index] = intrinsic;
    }

    for (std::size_t exposure = 0; exposure < exposures_; ++exposure) {
      const std::uint32_t first_future =
          schedule.first_future_exercise_by_exposure[exposure];
      if (first_future >= schedule.exercises.size()) {
        continue;
      }
      for (std::size_t exercise_index = first_future;
           exercise_index < schedule.exercises.size(); ++exercise_index) {
        const T& intrinsic = bermudan_intrinsics_[exercise_index];
        const double intrinsic_value = savine_scalar_value(intrinsic);
        const double continuation = rates::continuation_value(
            *schedule.policy, schedule.exercises[exercise_index].exercise_index,
            intrinsic_value);
        if (intrinsic_value > 0.0 && intrinsic_value > continuation) {
          net_value(schedule.netting_set_id, exposure) =
              net_value(schedule.netting_set_id, exposure) + intrinsic;
          break;
        }
      }
    }
  }

  const MixedXvaBook& book_;
  rates::XvaConfig xva_config_;
  rates::XvaDefaultWeights default_weights_;
  vector<Time> timeline_;
  vector<SampleDef> defline_;
  vector<string> labels_;
  std::size_t exposures_ = 0;
  std::size_t netting_sets_ = 1;
  std::vector<SwapSchedule> swaps_;
  std::vector<EuropeanSchedule> europeans_;
  std::vector<BermudanSchedule> bermudans_;
  mutable std::vector<T> net_values_;
  mutable std::vector<T> swap_running_;
  mutable std::vector<std::size_t> swap_cursor_;
  mutable std::vector<T> bermudan_intrinsics_;
};

XvaRunResult savine_results_to_xva_result(
    const AADSimulResults& results,
    const rates::XvaConfig& xva_config,
    const MixedXvaSpec& spec) {
  const std::size_t exposures = xva_config.exposure_times.size();
  const double inv_paths = 1.0 / static_cast<double>(spec.paths);

  std::vector<double> epe(exposures, 0.0);
  std::vector<double> ene(exposures, 0.0);
  mc::McAccumulator objective_accumulator(spec.active_inputs);

  for (std::size_t path = 0; path < spec.paths; ++path) {
    objective_accumulator.add_value(results.aggregated[path]);
    for (std::size_t exposure = 0; exposure < exposures; ++exposure) {
      epe[exposure] += results.payoffs[path][1 + exposure];
      ene[exposure] += results.payoffs[path][1 + exposures + exposure];
    }
  }
  for (double& value : epe) {
    value *= inv_paths;
  }
  for (double& value : ene) {
    value *= inv_paths;
  }

  XvaRunResult output;
  const mc::McResult objective = objective_accumulator.result();
  output.xva = rates::value_xva_profile(
      xva_config, epe, ene, results.risks);
  output.standard_error = objective.standard_error;
  return output;
}

template <class ProductT>
XvaRunResult run_savine_framework_xva_parallel(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    std::size_t requested_threads) {
  if (!savine_xva_supports_config(xva_config)) {
    throw std::invalid_argument(
        "Savine mcParallelSimulAAD benchmark supports only "
        "uncollateralized CSA terms");
  }
  const std::size_t threads =
      std::max<std::size_t>(mc::resolve_thread_count(requested_threads,
                                                     spec.paths),
                            1);
  SavineThreadPoolScope pool_scope(threads);
  ProductT product(book, xva_config);
  SavineHullWhiteRatesModel<Number> model(book);
  Sobol rng(spec.seed);
  AADSimulResults results =
      mcParallelSimulAAD(product, model, rng, spec.paths);
  return savine_results_to_xva_result(results, xva_config, spec);
}

XvaRunResult run_savine_xva_parallel(const MixedXvaBook& book,
                                     const MixedXvaSpec& spec,
                                     const rates::XvaConfig& xva_config,
                                     std::size_t requested_threads) {
  return run_savine_framework_xva_parallel<SavineMixedXvaProduct<Number>>(
      book, spec, xva_config, requested_threads);
}

XvaRunResult run_savine_optimized_xva_parallel(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    std::size_t requested_threads) {
  // The full-framework comparison deliberately goes through Savine's
  // Product/Model/RNG/ThreadPool/tape orchestration. Reuse the thread-safe
  // reference product here rather than the old mutable scratch adapter.
  return run_savine_framework_xva_parallel<SavineMixedXvaProduct<Number>>(
      book, spec, xva_config, requested_threads);
}
#endif

}  // namespace xva_bench
