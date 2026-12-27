#pragma once

#include "sim/adaptive.h"
#include <charconv>
#include <cstdlib>
#include <string_view>
#include <variant>

namespace bench_cli {
using namespace std::literals;

struct Metric {
  std::variant<sim::ResponseTime, sim::WaitCount, sim::PairContention,
               sim::LockCount>
      value;

  usize operator()(const sim::Schedule &order,
                   const sim::MutexDistribution &md) const {
    return std::visit([&](auto &metric) { return metric(order, md); }, value);
  }
};

struct Search {
  std::variant<sim::Annealing, sim::Greedy, sim::BeamSearch> value;

  template <class Evaluate>
  auto operator()(const sim::MutexDistribution &initial, Evaluate &&evaluate,
                  sim::SearchOptions options) const {
    return std::visit(
        [&](auto &search) { return search(initial, evaluate, options); },
        value);
  }
};

struct Options {
  std::string_view lock = "spin", metric_name = "time", search_name = "anneal";
  usize seed = 42;
  Metric metric;
  Search search;
  sim::AdaptiveOptions adaptive;

  template <class F> auto with_lock(F &&run) const {
    if (lock == "mutex")
      return run.template operator()<std::mutex>();
    if (lock == "naive")
      return run.template operator()<NaiveSpinlock>();
    if (lock == "exp")
      return run.template operator()<ExponentialBackoffSpinlock>();
    return run.template operator()<RandomBackoffSpinlock>();
  }
};

inline constexpr auto usage =
    "[--lock spin|mutex|naive|exp] [--metric time|waits|pairs|locks] "
    "[--search anneal|greedy|beam] [--seed N] [--budget N] [--max-blocks N] "
    "[--epsilon X] [--min-gain X] [--a N] [--b N] [--tick-ns N]"sv;

inline bool read_number(std::string_view text, usize &out) {
  const auto last = text.data() + text.size();
  const auto [end, error] = std::from_chars(text.data(), last, out);
  return error == std::errc{} && end == last;
}

inline bool read_fraction(const char *text, double &out) {
  char *end;
  out = std::strtod(text, &end);
  return end != text && !*end && 0 <= out && out <= 1;
}

inline bool parse(int argc, char **argv, int first, Options &out) {
  usize a = 1, b = 3;
  auto &config = out.adaptive;
  for (int i = first; i < argc; i += 2) {
    if (i + 1 == argc)
      return false;
    const std::string_view key = argv[i], value = argv[i + 1];
    if (key == "--lock") {
      if (value != "spin" && value != "mutex" && value != "naive" &&
          value != "exp")
        return false;
      out.lock = value;
    } else if (key == "--metric") {
      out.metric_name = value;
    } else if (key == "--search") {
      out.search_name = value;
    } else if (key == "--seed") {
      if (!read_number(value, out.seed))
        return false;
    } else if (key == "--budget") {
      if (!read_number(value, config.search.budget))
        return false;
    } else if (key == "--max-blocks") {
      if (!read_number(value, config.search.max_blocks))
        return false;
    } else if (key == "--a") {
      if (!read_number(value, a))
        return false;
    } else if (key == "--b") {
      if (!read_number(value, b))
        return false;
    } else if (key == "--tick-ns") {
      if (!read_number(value, config.ns_per_tick) || !config.ns_per_tick)
        return false;
    } else if (key == "--epsilon") {
      if (!read_fraction(argv[i + 1], config.tolerance))
        return false;
    } else if (key == "--min-gain") {
      if (!read_fraction(argv[i + 1], config.min_gain))
        return false;
    } else
      return false;
  }
  if (out.metric_name == "time")
    out.metric.value = sim::ResponseTime{a, b};
  else if (out.metric_name == "waits")
    out.metric.value = sim::WaitCount{a, b};
  else if (out.metric_name == "pairs")
    out.metric.value = sim::PairContention{a, b};
  else if (out.metric_name == "locks")
    out.metric.value = sim::LockCount{};
  else
    return false;
  if (out.search_name == "anneal")
    out.search.value = sim::Annealing{};
  else if (out.search_name == "greedy")
    out.search.value = sim::Greedy{};
  else if (out.search_name == "beam")
    out.search.value = sim::BeamSearch{};
  else
    return false;
  return true;
}
}
