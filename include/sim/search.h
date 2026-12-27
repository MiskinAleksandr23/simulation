#pragma once

#include "simulation.h"
#include <atomic>
#include <cmath>
#include <iomanip>
#include <optional>
#include <ostream>
#include <print>
#include <random>
#include <stdexcept>

namespace sim {
struct SearchOptions {
  usize budget = 128;
  usize max_blocks = 0;
  unsigned seed = 121345;
};

namespace search_detail {
inline void check_limit(const MutexDistribution &md, usize limit) {
  if (limit && (limit < md.starts.size() || limit > md.n))
    throw std::invalid_argument(
        "block limit must be between initial count and array size");
}

inline bool can_move(const MutexDistribution &md, usize limit) {
  if (limit)
    return limit > 1;
  return md.starts.size() > 1 && md.starts.size() < md.n;
}

template <typename Evaluate>
MutexDistribution anneal_impl(MutexDistribution current, Evaluate &evaluate,
                              unsigned seed, bool count_evaluations,
                              usize steps, std::ostream *trace,
                              bool log_progress, const std::atomic<bool> *stop,
                              usize max_blocks) {
  constexpr usize kLogInterval = 100;
  constexpr double kInitialTemperatureRatio = 0.005;
  constexpr double kFinalTemperatureRatio = 0.01;
  constexpr double kShiftAllProbability = 0.25;
  constexpr double kRelocateProbability = 0.25;

  check_limit(current, max_blocks);
  if (count_evaluations && steps == 0)
    return current;
  if (count_evaluations)
    --steps;
  const bool no_moves =
      count_evaluations
          ? !steps || !can_move(current, max_blocks)
          : steps < 2 || std::max(max_blocks, current.starts.size()) < 2;
  if (!trace && !count_evaluations && no_moves)
    return current;

  auto current_cost = evaluate(current);
  auto best_cost = current_cost;
  auto best = current;
  const char *best_move = "initial";

  double temperature = std::max(1.0, kInitialTemperatureRatio * current_cost);
  usize best_step = 0;
  const char *move_name = "initial";
  const char *result = "initial";
  std::optional<usize> candidate_cost;
  auto write_frame = [&](usize step) {
    if (!trace)
      return;
    auto &out = *trace;
    if (step)
      out << ',';
    out << "{\"step\":" << step << ",\"temperature\":" << std::setprecision(17)
        << temperature << ",\"move\":\"" << move_name << "\",\"result\":\""
        << result << "\",\"cost\":" << current_cost
        << ",\"best_cost\":" << best_cost << ",\"best_step\":" << best_step
        << ",\"candidate_cost\":";
    if (candidate_cost)
      out << *candidate_cost;
    else
      out << "null";
    out << ",\"starts\":[";
    for (usize i = 0; i < current.starts.size(); ++i) {
      if (i)
        out << ',';
      out << current.starts[i];
    }
    out << "]}";
  };
  if (trace)
    *trace << "\"search_seed\":" << seed << ",\"steps\":[";
  write_frame(0);
  if (no_moves) {
    if (trace)
      *trace << ']';
    return current;
  }

  const double cooling =
      std::pow(kFinalTemperatureRatio, 1.0 / std::max<usize>(1, steps - 1));
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> probability(0.0, 1.0);

  auto candidate = current;
  usize skipped = 0;
  auto try_move = [&]() {
    candidate = current;
    auto &starts = candidate.starts;
    const auto count = starts.size();
    const auto radius = std::max<usize>(1, candidate.n / count / 4);
    auto pick_boundary = [&] {
      return std::uniform_int_distribution<usize>(1, count - 1)(rng);
    };
    auto unused_cut = [&] {
      auto cut =
          std::uniform_int_distribution<usize>(1, candidate.n - count)(rng);
      for (usize j = 1; j < count && starts[j] <= cut; ++j)
        ++cut;
      return cut;
    };

    double move = probability(rng) * (max_blocks ? 1.5 : 1.0);
    if (count_evaluations && count == 1)
      move = 1.25;
    else if (count_evaluations && count == candidate.n)
      move = 1.0;
    else if (skipped == 8)
      move = kShiftAllProbability;
    move_name = "local_shift";
    if (move >= 1.25) {
      move_name = "split";
      if (count == max_blocks)
        return;
      const auto cut = unused_cut();
      starts.insert(std::ranges::lower_bound(starts, cut), cut);
    } else if (move >= 1.0) {
      move_name = "merge";
      if (count == 1)
        return;
      starts.erase(starts.begin() + pick_boundary());
    } else if (count == 1) {
      return;
    } else if (move < kShiftAllProbability) {
      move_name = "shift_all";
      const usize shift = std::uniform_int_distribution<usize>(1, radius)(rng);
      const bool move_right = probability(rng) < 0.5;
      for (usize i = 1; i < starts.size(); ++i) {
        if (move_right) {
          const usize limit = candidate.n - (starts.size() - i);
          starts[i] += std::min(shift, limit - starts[i]);
        } else {
          starts[i] -= std::min(shift, starts[i] - i);
        }
      }
    } else if (move < kShiftAllProbability + kRelocateProbability) {
      move_name = "relocate";
      if (starts.size() == candidate.n)
        return;
      const auto i = pick_boundary();
      const auto cut = unused_cut();
      starts.erase(starts.begin() + i);
      starts.insert(std::ranges::lower_bound(starts, cut), cut);
    } else {
      const auto i = pick_boundary();
      const auto original = starts[i];
      const auto limit = i + 1 < starts.size() ? starts[i + 1] : candidate.n;
      const auto left =
          original - std::min(radius, original - starts[i - 1] - 1);
      const auto right = original + std::min(radius, limit - original - 1);
      if (left == right)
        return;

      auto cut = std::uniform_int_distribution<usize>(left, right - 1)(rng);
      if (cut >= original)
        ++cut;
      starts[i] = cut;
    }
    if (starts == current.starts)
      return;

    const auto cost = evaluate(candidate);
    candidate_cost = cost;
    result = "rejected";
    if (cost > current_cost) {
      const double delta = static_cast<double>(cost - current_cost);
      if (probability(rng) >= std::exp(-delta / temperature))
        return;
    }

    result = "accepted";
    std::swap(current, candidate);
    current_cost = cost;
    if (cost < best_cost) {
      best_cost = cost;
      best = current;
      best_move = move_name;
    }
  };

  usize last_log_step = 0;
  for (usize step = 0; step < steps;) {
    if (stop && stop->load(std::memory_order_relaxed))
      break;
    const auto previous_best = best_cost;
    result = "skipped";
    candidate_cost.reset();
    try_move();
    if (count_evaluations && !candidate_cost) {
      ++skipped;
      continue;
    }
    skipped = 0;
    ++step;
    if (best_cost < previous_best)
      best_step = step;
    write_frame(step);
    if (log_progress && best_cost < previous_best &&
        step - last_log_step >= kLogInterval) {
      std::println("anneal step={}/{} best={} move={}", step, steps, best_cost,
                   best_move);
      last_log_step = step;
    }
    temperature *= cooling;
  }
  if (trace)
    *trace << ']';
  return best;
}

struct RankedLayout {
  MutexDistribution layout;
  usize value;
};

template <usize Width, typename Evaluate>
MutexDistribution descent(const MutexDistribution &initial, Evaluate &evaluate,
                          SearchOptions options) {
  check_limit(initial, options.max_blocks);
  if (!options.budget)
    return initial;
  std::vector<RankedLayout> beam;
  beam.reserve(Width + 1);
  beam.push_back({initial, static_cast<usize>(evaluate(initial))});
  --options.budget;
  if (!can_move(initial, options.max_blocks))
    return initial;

  auto step = std::max<usize>(1, initial.n / initial.starts.size() / 2);
  auto candidate = initial;
  std::vector<RankedLayout> next;
  next.reserve(Width + 1);
  while (options.budget) {
    next = beam;
    bool changed = false;
    auto visit = [&] {
      if (!options.budget)
        return;
      for (const auto &entry : next)
        if (entry.layout.starts == candidate.starts)
          return;
      --options.budget;
      const usize score = evaluate(candidate);
      if (next.size() == Width && score >= next.back().value)
        return;
      auto pos =
          std::ranges::upper_bound(next, score, {}, &RankedLayout::value);
      next.insert(pos, {candidate, score});
      if (next.size() > Width)
        next.pop_back();
      changed = true;
    };

    usize count = 0;
    for (const auto &entry : beam)
      count = std::max(count, entry.layout.starts.size());
    for (usize i = 0; i < count && options.budget; ++i) {
      for (const auto &entry : beam) {
        const auto &s = entry.layout.starts;
        if (i >= s.size() || !options.budget)
          continue;
        const auto end = i + 1 < s.size() ? s[i + 1] : initial.n;
        if (i > 0) {
          const auto lo = s[i] - std::min(step, s[i] - s[i - 1] - 1);
          const auto hi = s[i] + std::min(step, end - s[i] - 1);
          for (auto cut : {lo, hi}) {
            if (cut == s[i])
              continue;
            candidate.starts = s;
            candidate.starts[i] = cut;
            visit();
          }
          if (options.max_blocks) {
            candidate.starts = s;
            candidate.starts.erase(candidate.starts.begin() + i);
            visit();
          }
        }
        if (end - s[i] < 2)
          continue;
        const auto middle = s[i] + (end - s[i]) / 2;
        if (s.size() < options.max_blocks) {
          const auto offset = std::min(step, (end - s[i]) / 2);
          candidate.starts = s;
          candidate.starts.insert(candidate.starts.begin() + i + 1,
                                  s[i] + offset);
          visit();
          if (s[i] + offset != end - offset) {
            candidate.starts[i + 1] = end - offset;
            visit();
          }
        }
        if (s.size() > 2) {
          const auto from = 1 + (i + s.size() / 2) % (s.size() - 1);
          candidate.starts = s;
          candidate.starts.erase(candidate.starts.begin() + from);
          candidate.starts.insert(
              std::ranges::lower_bound(candidate.starts, middle), middle);
          visit();
        }
      }
    }
    beam.swap(next);
    if (!changed) {
      if (step == 1)
        break;
      step /= 2;
    }
  }
  return std::move(beam.front().layout);
}
}

struct Annealing {
  template <typename Evaluate>
  MutexDistribution operator()(const MutexDistribution &initial,
                               Evaluate &&evaluate,
                               SearchOptions options = {}) const {
    return search_detail::anneal_impl(initial, evaluate, options.seed, true,
                                      options.budget, nullptr, false, nullptr,
                                      options.max_blocks);
  }
};

struct Greedy {
  template <typename Evaluate>
  MutexDistribution operator()(const MutexDistribution &initial,
                               Evaluate &&evaluate,
                               SearchOptions options = {}) const {
    return search_detail::descent<1>(initial, evaluate, options);
  }
};

struct BeamSearch {
  template <typename Evaluate>
  MutexDistribution operator()(const MutexDistribution &initial,
                               Evaluate &&evaluate,
                               SearchOptions options = {}) const {
    return search_detail::descent<4>(initial, evaluate, options);
  }
};
}

template <typename Evaluate>
sim::MutexDistribution
anneal_with_score(sim::MutexDistribution current, Evaluate evaluate,
                  usize steps, std::ostream *trace, bool log_progress,
                  const std::atomic<bool> *stop = nullptr,
                  usize max_blocks = 0) {
  return sim::search_detail::anneal_impl(std::move(current), evaluate, 121345,
                                         false, steps, trace, log_progress,
                                         stop, max_blocks);
}

inline sim::MutexDistribution make_uniform(usize size, usize blocks_count) {
  if (blocks_count == 0 || blocks_count > size)
    throw std::invalid_argument("expected 1 <= block count <= array size");
  sim::MutexDistribution result{size, {}};
  result.starts.reserve(blocks_count);

  const usize width = size / blocks_count;
  const usize remainder = size % blocks_count;
  usize start = 0;
  for (usize i = 0; i < blocks_count; ++i) {
    result.starts.push_back(start);
    start += width + (i < remainder ? 1 : 0);
  }
  return result;
}
