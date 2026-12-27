#pragma once

#include "metrics.h"
#include "search.h"

namespace sim {

struct AdaptiveOptions {
  SearchOptions search{128, 64};
  usize ns_per_tick = 4;
  double tolerance = 0.01;
  double min_gain = 0.05;
};

using Candidates = std::vector<MutexDistribution>;

inline MutexDistribution quantiles(usize n, usize k,
                                   const std::vector<usize> &sorted_centers) {
  auto md = make_uniform(n, k);
  if (!sorted_centers.empty())
    for (usize j = 1; j < k; ++j) {
      auto cut = sorted_centers[sorted_centers.size() * j / k];
      md.starts[j] = std::clamp(cut, md.starts[j - 1] + 1, n - (k - j));
    }
  return md;
}

template <class Metric, class Search>
Candidates fit(const Schedule &order, const MutexDistribution &current,
               Metric &metric, Search &search, SearchOptions options) {
  Candidates maps{current};
  if (order.history.empty())
    return maps;
  std::vector<usize> centers;
  centers.reserve(order.history.size());
  for (const auto &q : order.history)
    centers.push_back(q.left + (q.right - q.left) / 2);
  std::ranges::sort(centers);

  auto add = [&](MutexDistribution md) {
    for (const auto &map : maps)
      if (map.starts == md.starts)
        return;
    maps.push_back(std::move(md));
  };
  auto consider = [&](usize k) {
    add(make_uniform(current.n, k));
    if (k > 1)
      add(quantiles(current.n, k, centers));
  };
  if (options.max_blocks) {
    for (usize k = 1; k < options.max_blocks; k *= 2)
      consider(k);
    consider(options.max_blocks);
  } else {
    consider(current.starts.size());
  }

  if (options.budget) {
    auto cost = [&](const auto &md) { return metric(order, md); };
    usize start = 0, minimum = cost(current);
    for (usize i = 1; i < maps.size(); ++i) {
      const auto score = cost(maps[i]);
      if (score < minimum) {
        minimum = score;
        start = i;
      }
    }
    add(search(maps[start], cost, options));
  }
  return maps;
}

template <class Metric>
usize validate(const Schedule &order, const Candidates &maps, Metric &metric,
               const AdaptiveOptions &options) {
  if (maps.size() == 1 || order.history.empty())
    return 0;
  std::vector<usize> scores;
  scores.reserve(maps.size());
  for (const auto &md : maps)
    scores.push_back(metric(order, md));
  const usize best = std::ranges::min_element(scores) - scores.begin();
  const auto limit = (1 + options.tolerance) * scores[best];
  usize chosen = best;
  for (usize i = 0; i < scores.size(); ++i) {
    const auto count = maps[i].starts.size();
    const auto k = maps[chosen].starts.size();
    if (scores[i] <= limit &&
        (count < k || (count == k && scores[i] < scores[chosen])))
      chosen = i;
  }

  const auto threshold = scores.front() * (1 - options.min_gain);
  if (chosen && (scores[chosen] < threshold ||
                 LockCount{}(order, maps[chosen]) <=
                     0.75 * LockCount{}(order, maps.front())))
    return chosen;
  return scores[best] < threshold ? best : 0;
}
}
