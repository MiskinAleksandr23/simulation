#include "bench_options.h"

#include <barrier>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <thread>

namespace {
#ifndef SIM_BENCH_WORKERS
#define SIM_BENCH_WORKERS 8
#endif
static_assert(SIM_BENCH_WORKERS > 0);
static constexpr usize kWorkers = SIM_BENCH_WORKERS;
static constexpr usize kA = 1;
static constexpr usize kB = 3;
static constexpr usize kBlocksCount = 64;
static constexpr usize kN = 1 << 26;
static constexpr usize kSeed = 42;
static constexpr usize kMeanArrivalInterval = 50;
static constexpr usize kHistorySize = 8'000;

enum class Workload {
  LeftWindow,
  Clustered,
  Skewed,
  SharedCell,
  MixedScans,
  Sweep,
  ShuffledSweep
};

constexpr std::pair<Workload, const char *> kOfflineWorkloads[] = {
    {Workload::LeftWindow, "LeftWindow"},
    {Workload::Clustered, "Clustered"},
    {Workload::Skewed, "Skewed"},
    {Workload::SharedCell, "SharedCell"},
    {Workload::MixedScans, "MixedScans"},
    {Workload::Sweep, "Sweep"},
    {Workload::ShuffledSweep, "ShuffledSweep"},
};
}

usize score(const sim::Schedule &order, const sim::MutexDistribution &md) {
  return sim::ResponseTime{kA, kB}(order, md);
}

usize score(sim::History &hs, const sim::MutexDistribution &md,
            usize workers = 0) {
  return score(sim::Schedule(hs, workers), md);
}

sim::MutexDistribution anneal(sim::History &train,
                              sim::MutexDistribution current, usize workers = 0,
                              std::ostream *trace = nullptr,
                              usize max_blocks = 0) {
  const sim::Schedule order(train, workers);
  auto evaluate = [&](const sim::MutexDistribution &md) {
    return score(order, md);
  };
  return anneal_with_score(std::move(current), evaluate,
                           train.empty() ? 0 : 20'000, trace, true, nullptr,
                           max_blocks);
}

sim::MutexDistribution greedy(sim::History &train, usize workers, usize n,
                              usize blocks_count, bool anneal_after = true) {
  assert(blocks_count >= 1 && n >= blocks_count);
  if (train.empty())
    return make_uniform(n, blocks_count);

  const sim::Schedule order(train, workers);
  sim::MutexDistribution md{n, {}};
  md.starts.reserve(blocks_count);
  md.starts.push_back(0);
  if (blocks_count == 1)
    return md;

  std::vector<usize> candidates;
  candidates.reserve(train.size() * 4);
  for (const auto &q : train) {
    for (auto cut : {q.left, q.left + 1, q.right, q.right + 1}) {
      if (cut > 0 && cut < n)
        candidates.push_back(cut);
    }
  }
  std::ranges::sort(candidates);
  candidates.erase(std::unique(candidates.begin(), candidates.end()),
                   candidates.end());

  for (usize idx = 1; idx < blocks_count; ++idx) {
    usize where = 0, best = std::numeric_limits<usize>::max();
    for (auto cut : candidates) {
      const auto it = std::ranges::lower_bound(md.starts, cut);
      if (it != md.starts.end() && *it == cut)
        continue;
      const auto inserted = md.starts.insert(it, cut);
      const auto cost = score(order, md);
      md.starts.erase(inserted);
      if (where == 0 || cost < best) {
        where = cut;
        best = cost;
      }
    }
    if (where == 0) {
      where = 1;
      while (std::ranges::binary_search(md.starts, where))
        ++where;
      assert(where < n);
    }
    md.starts.insert(std::ranges::lower_bound(md.starts, where), where);
  }
  if (anneal_after)
    return anneal(train, std::move(md), workers);
  return md;
}

constexpr usize kClusterCentersPct[] = {5,  9,  14, 23, 31, 44,
                                        50, 61, 69, 78, 87, 95};

sim::History make_history_v1(usize seed, usize mean_arrival_interval,
                             usize size = kN, usize count = kHistorySize) {
  constexpr usize kBurstSize = 8;
  if (size < 1920 || count % kBurstSize != 0)
    throw std::invalid_argument("clustered history needs room around centers "
                                "and complete groups of eight");
  const usize kBursts = count / kBurstSize;
  assert(mean_arrival_interval > 0);
  const usize burst_period = kBurstSize * mean_arrival_interval;

  std::mt19937 rng(seed);
  std::discrete_distribution<usize> pick_center(
      {6, 4, 5, 2, 4, 3, 6, 2, 5, 3, 2, 4});
  auto draw = [&](usize lo, usize hi) {
    return std::uniform_int_distribution<usize>(lo, hi)(rng);
  };

  sim::History history;
  history.reserve(kBursts * kBurstSize);
  for (usize burst = 0; burst < kBursts; ++burst) {
    const usize center = size * kClusterCentersPct[pick_center(rng)] / 100;
    assert(center >= 96 && size - center >= 96);
    for (usize j = 0; j < kBurstSize; ++j) {
      usize left, right;
      if (j == kBurstSize - 1 && burst % 8 == 0) {
        left = center - draw(32, 96);
        right = center + draw(32, 96) - 1;
      } else if (j % 2 == 0) {
        right = center - 1 - draw(0, 24);
        left = right + 1 - draw(16, 64);
      } else {
        left = center + draw(0, 24);
        right = left + draw(16, 64) - 1;
      }
      history.emplace_back(left, right, burst * burst_period + draw(0, 5));
    }
  }
  return history;
}

sim::History make_ranges(Workload workload, usize seed, usize size = kN,
                         usize count = kHistorySize, usize stride = 32) {
  if (workload == Workload::Clustered)
    return make_history_v1(seed, 1, size, count);

  if (stride == 0)
    throw std::invalid_argument("zero stride");
  if (size < 384)
    throw std::invalid_argument("array too small for range generator");
  const usize kLastSlot = (size - 1) / stride;
  std::mt19937 rng(seed);
  auto draw = [&](usize lo, usize hi) {
    return std::uniform_int_distribution<usize>(lo, hi)(rng);
  };

  sim::History history;
  history.reserve(count);
  if (workload == Workload::LeftWindow) {
    constexpr usize kWindowSize = usize{1} << 22;
    if (size < kWindowSize)
      throw std::invalid_argument("array smaller than left window");
    for (usize i = 0; i < count; ++i) {
      const usize len = draw(100, 300);
      const usize left = draw(0, kWindowSize - len);
      history.emplace_back(left, left + len - 1, 0);
    }
    return history;
  }
  const usize sweep_start = draw(0, kLastSlot);
  for (usize i = 0; i < count; ++i) {
    usize len = 16 * draw(1, 4);
    usize left;
    switch (workload) {
    case Workload::Skewed: {
      usize slot = kLastSlot;
      for (usize j = 0; j < 4; ++j)
        slot = std::min(slot, draw(0, kLastSlot));
      left = slot * stride;
      break;
    }
    case Workload::SharedCell:
      if (draw(0, 3) == 0) {
        len = 16 * draw(2, 6);
        left = size / 4 - draw(0, len - 1);
      } else {
        left = draw((kLastSlot + 1) / 2, kLastSlot) * stride;
      }
      break;
    case Workload::MixedScans:
      if (draw(0, 19) == 0)
        len = 16 * draw(16, 24);
      left = draw(0, kLastSlot) * stride;
      break;
    case Workload::Sweep:
    case Workload::ShuffledSweep:
      left = ((sweep_start + i) % (kLastSlot + 1)) * stride;
      break;
    default:
      throw std::invalid_argument("Unknown workload");
    }
    left = std::min(left, size - len);
    history.emplace_back(left, left + len - 1, 0);
  }
  if (workload == Workload::ShuffledSweep)
    std::shuffle(history.begin(), history.end(), rng);
  return history;
}

sim::History make_history_v2(usize seed, usize mean_arrival_interval,
                             Workload workload = Workload::Clustered) {
  assert(mean_arrival_interval > 0);
  constexpr auto kMaxTime = std::numeric_limits<usize>::max();
  if (mean_arrival_interval - 1 > kMaxTime - mean_arrival_interval)
    throw std::overflow_error("Arrival interval is too large");

  auto history = make_ranges(workload, seed);
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<usize> gap(1, mean_arrival_interval +
                                                  (mean_arrival_interval - 1));

  history.front().t_in = 0;
  for (usize i = 1; i < history.size(); ++i) {
    const auto interval = gap(rng);
    const auto previous = history[i - 1].t_in;
    if (interval > kMaxTime - previous)
      throw std::overflow_error("Arrival time is too large");
    history[i].t_in = previous + interval;
  }
  return history;
}

double mean_service_time(const sim::History &history,
                         const sim::MutexDistribution &md) {
  if (history.empty())
    return 0.0;

  usize total = 0;
  for (const auto &q : history) {
    const auto locks = 1 + std::ranges::count_if(md.starts, [&](usize cut) {
                         return q.left < cut && cut <= q.right;
                       });
    total += (q.right - q.left + 1) * kA + locks * kB;
  }
  return static_cast<double>(total) / history.size();
}

template <typename Lock>
double run_requests(const sim::History &hs, Lock &locks, usize n) {
  constexpr usize kFull = 10'000;
  using Clock = std::chrono::steady_clock;
  const auto task_count = kFull * hs.size();
  if (task_count == 0)
    return 0.0;

  std::vector<usize> data(n);
  std::atomic<usize> next{0};
  std::vector<Clock::duration> elapsed(kWorkers);
  std::barrier start(kWorkers);
  std::vector<std::thread> threads;
  for (usize tid = 0; tid < kWorkers; ++tid) {
    threads.emplace_back([&, tid] {
      Sampler sampler{static_cast<std::uint32_t>((tid + 1) * 0x9e3779b9u)};
      start.arrive_and_wait();
      const auto begin = Clock::now();
      for (;;) {
        const auto ticket = next.fetch_add(1, std::memory_order_relaxed);
        if (ticket >= task_count)
          break;
        const auto &q = hs[ticket % hs.size()];
        auto update = [&] {
          for (usize i = q.left; i <= q.right; ++i)
            ++data[i];
        };
        if constexpr (requires {
                        locks.execute(tid, sampler, q.left, q.right, update);
                      }) {
          locks.execute(tid, sampler, q.left, q.right, update);
        } else {
          const auto held = locks.lock(q.left, q.right);
          update();
          locks.unlock(held);
        }
      }
      elapsed[tid] = Clock::now() - begin;
    });
  }
  for (auto &thread : threads)
    thread.join();

  Clock::duration total{};
  for (auto time : elapsed)
    total += time;
  return std::chrono::duration<double, std::nano>(total).count() / task_count;
}

template <typename Mutex = RangeMutex>
double bench_distribution(const sim::History &hs,
                          const sim::MutexDistribution &md) {
  FixedLock<Mutex> locks(md);
  return run_requests(hs, locks, md.n);
}

template <class Mutex>
void bench(Workload workload, bool run_adaptive,
           const bench_cli::Options &options) {
  auto uniform = make_uniform(
      kN, options.adaptive.search.max_blocks
              ? std::min(kBlocksCount, options.adaptive.search.max_blocks)
              : kBlocksCount);
  if (run_adaptive) {
    auto history = make_ranges(workload, options.seed);
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const auto baseline = bench_distribution<Mutex>(history, uniform);
    const auto middle = Clock::now();
    double adaptive;
    usize searches, publications, active_blocks;
    {
      sim::AdaptiveLock<Mutex, bench_cli::Metric, bench_cli::Search> locks(
          uniform, true, options.adaptive, options.metric, options.search);
      adaptive = run_requests(history, locks, uniform.n);
      searches = locks.searches;
      publications = locks.publications;
      active_blocks = locks.blocks();
    }
    const auto end = Clock::now();
    std::println(
        "uniform_mean_ns_per_op = {:.2f}\nadaptive_mean_ns_per_op = {:.2f}",
        baseline, adaptive);
    std::println("fixed_total_s={:.3f} adaptive_total_s={:.3f}",
                 std::chrono::duration<double>(middle - start).count(),
                 std::chrono::duration<double>(end - middle).count());
    std::println("searches={} publications={} active_blocks={}", searches,
                 publications, active_blocks);
    return;
  }

  auto history = make_history_v2(options.seed, kMeanArrivalInterval, workload);
  const sim::Schedule order(history, kWorkers);
  auto cost = [&](const auto &md) { return options.metric(order, md); };
  std::println("uniform_score={}", cost(uniform));
  auto learned = options.search(uniform, cost, options.adaptive.search);
  std::println("{}_score={} active_blocks={}", options.search_name,
               cost(learned), learned.starts.size());
  constexpr usize kScale = 1000;
  std::vector<usize> normalized_sizes;
  normalized_sizes.reserve(learned.starts.size());
  for (usize i = 0; i < learned.starts.size(); ++i) {
    const usize end =
        i + 1 < learned.starts.size() ? learned.starts[i + 1] : learned.n;
    normalized_sizes.push_back(end * kScale / learned.n -
                               learned.starts[i] * kScale / learned.n);
  }
  std::println("mutex_sizes_per_1000={}", normalized_sizes);

  auto baseline = bench_distribution<Mutex>(history, uniform);
  auto search_time = bench_distribution<Mutex>(history, learned);
  std::println("uniform_mean_ns_per_op = {:.2f}\n{}_mean_ns_per_op = {:.2f}",
               baseline, options.search_name, search_time);
}

template <typename Mutex = RangeMutex>
FixedLock<Mutex> GetTrainedLock(usize n, sim::History train, usize blocks_count,
                                usize workers, bool anneal_after = true) {
  return FixedLock<Mutex>(
      greedy(train, workers, n, blocks_count, anneal_after));
}

bool run_benches(std::string_view selected, bool run_adaptive,
                 const bench_cli::Options &options) {
  return options.with_lock([&]<typename Mutex>() {
    bool found = false;
    for (auto [workload, name] : kOfflineWorkloads) {
      if (selected == "all" || selected == name) {
        found = true;
        std::println("workload={} workers={} range_lock={} simulation={} "
                     "metric={} search={} budget={}",
                     name, kWorkers, lock_name<Mutex>,
                     run_adaptive ? "callers" : "pool", options.metric_name,
                     options.search_name, options.adaptive.search.budget);
        bench<Mutex>(workload, run_adaptive, options);
      }
    }
    return found;
  });
}

void export_anneal_trace(const std::filesystem::path &path, Workload workload,
                         const char *name) {
  auto history = make_history_v2(kSeed, kMeanArrivalInterval, workload);
  auto initial = make_uniform(kN, kBlocksCount);
  if (!path.parent_path().empty())
    std::filesystem::create_directories(path.parent_path());
  auto temporary = path;
  temporary += ".tmp";
  std::ofstream out;
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.open(temporary);
  out << "window.ANNEAL_TRACE={\"version\":1,\"workload\":\"" << name
      << "\",\"n\":" << kN << ",\"blocks\":" << kBlocksCount
      << ",\"max_blocks\":" << kBlocksCount << ",\"workers\":" << kWorkers
      << ",\"history_count\":" << history.size()
      << ",\"history_seed\":" << kSeed << ",\"a\":" << kA << ",\"b\":" << kB;
  out << ",\"score_name\":\"SCORE_V1\"";
  out << ",\"queries\":[";
  for (usize i = 0; i < history.size(); ++i) {
    if (i)
      out << ',';
    const auto &q = history[i];
    out << '[' << q.left << ',' << q.right << ',' << q.t_in << ']';
  }
  out << "],";
  const auto best = anneal(history, initial, kWorkers, &out, kBlocksCount);
  out << "};\n";
  out.close();
  std::filesystem::rename(temporary, path);
  std::println("trace={} best_score={}", path.string(),
               score(history, best, kWorkers));
}

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  const std::string_view mode = argc > 1 ? argv[1] : "--bench";
  if (argc == 1 ||
      (argc >= 3 && (mode == "--bench" || mode == "--offline-bench"))) {
    bench_cli::Options options;
    if (mode == "--offline-bench")
      options.adaptive.search.budget = 20'000;
    const auto selected = argc == 1 ? "LeftWindow" : argv[2];
    if (bench_cli::parse(argc, argv, argc == 1 ? 1 : 3, options) &&
        run_benches(selected, mode == "--bench", options))
      return 0;
  }
  if ((argc == 3 || argc == 4) && mode == "--trace") {
    const std::string_view selected = argc == 4 ? argv[3] : "LeftWindow";
    for (auto [workload, name] : kOfflineWorkloads) {
      if (selected == name) {
        export_anneal_trace(argv[2], workload, name);
        return 0;
      }
    }
  }
  std::println(stderr,
               "usage: benchmark [--bench NAME|all | --offline-bench NAME|all] {}"
               " or benchmark --trace OUTPUT.js [NAME]",
               bench_cli::usage);
  return 1;
}
