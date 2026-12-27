#pragma once

#include "locks.h"
#include "tuning.h"
#include <chrono>
#include <limits>

struct Sampler {
  std::uint32_t state;
  explicit Sampler(std::uint32_t seed = 42) : state(seed ? seed : 42) {}
  bool draw() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return (state & 63) == 0;
  }
};

namespace sim {

template <class Mutex = RangeMutex, class Metric = ResponseTime,
          class Search = Annealing>
class AdaptiveLock {
  using Layout = sim::MutexDistribution;
  using Clock = std::chrono::steady_clock;
  static constexpr usize kSamples = 512;
  static constexpr usize kNone = std::numeric_limits<usize>::max();

  struct Probe {
    usize left, right, blocked, touches;
  };

  struct Profile {
    std::array<usize, 32> histogram{};
    usize length = 0;
    bool changed(const Profile &last) const {
      usize distance = 0;
      for (usize i = 0; i < histogram.size(); ++i)
        distance += std::max(histogram[i], last.histogram[i]) -
                    std::min(histogram[i], last.histogram[i]);
      return distance > kSamples / 2 || length > last.length * 2 ||
             last.length > length * 2;
    }
  };

  template <typename T> struct alignas(128) Batch {
    std::vector<T> data;
    std::atomic<usize> next{kSamples}, ready{0};

    explicit Batch(T initial) : data(kSamples, initial) {}

    void open() {
      ready.store(0, std::memory_order_relaxed);
      next.store(0, std::memory_order_release);
    }

    bool collecting() const {
      return next.load(std::memory_order_relaxed) < kSamples;
    }

    bool add(const T &q) {
      const auto i = next.fetch_add(1, std::memory_order_acquire);
      if (i >= kSamples)
        return false;
      data[i] = q;
      return ready.fetch_add(1, std::memory_order_acq_rel) + 1 == kSamples;
    }
  };

  Layout current_;
  FixedLock<Mutex, true> locks_;
  [[no_unique_address]] Metric metric_;
  [[no_unique_address]] Search search_;
  AdaptiveOptions options_;
  Batch<Probe> sample_{Probe{}};
  Batch<sim::query> batch_{sim::query(0, 0, 0)};
  Profile previous_;
  std::vector<usize> blocked_;
  Candidates candidates_;
  const bool publish_;

  bool should_train() {
    Profile profile;
    std::ranges::fill(blocked_, 0);
    usize touches = 0, waits = 0;
    for (const auto &q : sample_.data) {
      const auto mid = q.left + (q.right - q.left) / 2;
      ++profile.histogram[mid * profile.histogram.size() / current_.n];
      profile.length += q.right - q.left + 1;
      touches += q.touches;
      if (q.blocked != kNone) {
        ++blocked_[q.blocked];
        ++waits;
      }
    }
    if (!waits || !profile.changed(previous_))
      return false;

    const auto hottest = std::ranges::max_element(blocked_);
    const auto hot = static_cast<usize>(hottest - blocked_.begin());
    if (touches < 2 * kSamples) {
      if (*hottest * 20 < kSamples)
        return false;
      std::array<usize, kSamples> lefts, rights;
      usize count = 0;
      for (const auto &q : sample_.data) {
        if (q.blocked == hot) {
          lefts[count] = q.left;
          rights[count++] = q.right;
        }
      }
      const auto k = (count + 3) / 4;
      std::nth_element(rights.begin(), rights.begin() + k - 1,
                       rights.begin() + count);
      std::nth_element(lefts.begin(), lefts.begin() + count - k,
                       lefts.begin() + count);
      if (rights[k - 1] >= lefts[count - k])
        return false;
    }
    previous_ = profile;
    return true;
  }

  void observe(const Probe &q) {
    if (!sample_.add(q))
      return;
    if (should_train())
      batch_.open();
    else
      sample_.open();
  }

  bool record(usize caller, usize left, usize right) {
    const auto now = Clock::now().time_since_epoch();
    const auto ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
    return batch_.add(
        {left, right, static_cast<usize>(ns) / options_.ns_per_tick, caller});
  }

  void process() {
    const auto begin = Clock::now();
    const Schedule order(batch_.data);
    if (candidates_.empty()) {
      ++searches;
      candidates_ = fit(order, current_, metric_, search_, options_.search);
    } else {
      const auto chosen = validate(order, candidates_, metric_, options_);
      if (publish_ && chosen) {
        const auto now = Clock::now();
        locks_.repartition(candidates_[chosen]);
        publish_ms +=
            std::chrono::duration<double, std::milli>(Clock::now() - now)
                .count();
        current_ = std::move(candidates_[chosen]);
        ++publications;
      }
      candidates_.clear();
    }
    work_ms +=
        std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    if (candidates_.empty())
      sample_.open();
    else
      batch_.open();
  }

public:
  usize searches = 0, publications = 0;
  double work_ms = 0, publish_ms = 0;
  explicit AdaptiveLock(const Layout &initial, bool publish = true,
                        AdaptiveOptions options = {}, Metric metric = {},
                        Search search = {})
      : current_(initial),
        locks_(initial, std::min(options.search.max_blocks, initial.n)),
        metric_(std::move(metric)), search_(std::move(search)),
        options_(options), blocked_(locks_.capacity()), publish_(publish) {
    if (!options_.ns_per_tick || !(options_.tolerance >= 0) ||
        !(options_.min_gain >= 0 && options_.min_gain <= 1))
      throw std::invalid_argument("invalid adaptation parameters");
    if (options_.search.max_blocks)
      options_.search.max_blocks = locks_.capacity();
    sample_.open();
  }

  usize blocks() const { return current_.starts.size(); }
  const Layout &layout() const { return current_; }
  usize routing_bytes() const { return locks_.routing_bytes(); }

  template <class Update>
  void execute(usize caller, Sampler &sampler, usize l, usize r,
               Update &&update) {
    if (sampler.draw() && sample_.collecting()) {
      Probe probe{l, r, kNone, 0};
      const auto held = locks_.lock_with(l, r, [&](Mutex &mutex, usize i) {
        ++probe.touches;
        if (!mutex.try_lock()) {
          if (probe.blocked == kNone)
            probe.blocked = i;
          mutex.lock();
        }
      });
      update();
      locks_.unlock(held);
      observe(probe);
      return;
    }
    const bool batch_ready = batch_.collecting() && record(caller, l, r);
    const auto held = locks_.lock(l, r);
    update();
    locks_.unlock(held);
    if (batch_ready)
      process();
  }
};

}

using AdaptiveLock = sim::AdaptiveLock<>;
