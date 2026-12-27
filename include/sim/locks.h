#pragma once

#include "simulation.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <functional>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

#if defined(__aarch64__)
#include <arm_acle.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

inline void spin_pause() noexcept {
#if defined(__aarch64__)
  __yield();
#elif defined(__x86_64__) || defined(__i386__)
  _mm_pause();
#endif
}

namespace sim::detail {
class SpinFlag {
protected:
  std::atomic<bool> locked_{false};

  template <class Delay> void lock_with_backoff(Delay delay) noexcept {
    while (!try_lock()) {
      do {
        const auto count = delay();
        for (int i = 0; i < count; ++i)
          spin_pause();
      } while (locked_.load(std::memory_order_relaxed));
    }
  }

public:
  bool try_lock() noexcept {
    return !locked_.exchange(true, std::memory_order_acquire);
  }
  void unlock() noexcept { locked_.store(false, std::memory_order_release); }
};
}

class NaiveSpinlock : public sim::detail::SpinFlag {
public:
  void lock() noexcept {
    while (locked_.load(std::memory_order_relaxed) || !try_lock()) {
    }
  }
};

class ExponentialBackoffSpinlock : public sim::detail::SpinFlag {
public:
  void lock() noexcept {
    int delay = 4;
    lock_with_backoff([&] {
      const auto count = delay;
      delay = std::min(delay * 2, 1024);
      return count;
    });
  }
};

class RandomBackoffSpinlock : public sim::detail::SpinFlag {
public:
  void lock() noexcept {
    lock_with_backoff([] {
      static std::atomic<std::uint32_t> seed{42};
      thread_local std::mt19937 rng(
          seed.fetch_add(1, std::memory_order_relaxed));
      return std::uniform_int_distribution<int>(4, 1024)(rng);
    });
  }
};

template <typename Mutex>
inline constexpr std::string_view lock_name = "custom";
template <>
inline constexpr std::string_view lock_name<std::mutex> = "std::mutex";
template <>
inline constexpr std::string_view lock_name<NaiveSpinlock> = "Spinlock/NAIVE";
template <>
inline constexpr std::string_view lock_name<ExponentialBackoffSpinlock> =
    "Spinlock/EXP_BACKOFF";
template <>
inline constexpr std::string_view lock_name<RandomBackoffSpinlock> =
    "Spinlock/RANDOM_BACKOFF";

using Spinlock = RandomBackoffSpinlock;
using RangeMutex = Spinlock;
inline constexpr auto kRangeLockName = lock_name<RangeMutex>;

template <typename Mutex = RangeMutex, bool Rebuildable = false>
class FixedLock {
  struct alignas(128) Slot {
    Mutex mutex;
  };
  using Word = std::conditional_t<Rebuildable, std::atomic<usize>, usize>;
  static constexpr usize kPage = 1024;

  usize n_;
  std::vector<Slot> locks_;
  std::vector<Word> pages_;
  std::vector<std::array<Word, kPage>> mixed_;

  static usize read(const Word &word) noexcept {
    if constexpr (Rebuildable)
      return word.load(std::memory_order_relaxed);
    else
      return word;
  }

  static void write(Word &word, usize value) noexcept {
    if constexpr (Rebuildable)
      word.store(value, std::memory_order_relaxed);
    else
      word = value;
  }

  usize owner(usize cell) const noexcept {
    const auto entry = read(pages_[cell / kPage]);
    if (entry < capacity())
      return entry;
    return read(mixed_[entry - capacity()][cell % kPage]);
  }

  void rebuild(const sim::MutexDistribution &md) noexcept {
    assert(!md.starts.empty() && md.starts.front() == 0 &&
           md.starts.back() < n_);
    assert(std::adjacent_find(md.starts.begin(), md.starts.end(),
                              std::greater_equal<>{}) == md.starts.end());
    usize block = 0, used = 0;
    for (usize p = 0; p < pages_.size(); ++p) {
      const usize begin = p * kPage;
      const usize end = begin + std::min(kPage, n_ - begin);
      if (block + 1 < md.starts.size() && md.starts[block + 1] == begin)
        ++block;
      if (block + 1 == md.starts.size() || md.starts[block + 1] >= end) {
        write(pages_[p], block);
        continue;
      }
      for (usize cell = begin; cell < end; ++cell) {
        if (block + 1 < md.starts.size() && md.starts[block + 1] == cell)
          ++block;
        write(mixed_[used][cell - begin], block);
      }
      write(pages_[p], capacity() + used++);
    }
  }

  static usize checked_capacity(const sim::MutexDistribution &md, usize limit) {
    const auto count = limit ? limit : md.starts.size();
    if (md.starts.empty() || count < md.starts.size() || count > md.n)
      throw std::invalid_argument("invalid lock capacity");
    return count;
  }

public:
  explicit FixedLock(const sim::MutexDistribution &md, usize max_blocks = 0)
      : n_(md.n), locks_(checked_capacity(md, max_blocks)),
        pages_((n_ - 1) / kPage + 1),
        mixed_(std::min(capacity() - 1, pages_.size())) {
    rebuild(md);
  }

  usize capacity() const noexcept { return locks_.size(); }
  usize routing_bytes() const noexcept {
    return (pages_.size() + mixed_.size() * kPage) * sizeof(Word);
  }

  struct Range {
    usize first, last;
  };

  Range lock(usize left, usize right) {
    return lock_with(left, right, [](Mutex &mutex, usize) { mutex.lock(); });
  }

  template <typename Acquire>
  Range lock_with(usize left, usize right, Acquire acquire) {
    auto first = owner(left);
    acquire(locks_[first].mutex, first);
    if constexpr (Rebuildable) {
      while (owner(left) != first) {
        locks_[first].mutex.unlock();
        first = owner(left);
        acquire(locks_[first].mutex, first);
      }
    }
    const auto last = owner(right);
    for (usize i = first + 1; i <= last; ++i)
      acquire(locks_[i].mutex, i);
    return {first, last};
  }

  void unlock(usize left, usize right) { unlock({owner(left), owner(right)}); }

  void unlock(Range acquired) {
    for (usize i = acquired.last + 1; i > acquired.first; --i)
      locks_[i - 1].mutex.unlock();
  }

  void repartition(const sim::MutexDistribution &md)
    requires(Rebuildable)
  {
    if (md.n != n_ || md.starts.empty() || md.starts.size() > capacity())
      throw std::invalid_argument("partition exceeds reserved lock capacity");
    for (auto &slot : locks_)
      slot.mutex.lock();
    rebuild(md);
    for (auto &slot : locks_)
      slot.mutex.unlock();
  }
};
