#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <functional>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

using usize = std::size_t;

namespace sim {

struct query {
  usize left, right;
  usize t_in, t_out = 0, t_start = 0;
  usize lock_wait = 0;
  usize caller;

  query(usize left, usize right, usize t_in, usize caller = 0)
      : left(left), right(right), t_in(t_in), caller(caller) {}
};

using History = std::vector<query>;

struct MutexDistribution {
  usize n;
  std::vector<usize> starts;

  usize get_block(usize position) const {
    assert(position < n);
    usize block = 0;
    for (usize len = starts.size(); len > 1; len -= len / 2) {
      const auto mid = block + len / 2;
      if (starts[mid] <= position)
        block = mid;
    }
    return block;
  }
};

struct SimulationStats {
  usize time = 0;
  usize blocks_on_mutex = 0;
  usize peak = 0;
};

namespace detail {
constexpr usize none = std::numeric_limits<usize>::max();

struct Worker {
  query *job = nullptr;
  usize index = 0;
  usize first = 0, next = 0, last = 0;
  usize ready_at = 0, asleep_since = 0, next_waiter = none;
  bool asleep = false;
};

struct SimMutex {
  usize head = none, tail = none;
  bool busy = false;
};

using Event = std::pair<usize, usize>;

struct Workspace {
  std::vector<Worker> workers;
  std::vector<SimMutex> locks;
  std::vector<Event> events;
};
}

struct Schedule {
  History &history;
  std::vector<usize> first, next;
  usize pool_size;
  mutable detail::Workspace workspace;

  explicit Schedule(History &hs, usize pool = 0)
      : history(hs), pool_size(pool) {
    if (!std::ranges::is_sorted(hs, {}, &query::t_in))
      std::ranges::stable_sort(hs, {}, &query::t_in);
    if (pool_size)
      return;

    std::unordered_map<usize, usize> last;
    next.resize(hs.size(), hs.size());
    for (usize i = 0; i < hs.size(); ++i) {
      auto [it, inserted] = last.try_emplace(hs[i].caller, i);
      if (inserted)
        first.push_back(i);
      else
        next[it->second] = i;
      it->second = i;
    }
  }
};

namespace detail {
enum class Dispatch { Pool, SmallQueue, Heap };

template <Dispatch mode>
inline SimulationStats replay(const Schedule &order,
                              const MutexDistribution &md, usize a, usize b,
                              usize start = 0) {
  auto &hs = order.history;
  assert(!md.starts.empty() && md.starts.front() == 0 &&
         md.starts.back() < md.n);
  for (usize i = 1; i < md.starts.size(); ++i)
    assert(md.starts[i - 1] < md.starts[i]);

  auto &[workers, locks, events] = order.workspace;
  workers.assign(order.pool_size ? order.pool_size : order.first.size(), {});
  locks.assign(md.starts.size(), {});
  events.clear();
  events.reserve(order.first.size());
  for (usize id = 0; id < order.first.size(); ++id) {
    workers[id].index = order.first[id];
    events.emplace_back(std::max(start, hs[order.first[id]].t_in), id);
  }

  if constexpr (mode == Dispatch::SmallQueue)
    std::ranges::sort(events, std::greater<>{});
  else if constexpr (mode == Dispatch::Heap)
    std::make_heap(events.begin(), events.end(), std::greater<>{});

  SimulationStats stats;
  usize now = start, active = 0, pending = 0, completed = 0;
  auto schedule = [&](usize id, usize time) {
    if constexpr (mode == Dispatch::Pool) {
      workers[id].ready_at = time;
    } else if constexpr (mode == Dispatch::SmallQueue) {
      const Event event{time, id};
      auto it = events.end();
      while (it != events.begin() && *(it - 1) < event)
        --it;
      events.insert(it, event);
    } else {
      events.emplace_back(time, id);
      std::push_heap(events.begin(), events.end(), std::greater<>{});
    }
  };

  auto grant = [&](usize id) {
    auto &worker = workers[id];
    locks[worker.next++].busy = true;
    auto ready = now + b;
    if (worker.next > worker.last)
      ready += (worker.job->right - worker.job->left + 1) * a;
    schedule(id, ready);
  };

  while (completed < hs.size()) {
    usize selected = workers.size();
    if constexpr (mode != Dispatch::Pool) {
      assert(!events.empty());
      if constexpr (mode == Dispatch::Heap)
        std::pop_heap(events.begin(), events.end(), std::greater<>{});
      now = events.back().first;
      selected = events.back().second;
      events.pop_back();
    } else {
      usize event_time = 0;
      for (usize i = 0; i < workers.size(); ++i) {
        const auto &worker = workers[i];
        if (worker.asleep || (!worker.job && pending == hs.size()))
          continue;
        const usize tm =
            worker.job ? worker.ready_at : std::max(now, hs[pending].t_in);
        if (selected == workers.size() || tm < event_time) {
          selected = i;
          event_time = tm;
        }
      }
      assert(selected < workers.size());
      now = event_time;
    }
    auto &worker = workers[selected];
    if (!worker.job) {
      if constexpr (mode == Dispatch::Pool)
        worker.index = pending++;
      auto &q = hs[worker.index];
      worker.job = &q;
      stats.peak = std::max(stats.peak, ++active);
      assert(q.left <= q.right && q.right < md.n);
      q.t_start = now;
      q.lock_wait = 0;
      worker.first = worker.next = md.get_block(q.left);
      worker.last = worker.first;
      if (worker.first + 1 < md.starts.size() &&
          q.right >= md.starts[worker.first + 1])
        worker.last = md.get_block(q.right);
    }

    if (worker.next <= worker.last) {
      auto &lock = locks[worker.next];
      if (lock.busy) {
        if (lock.tail == none)
          lock.head = selected;
        else
          workers[lock.tail].next_waiter = selected;
        lock.tail = selected;
        worker.asleep = true;
        worker.asleep_since = now;
        ++stats.blocks_on_mutex;
      } else {
        grant(selected);
      }
      continue;
    }

    worker.job->t_out = now;
    stats.time += now - worker.job->t_in;
    for (usize i = worker.first; i <= worker.last; ++i) {
      auto &lock = locks[i];
      if (lock.head == none) {
        lock.busy = false;
        continue;
      }
      const auto id = lock.head;
      auto &waiter = workers[id];
      lock.head = waiter.next_waiter;
      if (lock.head == none)
        lock.tail = none;
      waiter.next_waiter = none;
      waiter.job->lock_wait += now - waiter.asleep_since;
      waiter.asleep = false;
      grant(id);
    }
    worker.job = nullptr;
    --active;
    ++completed;
    if constexpr (mode != Dispatch::Pool) {
      worker.index = order.next[worker.index];
      if (worker.index < hs.size())
        schedule(selected, std::max(now, hs[worker.index].t_in));
    }
  }
  return stats;
}

}

inline SimulationStats simulate(const Schedule &order,
                                const MutexDistribution &md, usize a, usize b,
                                usize start = 0) {
  using detail::Dispatch;
  if (order.pool_size)
    return detail::replay<Dispatch::Pool>(order, md, a, b, start);
  constexpr usize kSmallQueue = 16;
  if (order.first.size() <= kSmallQueue)
    return detail::replay<Dispatch::SmallQueue>(order, md, a, b, start);
  return detail::replay<Dispatch::Heap>(order, md, a, b, start);
}

inline SimulationStats simulate(usize start, History &hs,
                                const MutexDistribution &md, usize thread_count,
                                usize a, usize b) {
  assert(thread_count > 0);
  return simulate(Schedule(hs, thread_count), md, a, b, start);
}
}
