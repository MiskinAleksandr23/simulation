#pragma once

#include "simulation.h"
#include <tuple>

namespace sim {

struct ResponseTime {
  usize a = 1, b = 3;

  usize operator()(const Schedule &order, const MutexDistribution &md) const {
    return simulate(order, md, a, b).time;
  }
};

struct WaitCount {
  usize a = 1, b = 3;

  usize operator()(const Schedule &order, const MutexDistribution &md) const {
    return simulate(order, md, a, b).blocks_on_mutex;
  }
};

struct LockCount {
  usize operator()(const Schedule &order, const MutexDistribution &md) const {
    usize total = 0;
    for (const auto &q : order.history)
      total += md.get_block(q.right) - md.get_block(q.left) + 1;
    return total;
  }
};

struct PairContention {
  usize a = 1, b = 3;

  usize operator()(const Schedule &order, const MutexDistribution &md) const {
    simulate(order, md, a, b);
    struct Event {
      usize time;
      bool enter;
      usize first, last;
    };
    std::vector<Event> events;
    events.reserve(2 * order.history.size());
    for (const auto &q : order.history) {
      if (q.t_start == q.t_out)
        continue;
      const auto first = md.get_block(q.left), last = md.get_block(q.right);
      events.push_back({q.t_start, true, first, last});
      events.push_back({q.t_out, false, first, last});
    }
    std::ranges::sort(events, [](const Event &x, const Event &y) {
      return std::tie(x.time, x.enter) < std::tie(y.time, y.enter);
    });

    PrefixCounts starts(md.starts.size()), ends(md.starts.size());
    usize pairs = 0;
    for (const auto &event : events) {
      if (event.enter)
        pairs += starts.before(event.last + 1) - ends.before(event.first);
      starts.update(event.first, event.enter);
      ends.update(event.last, event.enter);
    }
    return pairs;
  }

private:
  struct PrefixCounts {
    std::vector<usize> tree;
    explicit PrefixCounts(usize n) : tree(n + 1) {}

    void update(usize pos, bool add) {
      for (usize i = pos + 1; i < tree.size(); i += i & -i) {
        if (add)
          ++tree[i];
        else
          --tree[i];
      }
    }

    usize before(usize pos) const {
      usize sum = 0;
      for (usize i = pos; i; i &= i - 1)
        sum += tree[i];
      return sum;
    }
  };
};

}
