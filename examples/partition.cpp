#include "sim/locks.h"
#include "sim/metrics.h"
#include "sim/search.h"

#include <array>
#include <mutex>
#include <print>

int main() {
  constexpr usize kSize = 16;
  sim::History history{
      {0, 1, 0, 0}, {4, 5, 0, 1}, {8, 9, 0, 2}, {12, 13, 0, 3}};
  const sim::Schedule order(history);
  const sim::PairContention metric;
  auto score = [&](const auto &layout) { return metric(order, layout); };

  const auto initial = make_uniform(kSize, 2);
  const auto best =
      sim::BeamSearch{}(initial, score, {.budget = 64, .max_blocks = 4});
  std::println("pairs_before={} pairs_after={} starts={}", score(initial),
               score(best), best.starts);

  FixedLock<std::mutex> locks(best);
  std::array<int, kSize> data{};
  const auto held = locks.lock(2, 6);
  for (usize i = 2; i <= 6; ++i)
    ++data[i];
  locks.unlock(held);
}
