#include "sim/adaptive.h"

#include <numeric>
#include <print>
#include <thread>
#include <vector>

int main() {
  constexpr usize kSize = 4096;
  constexpr usize kWorkers = 4;
  constexpr usize kRequests = 50'000;
  constexpr usize kLength = 16;

  using Lock = sim::AdaptiveLock<RandomBackoffSpinlock, sim::ResponseTime,
                                 sim::Annealing>;
  sim::AdaptiveOptions options;
  options.search.max_blocks = 16;
  options.search.budget = 128;
  Lock locks(make_uniform(kSize, 4), true, options);

  std::vector<usize> data(kSize);
  std::vector<std::thread> threads;
  for (usize id = 0; id < kWorkers; ++id) {
    threads.emplace_back([&, id] {
      Sampler sampler{static_cast<unsigned>(42 + id)};
      for (usize i = 0; i < kRequests; ++i) {
        const auto left = (i + 31 * id) % (kSize / 4 - kLength + 1);
        const auto right = left + kLength - 1;
        locks.execute(id, sampler, left, right, [&]() noexcept {
          for (usize j = left; j <= right; ++j)
            ++data[j];
        });
      }
    });
  }
  for (auto &thread : threads)
    thread.join();

  const auto total = std::accumulate(data.begin(), data.end(), usize{0});
  std::println("updates={} blocks={} publications={}", total, locks.blocks(),
               locks.publications);
  return total == kWorkers * kRequests * kLength ? 0 : 1;
}
