#include "../Source/HNSW.hpp"
#include "../Source/Utilities.hpp"
#include <benchmark/benchmark.h>
using namespace std;

template <size_t Dimensionality> using Index = HNSW<Dimensionality, 2, 3, .3f, 2, 3>;

static void IndexInsertBenchmark(benchmark::State& state) {
  auto index = Index<4>();
  for(auto _ : state) {
    for(auto i = 0U; i < state.range(0); i++) { // NOLINT
      index.insert(generateRandomVector<4>());
    }
    benchmark::DoNotOptimize(index);
  }
}
BENCHMARK(IndexInsertBenchmark)->Range(0, 1024); // NOLINT

static void IndexLookupBenchmark(benchmark::State& state) {
  auto index = Index<4>();
  for(auto i = 0U; i < state.range(0); i++) { // NOLINT
    index.insert(generateRandomVector<4>());
  }
  benchmark::DoNotOptimize(index);

  for(auto _ : state) {
    auto result = index.findNeighbours(generateRandomVector<4>(), 1);
    benchmark::DoNotOptimize(result);
  }
}
BENCHMARK(IndexLookupBenchmark)->Range(0, 1024); // NOLINT

BENCHMARK_MAIN();
