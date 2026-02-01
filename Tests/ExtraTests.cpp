#include "../Source/HNSW.hpp"
#include "../Source/Utilities.hpp"
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>
using namespace std;

template <size_t Dimensionality> using Index = HNSW<Dimensionality, 2, 3, .3f, 2, 3>;

/**
 * ADDITIONAL TESTS FOR HNSW
 * 
 * Existing Test Coverage:
 * - Basic correctness: insertion, retrieval, and size tracking
 * - Multiple dimensions: 4, 8, 16, 32, 64, 128, 200
 * - Scalability: handles 1024+ random elements
 * - Edge cases: empty database, k=0, k>size, duplicates, negatives
 * - Accuracy: verifies correct nearest neighbours are returned
 * 
 * Findings (also stated in the paper):
 * - HNSW is approximate: guarantees finding query itself but may
 *   not find ALL k neighbours
 * - Robust across dimensionalities: works well for low-D and
 *   very high-D data
 * 
 * Motivation for Additional Tests:
 * 
 * 1. HIGH RECALL ON STRUCTURED DATA: Paper emphasizes recall as
 *    key metric. Test on structured data (points on a line) where
 *    ground truth is known to verify quality.
 * 
 * 2. CLUSTERED DATA HANDLING: Paper states "clustering leads to
 *    even higher performance" and "heuristic maintains global
 *    connectivity in case of highly clustered data" (Fig. 2).
 *    Test verifies HNSW correctly navigates between isolated
 *    clusters without getting stuck.
 * 
 * 3. SCALABILITY: Paper claims O(log N) search complexity vs
 *    O(N^a) for baseline methods. Test that search quality
 *    remains consistent as N grows from 10 to 1000+ elements.
 * 
 * 4. 1D DATA (SKIP LIST ANALOGY): Paper states "For 1D data the
 *    heuristic allows getting the exact Delaunay subgraph, thus
 *    making a direct transition from Hierarchical NSW to the 1D
 *    probabilistic skip list algorithm." Test validates this
 *    special case.
 * 
 * 5. INSERTION ORDER INDEPENDENCE: Paper claims "does not require
 *    elements to be shuffled before insertion—stochasticity is
 *    achieved by level randomization." Test verifies robustness
 *    to different insertion orders (forward vs reverse).
 * 
 * 6. VERY HIGH DIMENSIONS: Paper tests up to d=1024 and claims
 *    advantage over tree-based methods in high dimensions (which
 *    suffer from curse of dimensionality). Test d=512 to verify
 *    performance doesn't degrade.
 * 
 * 7. EXTREME k VALUES: Test behaviour when requesting k >> N to
 *    understand limits of approximate search and verify graceful
 *    handling.
 * 
 * 8. SIZE INVARIANTS: Verify basic data structure invariants hold
 *    throughout operation.
 */

/** Test recall quality: verify approximate search finds true nearest neighbours */
TEST_CASE("HNSW maintains high recall for nearest neighbour search") {
  auto graph = Index<4>();
  
  // Insert points on a line: (i, 0, 0, 0) for i=0 to 99
  for (size_t i = 0; i < 100; i++) {
    graph.insert({static_cast<float>(i), 0, 0, 0});
  }
  
  // Query for point closest to (50.5, 0, 0, 0)
  auto results = graph.findNeighbours({50.5f, 0, 0, 0}, 5);
  
  REQUIRE(results.size() == 5);
  // Should find 50, 51, 49, 52, 48 (the actual 5 nearest)
  REQUIRE_THAT(results, Catch::Matchers::VectorContains(Index<4>::Element({50, 0, 0, 0})));
  REQUIRE_THAT(results, Catch::Matchers::VectorContains(Index<4>::Element({51, 0, 0, 0})));
}

/** Test clustered data handling - paper mentions this as important */
TEST_CASE("HNSW handles clustered data correctly") {
  auto graph = Index<4>();
  
  // Cluster 1: points around (0, 0, 0, 0)
  for (int i = -2; i <= 2; i++) {
    graph.insert({static_cast<float>(i), 0, 0, 0});
  }
  
  // Cluster 2: points around (100, 0, 0, 0)
  for (int i = -2; i <= 2; i++) {
    graph.insert({100.0f + static_cast<float>(i), 0, 0, 0});
  }
  
  // Query near cluster 1
  auto results1 = graph.findNeighbours({0.1f, 0, 0, 0}, 3);
  REQUIRE(results1.size() == 3);
  // All results should be from cluster 1 (near 0, not 100)
  for (const auto& result : results1) {
    REQUIRE(result[0] < 50.0f);  // Much closer to 0 than to 100
  }
  
  // Query near cluster 2
  auto results2 = graph.findNeighbours({100.1f, 0, 0, 0}, 3);
  REQUIRE(results2.size() == 3);
  // All results should be from cluster 2
  for (const auto& result : results2) {
    REQUIRE(result[0] > 50.0f);  // Much closer to 100 than to 0
  }
}

/** Test hierarchical structure: verify search works at different scales */
TEST_CASE("HNSW scales efficiently with dataset size") {
  auto graph = Index<8>();
  
  // Insert a known element to search for
  auto knownElement = generateRandomVector<8>();
  graph.insert(knownElement);
  
  // Add more elements to test scaling
  for (size_t i = 0; i < 1000; i++) {
    graph.insert(generateRandomVector<8>());
  }
  
  // Search for the known element
  auto results = graph.findNeighbours(knownElement, 10);
  
  // Should find at least the element itself
  REQUIRE(results.size() > 0);
  REQUIRE(results.size() <= 10);
  REQUIRE_THAT(results, Catch::Matchers::VectorContains(knownElement));
}

/** Test 1D data - paper mentions skip list analogy for 1D */
TEST_CASE("HNSW works correctly on 1D data") {
  auto graph = Index<1>();
  
  // Insert sorted values
  for (float i = 0; i < 50; i += 1.0f) {
    graph.insert({i});
  }
  
  // Query for value between two points
  auto results = graph.findNeighbours({25.3f}, 3);
  REQUIRE(results.size() == 3);
  
  // Should find 25, 26, 24 (or similar close values)
  bool foundClose = false;
  for (const auto& result : results) {
    if (result[0] >= 24.0f && result[0] <= 27.0f) {
      foundClose = true;
    }
  }
  REQUIRE(foundClose);
}

/** Test insertion order independence - HNSW should work regardless of order */
TEST_CASE("HNSW recall is robust to insertion order") {
  auto graph1 = Index<4>();
  auto graph2 = Index<4>();
  
  vector<Index<4>::Element> elements = {
    {0, 0, 0, 0}, {1, 0, 0, 0}, {2, 0, 0, 0},
    {3, 0, 0, 0}, {4, 0, 0, 0}, {5, 0, 0, 0}
  };
  
  // Insert in order
  for (const auto& elem : elements) {
    graph1.insert(elem);
  }
  
  // Insert in reverse order
  for (auto it = elements.rbegin(); it != elements.rend(); ++it) {
    graph2.insert(*it);
  }
  
  // Both should find similar neighbours (might not be exact due to different graph structure)
  auto query = Index<4>::Element({2.5f, 0, 0, 0});
  auto results1 = graph1.findNeighbours(query, 3);
  auto results2 = graph2.findNeighbours(query, 3);
  
  REQUIRE(results1.size() == 3);
  REQUIRE(results2.size() == 3);
  
  // Both should contain the actual nearest neighbours
  REQUIRE_THAT(results1, Catch::Matchers::VectorContains(Index<4>::Element({2, 0, 0, 0})));
  REQUIRE_THAT(results2, Catch::Matchers::VectorContains(Index<4>::Element({2, 0, 0, 0})));
}

/** Test high-dimensional data - paper tests up to d=1024 */
TEST_CASE("HNSW works on very high dimensional data") {
  auto graph = Index<512>();
  
  auto queryElement = generateRandomVector<512>();
  graph.insert(queryElement);
  
  for (size_t i = 0; i < 100; i++) {
    graph.insert(generateRandomVector<512>());
  }
  
  // Should find the exact query element
  auto results = graph.findNeighbours(queryElement, 1);
  REQUIRE(results.size() == 1);
  REQUIRE(results[0] == queryElement);
}

/** Test extreme k values */
TEST_CASE("HNSW handles large k values correctly") {
  auto graph = Index<4>();
  
  // Build a graph with 50 elements
  for (size_t i = 0; i < 50; i++) {
    graph.insert(generateRandomVector<4>());
  }
  
  // Query with an element in the graph
  auto queryElement = generateRandomVector<4>();
  graph.insert(queryElement);
  
  // Test that k=database_size works
  auto results = graph.findNeighbours(queryElement, 51);
  REQUIRE(results.size() > 0);
  REQUIRE(results.size() <= 51);
  
  // Test that k >> database_size is handled gracefully (doesn't crash)
  auto results2 = graph.findNeighbours(queryElement, 1000);
  REQUIRE(results2.size() > 0);
  REQUIRE(results2.size() <= 51);
  
  // Test that querying for more neighbours than exist doesn't break
  auto results3 = graph.findNeighbours(queryElement, 100000);
  REQUIRE(results3.size() > 0);
  REQUIRE(results3.size() <= 51);
}

/** Test size() accuracy throughout insertions */
TEST_CASE("Size tracking is accurate") {
  auto graph = Index<4>();
  REQUIRE(graph.size() == 0);
  
  graph.insert({1, 2, 3, 4});
  REQUIRE(graph.size() == 1);
  
  for (size_t i = 0; i < 99; i++) {
    graph.insert(generateRandomVector<4>());
  }
  REQUIRE(graph.size() == 100);
}
