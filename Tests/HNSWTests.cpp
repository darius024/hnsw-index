#include "../Source/HNSW.hpp"
#include "../Source/Utilities.hpp"
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>
using namespace std;

template <size_t Dimensionality> using Index = HNSW<Dimensionality, 2, 3, .3f, 2, 3>;

TEST_CASE("Simplest Case") {
  auto graph = Index<4>();
  graph.insert({0, 1, 2, 3});
  graph.insert({0, 1, 2, 4});
  graph.insert({3, 2, 2, 2});
  REQUIRE(graph.findNeighbours({2, 2, 2, 2}, 1).size() == 1);
  REQUIRE_THAT(graph.findNeighbours({2, 2, 2, 2}, 1),
               Catch::Matchers::VectorContains(Index<4>::Element({3, 2, 2, 2})));
  REQUIRE(graph.findNeighbours({2, 2, 2, 2}, 2).size() == 2);
  REQUIRE_THAT(graph.findNeighbours({2, 2, 2, 2}, 2),
               Catch::Matchers::VectorContains(Index<4>::Element({3, 2, 2, 2})));
  REQUIRE_THAT(graph.findNeighbours({2, 2, 2, 2}, 2),
               Catch::Matchers::VectorContains(Index<4>::Element({0, 1, 2, 3})));
}

TEMPLATE_TEST_CASE_SIG("Index works for higher dimensions and random data", "",
                       ((size_t Dimensionality), Dimensionality), 8, 16, 32, 64, 128, 200) {
  auto graph = Index<Dimensionality>();
  auto queryElement = generateRandomVector<Dimensionality>();
  graph.insert(queryElement);
  graph.insert(generateRandomVector<Dimensionality>());
  graph.insert(generateRandomVector<Dimensionality>());
  REQUIRE(graph.findNeighbours(queryElement, 1).size() == 1);
  REQUIRE_THAT(graph.findNeighbours(queryElement, 1),
               Catch::Matchers::VectorContains(queryElement));
  REQUIRE(graph.findNeighbours(queryElement, 2).size() == 2);
  REQUIRE_THAT(graph.findNeighbours(queryElement, 2),
               Catch::Matchers::VectorContains(queryElement));
  REQUIRE_THAT(graph.findNeighbours(queryElement, 2),
               Catch::Matchers::VectorContains(queryElement));
}

TEMPLATE_TEST_CASE_SIG("Index works for higher dimensions and lots of random data", "",
                       ((size_t Dimensionality), Dimensionality), 8, 16, 32, 64, 128, 200) {
  auto graph = Index<Dimensionality>();
  auto queryElement = generateRandomVector<Dimensionality>();
  graph.insert(queryElement);
  for(auto i = 0u; i < 1024; i++) {
    graph.insert(generateRandomVector<Dimensionality>());
  }
  REQUIRE(graph.findNeighbours(queryElement, 1).size() == 1);
  REQUIRE_THAT(graph.findNeighbours(queryElement, 1),
               Catch::Matchers::VectorContains(queryElement));
  REQUIRE(graph.findNeighbours(queryElement, 2).size() == 2);
  REQUIRE_THAT(graph.findNeighbours(queryElement, 2),
               Catch::Matchers::VectorContains(queryElement));
  REQUIRE_THAT(graph.findNeighbours(queryElement, 2),
               Catch::Matchers::VectorContains(queryElement));
}

TEST_CASE("Results contain correct nearest neighbors") {
  auto graph = Index<4>();
  auto queryElement = Index<4>::Element({0, 0, 0, 0});

  graph.insert({1, 0, 0, 0});  // distance = 1
  graph.insert({5, 0, 0, 0});  // distance = 5
  graph.insert({2, 0, 0, 0});  // distance = 2
  graph.insert({10, 0, 0, 0}); // distance = 10

  auto results = graph.findNeighbours(queryElement, 3);
  REQUIRE(results.size() == 3);

  // Verify the three closest neighbors are returned (regardless of order)
  REQUIRE_THAT(results, Catch::Matchers::VectorContains(Index<4>::Element({1, 0, 0, 0})));
  REQUIRE_THAT(results, Catch::Matchers::VectorContains(Index<4>::Element({2, 0, 0, 0})));
  REQUIRE_THAT(results, Catch::Matchers::VectorContains(Index<4>::Element({5, 0, 0, 0})));
}

TEST_CASE("Requesting more neighbors than available returns all elements") {
  auto graph = Index<4>();
  graph.insert({0, 1, 2, 3});
  graph.insert({1, 2, 3, 4});
  graph.insert({2, 3, 4, 5});

  auto results = graph.findNeighbours({0, 0, 0, 0}, 100);
  REQUIRE(results.size() == 3);
}

TEST_CASE("Empty database returns empty results") {
  auto graph = Index<4>();
  auto results = graph.findNeighbours({0, 0, 0, 0}, 5);
  REQUIRE(results.size() == 0);
}

TEST_CASE("Requesting zero neighbors returns empty results") {
  auto graph = Index<4>();
  graph.insert({0, 1, 2, 3});
  graph.insert({1, 2, 3, 4});

  auto results = graph.findNeighbours({0, 0, 0, 0}, 0);
  REQUIRE(results.size() == 0);
}

TEST_CASE("Duplicate vectors in database are handled correctly") {
  auto graph = Index<4>();
  auto duplicateElement = Index<4>::Element({5, 5, 5, 5});

  graph.insert(duplicateElement);
  graph.insert(duplicateElement);
  graph.insert(duplicateElement);
  graph.insert({0, 0, 0, 0});

  auto results = graph.findNeighbours({6, 6, 6, 6}, 2);
  REQUIRE(results.size() == 2);
  // Both results should be the duplicate element (closest to query)
  REQUIRE(results[0] == duplicateElement);
  REQUIRE(results[1] == duplicateElement);
}

TEST_CASE("Query vector not in database finds correct neighbors") {
  auto graph = Index<4>();
  graph.insert({0, 0, 0, 0});
  graph.insert({1, 1, 1, 1});
  graph.insert({2, 2, 2, 2});
  graph.insert({10, 10, 10, 10});

  auto queryElement = Index<4>::Element({1.5, 1.5, 1.5, 1.5});
  auto results = graph.findNeighbours(queryElement, 2);

  REQUIRE(results.size() == 2);
  // Should find {1,1,1,1} and {2,2,2,2} as they are closest
  REQUIRE_THAT(results, Catch::Matchers::VectorContains(Index<4>::Element({1, 1, 1, 1})));
  REQUIRE_THAT(results, Catch::Matchers::VectorContains(Index<4>::Element({2, 2, 2, 2})));
}

TEST_CASE("Index handles negative values correctly") {
  auto graph = Index<4>();
  graph.insert({-5, -5, -5, -5});
  graph.insert({5, 5, 5, 5});
  graph.insert({0, 0, 0, 0});

  auto results = graph.findNeighbours({-4, -4, -4, -4}, 1);
  REQUIRE(results.size() == 1);
  REQUIRE(results[0] == Index<4>::Element({-5, -5, -5, -5}));
}

