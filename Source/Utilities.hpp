#pragma once
#include <array>
#include <random>
template <size_t Dimensionality> std::array<float, Dimensionality> generateRandomVector() {
  std::default_random_engine generator;
  std::uniform_real_distribution<float> distribution(0, 32768);
  auto result = std::array<float, Dimensionality>();
  for(auto& it : result) {
    it = distribution(generator);
  }
  return result;
}
