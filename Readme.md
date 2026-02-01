# HNSW Index

A C++ implementation of Hierarchical Navigable Small World (HNSW) graphs for approximate nearest neighbour search, based on the paper ["Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs" by Malkov et al.](https://ieeexplore.ieee.org/document/8594636)

## Overview

HNSW is a graph-based index structure for approximate nearest neighbour search in high-dimensional spaces. It achieves logarithmic search complexity by building a hierarchical graph with links separated across layers, making it highly efficient for vector similarity search applications like semantic search and recommendations.

## Features

- Header-only implementation in modern C++20
- Template-based design for compile-time optimization
- Configurable parameters (dimensionality, layers, neighbourhood size)
- Euclidean distance metric
- Comprehensive test suite

## Building

### Requirements

- CMake 3.28+
- C++20 compatible compiler (clang++ recommended)

### Debug Build

```bash
mkdir build
cd build
cmake -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Debug ..
cmake --build . -j
```

### Release Build

```bash
cmake -DCMAKE_BUILD_TYPE=Release .
cmake --build .
```

## Usage

```cpp
#include "Source/HNSW.hpp"

// Template parameters: Dimensionality, NumberOfLayers, ConstructionNeighbourhoodSize,
//                      NormalizationFactor, PerLayerNeighbours, ConstructionCandidateListSize
using Index = HNSW<128, 4, 16, 0.5f, 8, 100>;

Index index;
index.insert({/* 128-dimensional vector */});

auto neighbours = index.findNeighbours(queryVector, 10);  // Find 10 nearest neighbours
```

## Parameters

| Parameter | Paper Name | Description |
|:----------|:-----------|:------------|
| Dimensionality | - | Number of dimensions per vector |
| NumberOfLayers | L | Depth of the hierarchical index |
| ConstructionNeighbourhoodSize | M_max | Maximum connections per node per layer |
| NormalizationFactor | m_L | Controls layer distribution |

## Testing

```bash
./Tests
```

## Benchmarking

```bash
./Benchmarks
```

## Project Structure

- `Source/HNSW.hpp` - Main HNSW implementation
- `Source/Utilities.hpp` - Utility functions
- `Tests/` - Unit tests using Catch2
- `Benchmarks/` - Performance benchmarks using Google Benchmark
