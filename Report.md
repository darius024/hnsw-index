# HNSW Implementation Report

## Context

Vector databases enable similarity search in high-dimensional spaces for semantic search and recommendations. HNSW achieves logarithmic search complexity by building a hierarchical graph with links separated across layers.

## Design Choices

My implementation follows the paper's pseudocode closely. The graph uses `vector<vector<vector<NodeID>>>` where `graph[nodeId][layer]` stores neighbours at each hierarchical level. Vectors provide deterministic iteration order and better cache performance, whilst the algorithm structure guarantees no duplicate edges.

Layer assignment uses a uniform distribution between [0, 1]. The negative logarithm creates an exponential distribution (most nodes at layer 0, exponentially fewer at higher layers). Upper layers are checked first for fast navigation, whilst layer 0 contains all nodes for precise search. The first node's random layer initialises graph height.

Search uses two phases: greedy descent with `ef=1` (single nearest neighbour) quickly navigates to approximate location, then beam search with larger `ef` at layer 0 finds actual nearest neighbours.

Neighbour selection uses two priority queue types: a min-heap for finding k nearest candidates and a max-heap in beam search to keep the ef closest results (with the furthest at the top for efficient pruning). The simple selection (Algorithm 3) just picks the M closest neighbours efficiently. The diversity heuristic (Algorithm 4) is implemented but slower because it checks relative distances between candidates and already-selected neighbours, but performs better on clustered data by ensuring global connectivity.

## Implementation Challenges

Initially, I attempted using `unordered_set` for O(1) operations, but non-deterministic iteration order disrupted Algorithm 2's beam search. Random neighbour exploration broke greedy paths, causing recall to drop from near-perfect to below 50%. This revealed deterministic exploration order is crucial for correctness.

Testing a non-deterministic algorithm was challenging too. HNSW is probabilistic, so initial tests expecting exact counts failed intermittently. I redesigned my extra tests to verify containment of known elements and use thresholds for approximate matches, requiring understanding of probabilistic guarantees.
