#include <cassert>
#include <cmath>

#include <array>
#include <queue>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace std;

using NodeID = size_t;
using MinPriorityQueue = std::priority_queue<
    pair<float, NodeID>, std::vector<pair<float, NodeID>>, decltype([](auto left, auto right) {
      return left.first > right.first;
    })>; // keeps the least element at the root
using MaxPriorityQueue = std::priority_queue<pair<float, NodeID>>;


/* Template Parameters:
 * Dimensionality (d): Number of values/dimension of each element in the index
 * NumberOfLayers (L): Depth of the Index
 * ConstructionNeighbourhoodSize (Mmax): Maximum number of connections between two nodes in the layer
 * NormalizationFactor (mL): Ratio of sizes of two adjacent layers
 * NumberOfPerLayerNeighboursToConsider (M): Number of neighbours to consider for each layer
 * ConstructionCandidateListSize (efConstruction): Number of connections to consider for construction
 */
template <size_t Dimensionality, size_t NumberOfLayers, size_t ConstructionNeighbourhoodSize,
          float NormalizationFactor, size_t NumberOfPerLayerNeighboursToConsider,
          size_t ConstructionCandidateListSize>
class HNSW {

public:
  using Element = array<float, Dimensionality>;
  
  // Search parameters from paper
  static constexpr size_t GREEDY_SEARCH_EF = 1;
  static constexpr size_t MIN_SEARCH_EF = 50;

  HNSW() : enterPoint(0), maxLayer(0), numberOfElements(0) {
    // Seed the random number generator
    rng.seed(std::random_device{}());
  }

  /** Insert a new element into the HNSW graph structure */
  void insert(Element in) {
    // Store new element and initialise its graph structure
    NodeID newNodeId = numberOfElements;
    elements.push_back(in);
    graph.push_back(vector<vector<NodeID>>(NumberOfLayers));
    numberOfElements++;

    // Handle first insertion: set as enter-point and establish initial max layer
    if (numberOfElements == 1) {
      enterPoint = newNodeId;
      maxLayer = selectRandomLayer();
      return;
    }

    // Line 1: W <- empty set (list for currently found nearest elements)
    vector<NodeID> W;
    // Line 2: ep <- get enter-point for hnsw
    NodeID ep = enterPoint;
    // Line 3: L <- level of ep (top layer for hnsw)
    size_t L = maxLayer;
    // Line 4: l <- floor(-ln(unif(0..1)) * mL) (new element's level)
    size_t l = selectRandomLayer();

    // Lines 5-7: "Zoom-out" phase - descend from L to l+1 with greedy search (ef=1)
    for (size_t lc = L; lc > l; lc--) {
      // Line 6: W <- SEARCH-LAYER(q, ep, ef=1, lc)
      W = searchLayer(in, ep, GREEDY_SEARCH_EF, lc);
      // Line 7: ep <- get the nearest element from W to q
      ep = getNearestElement(W, in);
    }

    // Lines 8-17: "Zoom-in" phase - insert and connect at layers from min(L,l) down to 0
    for (size_t lc = (L < l ? L : l) + 1; lc-- > 0; ) {
      // Line 9: W <- SEARCH-LAYER(q, ep, efConstruction, lc)
      W = searchLayer(in, ep, ConstructionCandidateListSize, lc);
      // Line 10: neighbours <- SELECT-NEIGHBOURS(q, W, M, lc)
      vector<NodeID> neighbours = selectNeighboursSimple(newNodeId, W, NumberOfPerLayerNeighboursToConsider);
      
      // Line 11: add bidirectional connections from neighbours to q at layer lc
      for (auto neighbour : neighbours) {
        addBidirectionalConnection(newNodeId, neighbour, lc);
      }

      // Lines 12-16: shrink connections if needed
      for (auto e : neighbours) {
        // Line 13: eConn <- neighbourhood(e) at layer lc
        const vector<NodeID>& eConn = neighbourhood(e, lc);
        // Line 14: if |eConn| > Mmax
        if (eConn.size() > ConstructionNeighbourhoodSize) {
          // Line 15: eNewConn <- SELECT-NEIGHBOURS(e, eConn, Mmax, lc)
          vector<NodeID> eNewConn = selectNeighboursSimple(e, eConn, ConstructionNeighbourhoodSize);
          // Line 16: set neighbourhood(e) at layer lc to eNewConn
          setNeighbourhood(e, eNewConn, lc);
        }
      }

      // Line 17: ep <- W
      ep = getNearestElement(W, in);
    }

    // Lines 18-19: if l > L, set enter-point for hnsw to q
    if (l > L) {
      enterPoint = newNodeId;
      maxLayer = l;
    }
  }

  /** Return the number of elements in the index */
  size_t size() const {
    return numberOfElements;
  }

  /** Find k approximate nearest neighbours for a query vector */
  vector<Element> findNeighbours(Element origin, size_t numberOfNeighbours) { 
    // Handle edge cases: empty graph or K=0
    if (numberOfElements == 0 || numberOfNeighbours == 0) {
      return {};
    }

    // Line 1: W <- empty set (set for the current nearest elements)
    vector<NodeID> W;
    // Line 2: ep <- get enter-point for hnsw
    NodeID ep = enterPoint;
    // Line 3: L <- level of ep (top layer for hnsw)
    size_t L = maxLayer;

    // Lines 4-6: "Zoom-out" phase - greedy search from L down to 1 with ef=1
    for (size_t lc = L + 1; lc-- > 1; ) {
      // Line 5: W <- SEARCH-LAYER(q, ep, ef=1, lc)
      W = searchLayer(origin, ep, GREEDY_SEARCH_EF, lc);
      // Line 6: ep <- get nearest element from W to q
      ep = getNearestElement(W, origin);
    }

    // Line 7: W <- SEARCH-LAYER(q, ep, ef, lc=0)
    // Use adaptive ef: at least numberOfNeighbours, but minimum MIN_SEARCH_EF for quality
    size_t ef = (numberOfNeighbours > MIN_SEARCH_EF ? numberOfNeighbours : MIN_SEARCH_EF);
    W = searchLayer(origin, ep, ef, 0);
    
    // Line 8: return K nearest elements from W to q
    return kNearestElements(W, origin, numberOfNeighbours);
  }

private:
  // Elements of the graph
  vector<Element> elements;
  // Graph structure: graph[nodeId][layer] = vector of neighbour NodeIDs
  // Using vector for simplicity and deterministic iteration order
  vector<vector<vector<NodeID>>> graph;
  // Entry point of the graph
  NodeID enterPoint;
  // Maximum layer of the graph
  size_t maxLayer;
  // Number of elements in the graph
  size_t numberOfElements;
  // Random number generator
  std::mt19937 rng;

  /** Randomly select layer for new node using exponential distribution */
  size_t selectRandomLayer() {
    // Generate uniformly distributed random number between 0 and 1
    std::uniform_real_distribution<float> distribution(0.0, 1.0);
    float randomNumber = distribution(rng);
    // Apply exponential transformation: -ln(unif(0..1)) * mL
    float level = -log(randomNumber) * NormalizationFactor;
    // Floor to get integer layer
    size_t layer = floor(level);
    // Cap at maximum allowed layer
    return (layer < NumberOfLayers - 1 ? layer : NumberOfLayers - 1);
  }

  /** Core search primitive: beam search in a single layer to find ef nearest neighbours */
  vector<NodeID> searchLayer(const Element& q, NodeID ep, size_t ef, size_t lc) {
    // Line 1: v <- ep (set of visited elements)
    unordered_set<NodeID> v;
    // Line 2: C <- ep (set of candidates, min-heap by distance to q)
    MinPriorityQueue C;
    // Line 3: W <- ep (dynamic list of found nearest neighbours, max-heap by distance to q)
    MaxPriorityQueue W;

    // Initialise v, C, and W with entry point
    float dist = distance(elements[ep], q);
    v.insert(ep);
    C.push({dist, ep});
    W.push({dist, ep});

    // Line 4: while |C| > 0
    while (!C.empty()) {
      // Line 5: c <- extract nearest element from C to q
      auto [currentDist, c] = C.top();
      C.pop();

      // Line 6: f <- get furthest element from W to q
      // Line 7: if distance(c,q) > distance(f,q)
      if (currentDist > W.top().first) {
        // Line 8: break (all elements in W are evaluated)
        break;
      }

      // Line 9: for each e in neighbourhood(c) at layer lc
      for (auto e : neighbourhood(c, lc)) {
        // Line 10: if e not in v
        if (!v.contains(e)) {
          // Line 11: v <- v union {e}
          v.insert(e);
          float eDist = distance(elements[e], q);
          // Line 12: f <- get furthest element from W to q
          float fDist = W.top().first;

          // Line 13: if distance(e,q) < distance(f,q) or |W| < ef
          if (eDist < fDist || W.size() < ef) {
            // Line 14: C <- C union {e}
            C.push({eDist, e});
            // Line 15: W <- W union {e}
            W.push({eDist, e});
            // Line 16-17: if |W| > ef, remove furthest element from W to q
            if (W.size() > ef) {
              W.pop();
            }
          }
        }
      }
    }

    // Line 18: return W
    vector<NodeID> result;
    while (!W.empty()) {
      result.push_back(W.top().second);
      W.pop();
    }
    return result;
  }

  /** Returns the neighbours of a node at a specific layer */
  const vector<NodeID>& neighbourhood(NodeID nodeId, size_t layer) const {
    return graph[nodeId][layer];
  }

  /** Calculate Euclidean distance between two elements */
  float distance(const Element& a, const Element& b) const {
    float sum = 0.0f;
    for (size_t i = 0; i < Dimensionality; i++) {
      float diff = a[i] - b[i];
      sum += diff * diff;
    }
    return sqrt(sum);
  }

  /** Select k nearest NodeIDs from candidates to query, optionally skipping one node */
  vector<NodeID> selectKNearestNodes(const vector<NodeID>& candidates, const Element& query, 
                                      size_t k, NodeID skipNode = SIZE_MAX) const {
    MinPriorityQueue minHeap;
    
    for (NodeID candidate : candidates) {
      if (candidate != skipNode) {
        float dist = distance(elements[candidate], query);
        minHeap.push({dist, candidate});
      }
    }
    
    vector<NodeID> result;
    size_t count = (k < minHeap.size() ? k : minHeap.size());
    result.reserve(count);
    
    for (size_t i = 0; i < count; i++) {
      result.push_back(minHeap.top().second);
      minHeap.pop();
    }
    
    return result;
  }

  /** Select M nearest neighbours from candidates using simple closest-first heuristic */
  vector<NodeID> selectNeighboursSimple(NodeID q, const vector<NodeID>& C, size_t M) {
    return selectKNearestNodes(C, elements[q], M, q);
  }

  /** Connect two nodes bidirectionally at a specific layer */
  void addBidirectionalConnection(NodeID a, NodeID b, size_t layer) {
    // No duplicate checking needed - algorithm guarantees single insertion per edge
    graph[a][layer].push_back(b);
    graph[b][layer].push_back(a);
  }

  /** Replace node's neighbour list with a pruned list (maintaining bidirectional consistency) */
  void setNeighbourhood(NodeID nodeId, const vector<NodeID>& newNeighbours, size_t layer) {
    // Using sets would make the complexity of this function constant,
    // but we would lose the deterministic iteration order
    // Could still maintain a separate set and check for tumbstone edges

    // Save old neighbours
    vector<NodeID> oldNeighbours = graph[nodeId][layer];
    // Set new neighbours
    graph[nodeId][layer] = newNeighbours;
    
    // Remove nodeId from old neighbours that are no longer connected
    for (NodeID old : oldNeighbours) {
      vector<NodeID>& neighbours = graph[old][layer];
      vector<NodeID> filtered;
      for (NodeID node : neighbours) {
        if (node != nodeId) {
          filtered.push_back(node);
        }
      }
      neighbours = filtered;
    }
    
    // Add nodeId to new neighbours (bidirectional consistency)
    for (NodeID neighbour : newNeighbours) {
      graph[neighbour][layer].push_back(nodeId);
    }
  }

  /** Find the closest node to query from a set of nodes */
  NodeID getNearestElement(const vector<NodeID>& nodes, const Element& query) const {
    if (nodes.empty()) return enterPoint;
    
    NodeID nearest = nodes[0];
    float minDist = distance(elements[nearest], query);
    
    for (size_t i = 1; i < nodes.size(); i++) {
      float dist = distance(elements[nodes[i]], query);
      if (dist < minDist) {
        minDist = dist;
        nearest = nodes[i];
      }
    }
    return nearest;
  }

  /** Convert NodeIDs to Elements and return k nearest to query */
  vector<Element> kNearestElements(const vector<NodeID>& nodes, const Element& query, size_t k) const {
    vector<NodeID> nearestNodes = selectKNearestNodes(nodes, query, k);
    
    vector<Element> result;
    result.reserve(nearestNodes.size());
    for (NodeID node : nearestNodes) {
      result.push_back(elements[node]);
    }
    
    return result;
  }

  /** Select M diverse neighbours using heuristic for better graph quality (commented - alternative to Algorithm 3) */
  vector<NodeID> selectNeighboursHeuristic(NodeID q, const vector<NodeID>& C, size_t M, size_t lc, 
                                           bool extendCandidates = false, 
                                           bool keepPrunedConnections = true) {
    // Line 1: R <- empty set
    vector<NodeID> R;
    
    // Line 2: W <- C (working queue for the candidates)
    MinPriorityQueue W;
    unordered_set<NodeID> WSet;
    
    // Add all candidates to W
    for (NodeID candidate : C) {
      float dist = distance(elements[q], elements[candidate]);
      W.push({dist, candidate});
      WSet.insert(candidate);
    }
    
    // Lines 3-7: if extendCandidates, extend candidates by their neighbours
    if (extendCandidates) {
      // Line 4: for each e in C
      for (NodeID e : C) {
        // Line 5: for each eadj in neighbourhood(e) at layer lc
        for (NodeID eadj : neighbourhood(e, lc)) {
          // Line 6-7: if eadj not in W, add it
          if (WSet.count(eadj) == 0) {
            float dist = distance(elements[q], elements[eadj]);
            W.push({dist, eadj});
            WSet.insert(eadj);
          }
        }
      }
    }
    
    // Line 8: Wd <- empty set (queue for the discarded candidates)
    MinPriorityQueue Wd;
    
    // Lines 9-14: while |W| > 0 and |R| < M
    while (!W.empty() && R.size() < M) {
      // Line 10: e <- extract nearest element from W to q
      auto [dist, e] = W.top();
      W.pop();
      
      // Line 11: if e is closer to q compared to any element from R
      bool closer = true;
      if (!R.empty()) {
        float distToQ = distance(elements[q], elements[e]);
        for (NodeID r : R) {
          if (distance(elements[e], elements[r]) < distToQ) {
            closer = false;
            break;
          }
        }
      }
      
      if (closer) {
        // Line 12: R <- R union {e}
        R.push_back(e);
      } else {
        // Line 14: Wd <- Wd union {e}
        Wd.push({dist, e});
      }
    }
    
    // Lines 15-17: if keepPrunedConnections, add some discarded connections from Wd
    if (keepPrunedConnections) {
      // Line 16-17: while |Wd| > 0 and |R| < M
      while (!Wd.empty() && R.size() < M) {
        R.push_back(Wd.top().second);
        Wd.pop();
      }
    }
    
    // Line 18: return R
    return R;
  }
};
