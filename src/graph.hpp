// POA graph: a DAG where each node is one base and each read is a path.
#pragma once

#include <string>
#include <vector>

namespace poa {

struct Edge {
    int to;
    int weight;  // number of sequences that use this edge
};

struct Node {
    char base;
    std::vector<Edge> out;      // successors
    std::vector<int> in;        // predecessor node ids
    std::vector<int> aligned;   // nodes in the same alignment column (other bases)
};

// One step of an alignment path: node == -1 means the read base is an
// insertion (no graph node); pos == -1 means the graph node is skipped
// (deletion in the read).
struct AlignedPair {
    int node;
    int pos;
};
using Alignment = std::vector<AlignedPair>;

class Graph {
public:
    // Adds a sequence to the graph along `aln` (from Align()). An empty
    // alignment on an empty graph adds the sequence as a simple chain.
    // `aln` may refer to an older version of this graph: nodes and edges are
    // never removed, so every node id in it is still valid.
    // Returns the node of each base of `seq`, i.e. the sequence's path.
    std::vector<int> Fuse(const std::string& seq, const Alignment& aln, int weight = 1);

    // Recomputes the topological order. Call after one or more Fuse() calls
    // and before the next Align().
    void TopoSort();

    // Heaviest-bundle consensus path.
    std::string Consensus() const;

    // Checks the graph structure: edge lists agree in both directions, no
    // self loops or repeated edges, aligned-node columns are symmetric with
    // distinct bases, and the order is topological. Returns an empty string
    // if the graph is valid, otherwise a description of the first problem.
    std::string Validate() const;

    // Checks that `path` (from Fuse) spells `seq` along existing edges.
    // Returns an empty string if it does.
    std::string ValidatePath(const std::string& seq, const std::vector<int>& path) const;

    // Number of nodes that have a duplicate: another node with the same base
    // that shares a predecessor and a successor with it. Snapshot-parallel
    // POA creates these when reads in one group insert the same base.
    int CountDuplicateNodes() const;

    const std::vector<Node>& nodes() const { return nodes_; }
    const std::vector<int>& order() const { return order_; }    // node ids
    const std::vector<int>& rank() const { return rank_; }      // id -> index in order
    int size() const { return static_cast<int>(nodes_.size()); }

private:
    int AddNode(char base);
    void AddEdge(int from, int to, int weight);

    std::vector<Node> nodes_;
    std::vector<int> order_;
    std::vector<int> rank_;
};

}  // namespace poa
