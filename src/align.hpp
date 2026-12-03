// Sequence-to-graph alignment (global, linear gap) by dynamic programming.
#pragma once

#include <cstdint>
#include <string>

#include "graph.hpp"

namespace poa {

// Racon's default scores.
struct Scoring {
    int match = 3;
    int mismatch = -5;
    int gap = -4;
};

// Aligns `seq` to `graph` (which must be topologically sorted). Returns an
// empty alignment if the graph is empty. If `cells` is given, the number of
// DP cells computed is added to it.
Alignment Align(const Graph& graph, const std::string& seq, const Scoring& sc,
                int64_t* cells = nullptr);

}  // namespace poa
