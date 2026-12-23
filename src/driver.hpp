// Shared command-line handling, checks and statistics for the POA drivers
// (poa_seq on the CPU, poa_gpu on the GPU).
#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include "align.hpp"
#include "graph.hpp"

namespace poa {

struct Options {
    Scoring sc;
    int k = 1;             // snapshot group size
    bool check = false;    // validate every graph and fused path
    int threads = 1;       // CPU threads, one window per thread (poa_seq only)
    int device = 0;        // GPU to use (poa_gpu only)
    int score_bits = 0;    // GPU DP storage: 0 = auto (safe int16), 32 = int32
    std::string scheduler = "auto";
    int queue_workers = 0;
    std::string in_path, out_path;
};

// Parses: [-k K] [-m M] [-x X] [-g G] [-o out.fa] [--check] [-d GPU] windows.txt
// CPU mode also accepts -t THREADS. GPU mode also accepts -d GPU, --score-bits auto|32,
// --scheduler auto|static|queue and --queue-workers N.
// Exits with a usage message on bad input.
Options ParseOptions(int argc, char** argv, const char* prog, bool gpu);

// Throws std::runtime_error naming the window if the fused path or the graph
// is invalid.
void CheckPath(const Graph& g, const std::string& seq, const std::vector<int>& path, int window);
void CheckGraph(const Graph& g, int window);

struct GraphStats {
    int64_t windows = 0, nodes = 0, duplicates = 0;
    void Add(const Graph& g);
    void Merge(const GraphStats& other);
    void Print() const;  // to stderr
};

using Clock = std::chrono::steady_clock;
inline double Since(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

}  // namespace poa
