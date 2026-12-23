// Batched sequence-to-graph alignment on the GPU. Gives exactly the same
// alignments as poa::Align on the CPU. This header has no CUDA types, so it
// can be included from plain C++.
#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "align.hpp"
#include "graph.hpp"

namespace poa::gpu {

// Thrown when no usable GPU is present.
struct NoGpuError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// One alignment: `read` against `graph` (topologically sorted). Tasks that
// point to the same graph share one copy of it on the GPU; this is how the
// reads of a snapshot group are aligned against the same graph.
struct Task {
    const Graph* graph;
    const std::string* read;
};

struct AlignerStats {
    double pack = 0, h2d = 0, kernel = 0, d2h = 0, unpack = 0;  // seconds
    double batch_sizing = 0, graph_pack = 0, read_pack = 0, task_desc = 0;
    double gpu_used_initial_mib = 0, gpu_used_peak_mib = 0;
    int64_t cells = 0, tasks = 0, batches = 0;
};

class Aligner {
public:
    Aligner(int device, const Scoring& sc);
    ~Aligner();
    Aligner(const Aligner&) = delete;
    Aligner& operator=(const Aligner&) = delete;

    // Aligns every task; the result has one alignment per task, in order.
    // Tasks are split into batches that fit in the GPU's free memory.
    std::vector<Alignment> Align(const std::vector<Task>& tasks);

    const AlignerStats& stats() const { return stats_; }
    std::string DeviceName() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    AlignerStats stats_;
};

}  // namespace poa::gpu
