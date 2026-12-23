// Batched sequence-to-graph alignment on the GPU. Gives exactly the same
// alignments as poa::Align on the CPU. This header has no CUDA types, so it
// can be included from plain C++.
#pragma once

#include <cstddef>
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

enum class ScoreStorage { Auto, Int32 };
enum class Scheduling { Auto, Static, Queue };

struct AlignerOptions {
    // Auto stores safe tables in int16; DP arithmetic remains int32.
    ScoreStorage score_storage = ScoreStorage::Auto;
    // Zero uses 60% of the free device memory. An explicit byte limit is
    // useful for reproducible batching and tests on small memory budgets.
    size_t max_dp_bytes = 0;
    Scheduling scheduling = Scheduling::Auto;
    // Zero selects the number of resident warp workers from CUDA occupancy.
    int queue_workers = 0;
    // Queue staging estimate cap; zero uses a quarter of free device memory.
    size_t max_staging_bytes = 0;
};

struct AlignerStats {
    double pack = 0, h2d = 0, kernel = 0, d2h = 0, unpack = 0;  // seconds
    double batch_sizing = 0, graph_pack = 0, read_pack = 0, task_desc = 0;
    double gpu_used_initial_mib = 0, gpu_used_peak_mib = 0;
    int64_t cells = 0, tasks = 0, batches = 0;
    int64_t tasks16 = 0, tasks32 = 0;
    size_t peak_dp_bytes = 0;  // allocated DP capacity, excluding other buffers
    int64_t queued_tasks = 0, queue_batches = 0;
    int max_queue_workers = 0;
    int resident_queue_workers = 0;  // occupancy ceiling before byte-budget caps
};

class Aligner {
public:
    Aligner(int device, const Scoring& sc, const AlignerOptions& options = {});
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
