// Compare complete GPU traceback paths to CPU paths, including ties, DAG
// branches and read lengths on either side of warp/tile boundaries.
#include <algorithm>
#include <cstdio>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include "align.hpp"
#include "gpu/gpu_align.hpp"
#include "graph.hpp"

namespace {

std::string RandomSequence(int length, std::mt19937& rng) {
    std::string result;
    for (int i = 0; i < length; ++i) result.push_back("ACGT"[rng() % 4]);
    return result;
}

bool Equal(const poa::Alignment& a, const poa::Alignment& b) {
    return a.size() == b.size() &&
           std::equal(a.begin(), a.end(), b.begin(), [](const auto& x, const auto& y) {
               return x.node == y.node && x.pos == y.pos;
           });
}

bool CheckPaths(poa::gpu::Aligner& aligner, const std::vector<poa::gpu::Task>& tasks,
                const poa::Scoring& scoring, size_t& checked) {
    const auto got = aligner.Align(tasks);
    for (size_t t = 0; t < tasks.size(); ++t) {
        const auto expected = poa::Align(*tasks[t].graph, *tasks[t].read, scoring);
        if (!Equal(got[t], expected)) {
            std::fprintf(stderr, "FAIL task %zu: nodes=%d length=%zu scores=%d/%d/%d\n",
                         t, tasks[t].graph->size(), tasks[t].read->size(),
                         scoring.match, scoring.mismatch, scoring.gap);
            return false;
        }
        ++checked;
    }
    return true;
}

bool Require(bool condition, const char* message) {
    if (!condition) std::fprintf(stderr, "FAIL: %s\n", message);
    return condition;
}

}  // namespace

int main() {
    try {
        std::mt19937 rng(89173);
        std::vector<poa::Graph> graphs(5);
        for (int i = 0; i < 3; ++i) {
            graphs[i].Fuse(RandomSequence((1 << (2 * i + 3)) + 1, rng), {});
            graphs[i].TopoSort();
        }
        graphs[3].Fuse(std::string(65, 'A'), {});  // many equally scoring paths
        graphs[3].TopoSort();

        const std::string backbone = RandomSequence(97, rng);
        graphs[4].Fuse(backbone, {});
        graphs[4].TopoSort();
        for (int i = 0; i < 6; ++i) {
            std::string read = backbone;
            read.erase(7 + i * 3, 1 + i % 3);
            read.insert(31 + i, "AC");
            read[64 + i] = "ACGT"[i % 4];
            graphs[4].Fuse(read, poa::Align(graphs[4], read, {}));
            graphs[4].TopoSort();
        }
        if (!graphs[4].Validate().empty()) {
            std::fprintf(stderr, "invalid branched test graph\n");
            return 1;
        }

        const int lengths[] = {0,   1,   2,   15,  16,  17,  30,  31,  32,  33,
                               62,  63,  64,  65,  126, 127, 128, 129, 254, 255,
                               256, 257, 510, 511, 512, 513, 1023, 1024, 1025};
        std::vector<std::string> reads;
        reads.reserve(graphs.size() * (std::size(lengths) + 1));
        std::vector<poa::gpu::Task> tasks;
        for (size_t g = 0; g < graphs.size(); ++g) {
            for (int length : lengths) {
                reads.push_back(g == 3 ? std::string(length, 'A') : RandomSequence(length, rng));
                tasks.push_back({&graphs[g], &reads.back()});
            }
            // Reusing a graph in a batch is also how snapshot k > 1 works.
            reads.push_back(backbone);
            tasks.push_back({&graphs[g], &reads.back()});
        }

        const poa::Scoring scorings[] = {{3, -5, -4}, {1, -1, -1}, {5, -7, -2},
                                        {0, 0, 0},   {2, -3, 0},  {3, -5, 1},
                                        {-1, -3, -2}, {1000, -5000, -4000}};
        size_t checked = 0;
        for (const auto& scoring : scorings) {
            for (auto storage : {poa::gpu::ScoreStorage::Auto, poa::gpu::ScoreStorage::Int32}) {
                poa::gpu::Aligner aligner(0, scoring, {storage});
                if (!CheckPaths(aligner, tasks, scoring, checked)) return 1;
                const int64_t expected16 = storage == poa::gpu::ScoreStorage::Auto &&
                                           scoring.match != 1000 ? tasks.size() : 0;
                if (!Require(aligner.stats().tasks16 == expected16 &&
                             aligner.stats().tasks32 == static_cast<int64_t>(tasks.size()) - expected16,
                             "normal scores use int16; large scores and forced int32 use int32"))
                    return 1;
            }
        }

        // Queue execution reorders heterogeneous tasks and reuses a small
        // number of DP slots. Exercise both score formats and counter reset.
        for (auto storage : {poa::gpu::ScoreStorage::Auto, poa::gpu::ScoreStorage::Int32}) {
            for (int workers : {1, 3, 0}) {
                poa::gpu::Aligner queued(0, {}, {storage, 0, poa::gpu::Scheduling::Queue, workers});
                if (!CheckPaths(queued, tasks, {}, checked) ||
                    !CheckPaths(queued, tasks, {}, checked) ||
                    !Require(queued.stats().queued_tasks == 2 * static_cast<int64_t>(tasks.size()),
                             "queue executes every task on every call") ||
                    !Require(workers == 0 || queued.stats().max_queue_workers <= workers,
                             "queue respects the requested worker cap")) return 1;
            }
        }

        // Cross the conservative int16 bound, then switch back to compact
        // storage. The 10,000-base case also has a score below INT16_MIN.
        poa::Graph small;
        small.Fuse("A", {});
        small.TopoSort();
        const std::vector<std::string> boundary_reads = {
            "A", std::string(6552, 'A'), std::string(6553, 'A'), "CCC", std::string(10000, 'G'), ""};
        std::vector<poa::gpu::Task> boundary_tasks;
        for (const auto& read : boundary_reads) boundary_tasks.push_back({&small, &read});
        poa::gpu::Aligner mixed(0, {});
        if (!CheckPaths(mixed, boundary_tasks, {}, checked) ||
            !Require(mixed.stats().tasks16 == 4 && mixed.stats().tasks32 == 2,
                     "mixed batches fall back to int32 and return to int16")) return 1;
        poa::gpu::Aligner mixed_queue(0, {}, {poa::gpu::ScoreStorage::Auto, 0,
                                             poa::gpu::Scheduling::Queue, 3});
        if (!CheckPaths(mixed_queue, boundary_tasks, {}, checked) ||
            !Require(mixed_queue.stats().tasks16 == 4 && mixed_queue.stats().tasks32 == 2,
                     "sorted queue preserves mixed-precision output ordering")) return 1;

        // A matching path scores 40,000, above INT16_MAX.
        poa::Graph positive;
        const std::string same(400, 'A');
        positive.Fuse(same, {});
        positive.TopoSort();
        const poa::Scoring high{100, -200, -40};
        poa::gpu::Aligner overflow(0, high);
        if (!CheckPaths(overflow, {{&positive, &same}}, high, checked) ||
            !Require(overflow.stats().tasks32 == 1, "positive score overflow uses int32")) return 1;
        poa::gpu::Aligner overflow_queue(0, high, {poa::gpu::ScoreStorage::Auto, 0,
                                                  poa::gpu::Scheduling::Queue, 3});
        if (!CheckPaths(overflow_queue, {{&positive, &same}}, high, checked) ||
            !Require(overflow_queue.stats().tasks32 == 1 && overflow_queue.stats().queued_tasks == 1,
                     "queued positive overflow uses the int32 worker kernel")) return 1;

        // A byte budget fitting three int16 tables fits just one int32 table.
        // This checks both precision-aware batching and actual allocation.
        poa::Graph budget_graph;
        const std::string budget_read(33, 'A');
        budget_graph.Fuse(budget_read, {});
        budget_graph.TopoSort();
        const std::vector<poa::gpu::Task> budget_tasks(6, {&budget_graph, &budget_read});
        const size_t table16 = 34 * 34 * sizeof(int16_t);
        poa::gpu::Aligner automatic_queue(0, {});
        const size_t task_count = 2 * static_cast<size_t>(automatic_queue.stats().resident_queue_workers) + 1;
        const std::vector<poa::gpu::Task> many_tasks(task_count, {&budget_graph, &budget_read});
        if (!Require(automatic_queue.Align({}).empty(), "empty queue returns no alignments") ||
            !CheckPaths(automatic_queue, many_tasks, {}, checked) ||
            !Require(automatic_queue.stats().queued_tasks == static_cast<int64_t>(many_tasks.size()),
                     "automatic scheduling queues task sets larger than resident capacity")) return 1;
        const std::string outlier_read(1025, 'A');
        auto outlier_tasks = many_tasks;
        outlier_tasks.push_back({&graphs[2], &outlier_read});
        poa::gpu::Aligner outlier_auto(0, {});
        if (!CheckPaths(outlier_auto, outlier_tasks, {}, checked) ||
            !Require(outlier_auto.stats().queued_tasks == 0,
                     "automatic scheduling avoids an oversized pool caused by one outlier")) return 1;
        for (auto storage : {poa::gpu::ScoreStorage::Auto, poa::gpu::ScoreStorage::Int32}) {
            poa::gpu::Aligner pool(0, {}, {storage, 3 * table16, poa::gpu::Scheduling::Queue});
            if (!CheckPaths(pool, budget_tasks, {}, checked) ||
                !Require(pool.stats().batches == 1 && pool.stats().peak_dp_bytes <= 3 * table16,
                         "queue reuses bounded DP slots across the whole task group")) return 1;
        }
        poa::gpu::Aligner staged(0, {}, {poa::gpu::ScoreStorage::Auto, 0,
                                        poa::gpu::Scheduling::Queue, 3, 2048});
        if (!CheckPaths(staged, budget_tasks, {}, checked) ||
            !Require(staged.stats().batches == 3 && staged.stats().queued_tasks == 6,
                     "staging-limited queue resets its counter across multiple batches")) return 1;
        bool rejected_staging = false;
        try {
            poa::gpu::Aligner too_small(0, {}, {poa::gpu::ScoreStorage::Auto, 0,
                                               poa::gpu::Scheduling::Queue, 1, 1});
            too_small.Align(budget_tasks);
        } catch (const std::runtime_error&) { rejected_staging = true; }
        if (!Require(rejected_staging, "an undersized staging budget is rejected")) return 1;
        bool rejected_dp = false;
        try {
            poa::gpu::Aligner too_small(0, {}, {poa::gpu::ScoreStorage::Auto, 1,
                                               poa::gpu::Scheduling::Queue, 1});
            too_small.Align(budget_tasks);
        } catch (const std::runtime_error&) { rejected_dp = true; }
        if (!Require(rejected_dp, "an undersized queue DP budget is rejected")) return 1;
        size_t compact_peak = 0;
        for (auto storage : {poa::gpu::ScoreStorage::Auto, poa::gpu::ScoreStorage::Int32}) {
            const bool compact = storage == poa::gpu::ScoreStorage::Auto;
            poa::gpu::Aligner limited(0, {}, {storage, 3 * table16});
            if (!CheckPaths(limited, budget_tasks, {}, checked) ||
                !Require(limited.stats().batches == (compact ? 2 : 6) &&
                         limited.stats().peak_dp_bytes <= 3 * table16,
                         "batches respect the byte budget for both precisions")) return 1;
            poa::gpu::Aligner unlimited(0, {}, {storage});
            if (!CheckPaths(unlimited, budget_tasks, {}, checked)) return 1;
            if (compact) compact_peak = unlimited.stats().peak_dp_bytes;
            else if (!Require(unlimited.stats().peak_dp_bytes == 2 * compact_peak,
                              "int16 allocates half the DP bytes for the same tasks")) return 1;
        }
        // An odd number of logical columns needs one padding cell per row.
        // The allocation/batching calculation must include those cells too.
        const std::string odd_columns_read(32, 'A');
        const std::vector<poa::gpu::Task> padded_tasks(6, {&budget_graph, &odd_columns_read});
        poa::gpu::Aligner padded(0, {}, {poa::gpu::ScoreStorage::Auto, 3 * table16});
        if (!CheckPaths(padded, padded_tasks, {}, checked) ||
            !Require(padded.stats().batches == 2 && padded.stats().peak_dp_bytes == 3 * table16,
                     "padded int16 rows are included in the byte budget")) return 1;
        std::printf("PASS: %zu complete GPU/CPU alignment paths match\n", checked);
    } catch (const poa::gpu::NoGpuError& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 77;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "GPU alignment test: %s\n", e.what());
        return 1;
    }
    return 0;
}
