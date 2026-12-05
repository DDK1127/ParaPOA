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
                                        {-1, -3, -2}};
        size_t checked = 0;
        for (const auto& scoring : scorings) {
            poa::gpu::Aligner aligner(0, scoring);
            const auto got = aligner.Align(tasks);
            for (size_t t = 0; t < tasks.size(); ++t) {
                const auto expected = poa::Align(*tasks[t].graph, *tasks[t].read, scoring);
                if (!Equal(got[t], expected)) {
                    std::fprintf(stderr,
                                 "FAIL task %zu: nodes=%d length=%zu scores=%d/%d/%d\n",
                                 t, tasks[t].graph->size(), tasks[t].read->size(),
                                 scoring.match, scoring.mismatch, scoring.gap);
                    return 1;
                }
                ++checked;
            }
        }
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
