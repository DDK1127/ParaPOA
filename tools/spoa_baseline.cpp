// Runs spoa, the SIMD POA library used by Racon, on our window files, as an
// external baseline. It is not part of ParaPOA and is not built by CMake.
//
// Usage: spoa_baseline [-t THREADS] [-o out.fa] windows.txt
//
// Same task as poa_seq with k = 1: global alignment, linear gaps, scores
// 3 / -5 / -4, weight 1 for every read, one window per OpenMP thread. Ties are
// broken differently, so the consensus can differ from ours.
//
// Build (spoa 4.1.4 built in Release mode with -march=native):
//   g++ -O3 -march=native -std=c++17 -fopenmp -Isrc -Ispoa/include
//       tools/spoa_baseline.cpp src/io.cpp spoa/build/lib/libspoa.a -o spoa_baseline
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "io.hpp"
#include "spoa/spoa.hpp"

int main(int argc, char** argv) {
    int threads = 1;
    std::string in, out;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-t" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "-o" && i + 1 < argc) out = argv[++i];
        else in = a;
    }
    if (in.empty() || threads < 1) {
        std::fprintf(stderr, "usage: spoa_baseline [-t THREADS] [-o out.fa] windows.txt\n");
        return 2;
    }
    try {
        const std::vector<poa::Window> windows = poa::ReadWindows(in);
        std::vector<std::string> cons(windows.size());
        size_t longest = 0;
        for (const auto& w : windows) {
            longest = std::max(longest, w.backbone.size());
            for (const auto& r : w.reads) longest = std::max(longest, r.size());
        }
        std::exception_ptr error;
        const auto start = std::chrono::steady_clock::now();
#pragma omp parallel num_threads(threads)
        {
            auto engine = spoa::AlignmentEngine::Create(spoa::AlignmentType::kNW, 3, -5, -4);
            engine->Prealloc(static_cast<std::uint32_t>(longest), 4);
#pragma omp for schedule(dynamic, 1)
            for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(windows.size()); ++i) {
                try {
                    spoa::Graph graph;
                    graph.AddAlignment({}, windows[i].backbone);
                    for (const auto& r : windows[i].reads) {
                        graph.AddAlignment(engine->Align(r, graph), r);
                    }
                    cons[i] = graph.GenerateConsensus();
                } catch (...) {
#pragma omp critical
                    if (!error) error = std::current_exception();
                }
            }
        }
        const double total =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (error) std::rethrow_exception(error);
        if (!out.empty()) {
            std::ofstream f(out);
            for (size_t i = 0; i < windows.size(); ++i) {
                f << ">w" << windows[i].id << '\n' << cons[i] << '\n';
            }
            if (!f) throw std::runtime_error("cannot write " + out);
        }
        std::fprintf(stderr, "windows %zu  threads %d\ntotal     %8.3f s  (excluding load)\n",
                     windows.size(), threads, total);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "spoa_baseline: %s\n", e.what());
        return 1;
    }
    return 0;
}
