// POA consensus on the CPU, one window at a time per thread.
//
// Usage: poa_seq [-k K] [-t THREADS] [-m M] [-x X] [-g G] [-o out.fa] [--check] windows.txt
//
// With -k K, groups of K reads are aligned against the same graph before any
// of them is fused (snapshot-parallel POA, run sequentially here). K = 1 is
// standard POA. A timing summary is printed to stderr.
//
// With -t N, OpenMP threads take whole windows dynamically. The output does
// not depend on N. Stage times are then summed over threads; "total" is
// always wall time.
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "align.hpp"
#include "driver.hpp"
#include "graph.hpp"
#include "io.hpp"

namespace {

struct Timers {
    double align = 0, fuse = 0, sort = 0, consensus = 0;
    int64_t cells = 0;

    void Merge(const Timers& o) {
        align += o.align;
        fuse += o.fuse;
        sort += o.sort;
        consensus += o.consensus;
        cells += o.cells;
    }
};

std::string RunWindow(const poa::Window& w, const poa::Options& opt, Timers& tm,
                      poa::GraphStats& stats) {
    using poa::Clock;
    using poa::Since;

    poa::Graph g;
    g.Fuse(w.backbone, {});
    g.TopoSort();

    std::vector<poa::Alignment> alns;
    for (size_t i = 0; i < w.reads.size(); i += opt.k) {
        const size_t end = std::min(w.reads.size(), i + opt.k);

        auto t = Clock::now();
        alns.clear();
        for (size_t r = i; r < end; ++r) alns.push_back(poa::Align(g, w.reads[r], opt.sc, &tm.cells));
        tm.align += Since(t);

        t = Clock::now();
        for (size_t r = i; r < end; ++r) {
            std::vector<int> path = g.Fuse(w.reads[r], alns[r - i]);
            if (opt.check) poa::CheckPath(g, w.reads[r], path, w.id);
        }
        tm.fuse += Since(t);

        t = Clock::now();
        g.TopoSort();
        tm.sort += Since(t);
        if (opt.check) poa::CheckGraph(g, w.id);
    }

    auto t = Clock::now();
    std::string cons = g.Consensus();
    tm.consensus += Since(t);
    stats.Add(g);
    return cons;
}

}  // namespace

int main(int argc, char** argv) {
    using poa::Clock;
    using poa::Since;
    poa::Options opt = poa::ParseOptions(argc, argv, "poa_seq", false);

    try {
#ifndef _OPENMP
        if (opt.threads > 1) throw std::runtime_error("built without OpenMP: only -t 1 is available");
#endif
        auto t_load = Clock::now();
        std::vector<poa::Window> windows = poa::ReadWindows(opt.in_path);
        double load = Since(t_load);

        std::ofstream file;
        if (!opt.out_path.empty()) {
            file.open(opt.out_path);
            if (!file) throw std::runtime_error("cannot write " + opt.out_path);
        }
        std::ostream& out = opt.out_path.empty() ? std::cout : file;

        Timers tm;
        poa::GraphStats stats;
        size_t reads = 0;
        auto t_run = Clock::now();
        std::vector<std::string> cons(windows.size());
        std::exception_ptr error;
#pragma omp parallel num_threads(opt.threads)
        {
            Timers local_tm;
            poa::GraphStats local_stats;
#pragma omp for schedule(dynamic, 1)
            for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(windows.size()); ++i) {
                try {
                    cons[i] = RunWindow(windows[i], opt, local_tm, local_stats);
                } catch (...) {
#pragma omp critical
                    {
                        if (!error) error = std::current_exception();
                    }
                }
            }
#pragma omp critical
            {
                tm.Merge(local_tm);
                stats.Merge(local_stats);
            }
        }
        if (error) std::rethrow_exception(error);
        double run = Since(t_run);
        for (size_t i = 0; i < windows.size(); ++i) {
            reads += windows[i].reads.size();
            out << ">w" << windows[i].id << '\n' << cons[i] << '\n';
        }
        // Percentages are relative to the time available on all threads.
        const double cpu = run * opt.threads;

        std::fprintf(stderr,
                     "windows %zu  reads %zu  k %d  threads %d%s\n"
                     "load      %8.3f s\n"
                     "align     %8.3f s  (%.1f%%)  %.3g cells, %.1f Mcells/s\n"
                     "fuse      %8.3f s  (%.1f%%)\n"
                     "toposort  %8.3f s  (%.1f%%)\n"
                     "consensus %8.3f s  (%.1f%%)\n"
                     "total     %8.3f s  (excluding load)\n",
                     windows.size(), reads, opt.k, opt.threads, opt.check ? "  (checked)" : "", load,
                     tm.align, 100 * tm.align / cpu, static_cast<double>(tm.cells),
                     tm.cells / tm.align / 1e6,
                     tm.fuse, 100 * tm.fuse / cpu,
                     tm.sort, 100 * tm.sort / cpu,
                     tm.consensus, 100 * tm.consensus / cpu, run);
        stats.Print();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "poa_seq: %s\n", e.what());
        return 1;
    }
    return 0;
}
