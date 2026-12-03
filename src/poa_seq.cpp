// Sequential POA consensus on the CPU, one window at a time.
//
// Usage: poa_seq [-k K] [-m M] [-x X] [-g G] [-o out.fa] [--check] windows.txt
//
// With -k K, groups of K reads are aligned against the same graph before any
// of them is fused (snapshot-parallel POA, run sequentially here). K = 1 is
// standard POA. A timing summary is printed to stderr.
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "align.hpp"
#include "driver.hpp"
#include "graph.hpp"
#include "io.hpp"

namespace {

struct Timers {
    double align = 0, fuse = 0, sort = 0, consensus = 0;
    int64_t cells = 0;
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
        for (const auto& w : windows) {
            reads += w.reads.size();
            out << ">w" << w.id << '\n' << RunWindow(w, opt, tm, stats) << '\n';
        }
        double run = Since(t_run);

        std::fprintf(stderr,
                     "windows %zu  reads %zu  k %d%s\n"
                     "load      %8.3f s\n"
                     "align     %8.3f s  (%.1f%%)  %.3g cells, %.1f Mcells/s\n"
                     "fuse      %8.3f s  (%.1f%%)\n"
                     "toposort  %8.3f s  (%.1f%%)\n"
                     "consensus %8.3f s  (%.1f%%)\n"
                     "total     %8.3f s  (excluding load)\n",
                     windows.size(), reads, opt.k, opt.check ? "  (checked)" : "", load,
                     tm.align, 100 * tm.align / run, static_cast<double>(tm.cells),
                     tm.cells / tm.align / 1e6,
                     tm.fuse, 100 * tm.fuse / run,
                     tm.sort, 100 * tm.sort / run,
                     tm.consensus, 100 * tm.consensus / run, run);
        stats.Print();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "poa_seq: %s\n", e.what());
        return 1;
    }
    return 0;
}
