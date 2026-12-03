// Sequential POA consensus, one window at a time.
//
// Usage: poa_seq [-k K] [-m M] [-x X] [-g G] [-o out.fa] windows.txt
//
//   -k K  snapshot group size: K reads are aligned against the same graph
//         before any of them is fused. K = 1 is standard POA. (default 1)
//   -m/-x/-g  match / mismatch / gap scores (default 3 / -5 / -4)
//   -o    output FASTA (default: stdout)
//
// A timing summary is printed to stderr.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "align.hpp"
#include "graph.hpp"
#include "io.hpp"

namespace {

using Clock = std::chrono::steady_clock;

struct Timers {
    double align = 0, fuse = 0, sort = 0, consensus = 0;
    int64_t cells = 0;
};

double Since(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

std::string RunWindow(const poa::Window& w, const poa::Scoring& sc, int k, Timers& tm) {
    poa::Graph g;
    g.Fuse(w.backbone, {});
    g.TopoSort();

    std::vector<poa::Alignment> alns;
    for (size_t i = 0; i < w.reads.size(); i += k) {
        const size_t end = std::min(w.reads.size(), i + k);

        auto t = Clock::now();
        alns.clear();
        for (size_t r = i; r < end; ++r) alns.push_back(poa::Align(g, w.reads[r], sc, &tm.cells));
        tm.align += Since(t);

        t = Clock::now();
        for (size_t r = i; r < end; ++r) g.Fuse(w.reads[r], alns[r - i]);
        tm.fuse += Since(t);

        t = Clock::now();
        g.TopoSort();
        tm.sort += Since(t);
    }

    auto t = Clock::now();
    std::string cons = g.Consensus();
    tm.consensus += Since(t);
    return cons;
}

[[noreturn]] void Usage() {
    std::fprintf(stderr, "usage: poa_seq [-k K] [-m M] [-x X] [-g G] [-o out.fa] windows.txt\n");
    std::exit(2);
}

}  // namespace

int main(int argc, char** argv) {
    poa::Scoring sc;
    int k = 1;
    std::string in_path, out_path;

    for (int i = 1; i < argc; ++i) {
        auto value = [&]() -> const char* {
            if (i + 1 >= argc) Usage();
            return argv[++i];
        };
        if (!std::strcmp(argv[i], "-k")) k = std::atoi(value());
        else if (!std::strcmp(argv[i], "-m")) sc.match = std::atoi(value());
        else if (!std::strcmp(argv[i], "-x")) sc.mismatch = std::atoi(value());
        else if (!std::strcmp(argv[i], "-g")) sc.gap = std::atoi(value());
        else if (!std::strcmp(argv[i], "-o")) out_path = value();
        else if (argv[i][0] == '-' || !in_path.empty()) Usage();
        else in_path = argv[i];
    }
    if (in_path.empty() || k < 1) Usage();

    try {
        auto t_load = Clock::now();
        std::vector<poa::Window> windows = poa::ReadWindows(in_path);
        double load = Since(t_load);

        std::ofstream file;
        if (!out_path.empty()) {
            file.open(out_path);
            if (!file) throw std::runtime_error("cannot write " + out_path);
        }
        std::ostream& out = out_path.empty() ? std::cout : file;

        Timers tm;
        size_t reads = 0;
        auto t_run = Clock::now();
        for (const auto& w : windows) {
            reads += w.reads.size();
            out << ">w" << w.id << '\n' << RunWindow(w, sc, k, tm) << '\n';
        }
        double run = Since(t_run);

        std::fprintf(stderr,
                     "windows %zu  reads %zu  k %d\n"
                     "load      %8.3f s\n"
                     "align     %8.3f s  (%.1f%%)  %.3g cells, %.1f Mcells/s\n"
                     "fuse      %8.3f s  (%.1f%%)\n"
                     "toposort  %8.3f s  (%.1f%%)\n"
                     "consensus %8.3f s  (%.1f%%)\n"
                     "total     %8.3f s  (excluding load)\n",
                     windows.size(), reads, k, load,
                     tm.align, 100 * tm.align / run, static_cast<double>(tm.cells),
                     tm.cells / tm.align / 1e6,
                     tm.fuse, 100 * tm.fuse / run,
                     tm.sort, 100 * tm.sort / run,
                     tm.consensus, 100 * tm.consensus / run, run);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "poa_seq: %s\n", e.what());
        return 1;
    }
    return 0;
}
