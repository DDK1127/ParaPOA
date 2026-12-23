#include "driver.hpp"

#include <cstdio>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace poa {

namespace {

[[noreturn]] void Usage(const char* prog, bool gpu) {
    std::fprintf(stderr,
                 "usage: %s [-k K] [-m M] [-x X] [-g G] [-o out.fa] [--check]%s windows.txt\n"
                 "  -k K      snapshot group size; 1 = standard POA (default 1)\n"
                 "  -m/-x/-g  match / mismatch / gap scores (default 3 / -5 / -4)\n"
                 "  -o FILE   output FASTA (default stdout)\n"
                 "  --check   validate every fused path and graph (slow)\n%s",
                 prog, gpu ? " [-d GPU] [--score-bits auto|32] [--scheduler auto|static|queue]"
                             " [--queue-workers N]" : " [-t THREADS]",
                 gpu ? "  -d GPU    device index (default 0)\n"
                       "  --score-bits auto|32  DP storage; auto uses safe int16, else int32\n"
                       "  --scheduler auto|static|queue  alignment task scheduler (default auto)\n"
                       "  --queue-workers N  cap persistent workers (default CUDA occupancy)\n"
                     : "  -t N      CPU threads, one window per thread (default 1)\n");
    std::exit(2);
}

}  // namespace

Options ParseOptions(int argc, char** argv, const char* prog, bool gpu) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto value = [&]() -> const char* {
            if (i + 1 >= argc) Usage(prog, gpu);
            return argv[++i];
        };
        if (!std::strcmp(a, "-k")) o.k = std::atoi(value());
        else if (!std::strcmp(a, "-m")) o.sc.match = std::atoi(value());
        else if (!std::strcmp(a, "-x")) o.sc.mismatch = std::atoi(value());
        else if (!std::strcmp(a, "-g")) o.sc.gap = std::atoi(value());
        else if (!std::strcmp(a, "-o")) o.out_path = value();
        else if (!std::strcmp(a, "--check")) o.check = true;
        else if (!gpu && !std::strcmp(a, "-t")) {
            char* end = nullptr;
            const long long count = std::strtoll(value(), &end, 10);
            if (*end || count <= 0 || count > INT_MAX) Usage(prog, gpu);
            o.threads = static_cast<int>(count);
        } else if (gpu && !std::strcmp(a, "-d")) o.device = std::atoi(value());
        else if (gpu && !std::strcmp(a, "--score-bits")) {
            const char* bits = value();
            if (!std::strcmp(bits, "auto")) o.score_bits = 0;
            else if (!std::strcmp(bits, "32")) o.score_bits = 32;
            else Usage(prog, gpu);
        } else if (gpu && !std::strcmp(a, "--scheduler")) {
            o.scheduler = value();
            if (o.scheduler != "auto" && o.scheduler != "static" && o.scheduler != "queue")
                Usage(prog, gpu);
        } else if (gpu && !std::strcmp(a, "--queue-workers")) {
            char* end = nullptr;
            const long long count = std::strtoll(value(), &end, 10);
            if (*end || count <= 0 || count > INT_MAX) Usage(prog, gpu);
            o.queue_workers = static_cast<int>(count);
        } else if (a[0] == '-' || !o.in_path.empty()) Usage(prog, gpu);
        else o.in_path = a;
    }
    if (o.in_path.empty() || o.k < 1) Usage(prog, gpu);
    return o;
}

void CheckPath(const Graph& g, const std::string& seq, const std::vector<int>& path, int window) {
    std::string err = g.ValidatePath(seq, path);
    if (!err.empty()) throw std::runtime_error("window " + std::to_string(window) + ": " + err);
}

void CheckGraph(const Graph& g, int window) {
    std::string err = g.Validate();
    if (!err.empty()) throw std::runtime_error("window " + std::to_string(window) + ": " + err);
}

void GraphStats::Add(const Graph& g) {
    ++windows;
    nodes += g.size();
    duplicates += g.CountDuplicateNodes();
}

void GraphStats::Merge(const GraphStats& other) {
    windows += other.windows;
    nodes += other.nodes;
    duplicates += other.duplicates;
}

void GraphStats::Print() const {
    std::fprintf(stderr, "graph     %.1f nodes/window, %lld duplicate nodes (%.2f%%)\n",
                 windows ? double(nodes) / windows : 0.0, static_cast<long long>(duplicates),
                 nodes ? 100.0 * duplicates / nodes : 0.0);
}

}  // namespace poa
