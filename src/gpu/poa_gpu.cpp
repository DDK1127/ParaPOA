// POA consensus with the DP alignment on the GPU.
//
// Usage: poa_gpu [-k K] [-m M] [-x X] [-g G] [-o out.fa] [--check]
//                [-d GPU] [--score-bits auto|32]
//                [--scheduler auto|static|queue] [--queue-workers N] windows.txt
//
// All windows advance together: in each step, the next K reads of every
// window are aligned on the GPU in one batch (K reads of a window share one
// graph snapshot), then fused into their graphs on the CPU. The output is
// identical to poa_seq with the same K. Exits with code 77 if there is no GPU.
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "driver.hpp"
#include "graph.hpp"
#include "gpu/gpu_align.hpp"
#include "io.hpp"

int main(int argc, char** argv) {
    using poa::Clock;
    using poa::Since;
    poa::Options opt = poa::ParseOptions(argc, argv, "poa_gpu", true);

    try {
        poa::gpu::AlignerOptions gpu_options;
        if (opt.score_bits == 32) gpu_options.score_storage = poa::gpu::ScoreStorage::Int32;
        if (opt.scheduler == "static") gpu_options.scheduling = poa::gpu::Scheduling::Static;
        if (opt.scheduler == "queue") gpu_options.scheduling = poa::gpu::Scheduling::Queue;
        gpu_options.queue_workers = opt.queue_workers;
        poa::gpu::Aligner aligner(opt.device, opt.sc, gpu_options);

        auto t0 = Clock::now();
        std::vector<poa::Window> windows = poa::ReadWindows(opt.in_path);
        double load = Since(t0);

        auto t_run = Clock::now();
        double fuse = 0, sort = 0, consensus = 0;

        t0 = Clock::now();
        std::vector<poa::Graph> graphs(windows.size());
        size_t reads = 0, max_reads = 0;
        for (size_t w = 0; w < windows.size(); ++w) {
            graphs[w].Fuse(windows[w].backbone, {});
            graphs[w].TopoSort();
            reads += windows[w].reads.size();
            max_reads = std::max(max_reads, windows[w].reads.size());
        }
        fuse += Since(t0);

        struct Owner {
            size_t window, read;
        };
        std::vector<poa::gpu::Task> tasks;
        std::vector<Owner> owners;
        int steps = 0;
        for (size_t start = 0; start < max_reads; start += opt.k, ++steps) {
            tasks.clear();
            owners.clear();
            for (size_t w = 0; w < windows.size(); ++w) {
                const auto& rs = windows[w].reads;
                for (size_t r = start; r < std::min(rs.size(), start + opt.k); ++r) {
                    tasks.push_back({&graphs[w], &rs[r]});
                    owners.push_back({w, r});
                }
            }

            std::vector<poa::Alignment> alns = aligner.Align(tasks);

            // Tasks are grouped by window with reads in increasing order, so
            // each window's reads are fused in the same order as on the CPU.
            t0 = Clock::now();
            for (size_t t = 0; t < tasks.size(); ++t) {
                const auto& w = windows[owners[t].window];
                const std::string& read = w.reads[owners[t].read];
                std::vector<int> path = graphs[owners[t].window].Fuse(read, alns[t]);
                if (opt.check) poa::CheckPath(graphs[owners[t].window], read, path, w.id);
            }
            fuse += Since(t0);

            t0 = Clock::now();
            for (size_t t = 0; t < tasks.size(); ++t) {
                if (t > 0 && owners[t].window == owners[t - 1].window) continue;
                poa::Graph& g = graphs[owners[t].window];
                g.TopoSort();
                if (opt.check) poa::CheckGraph(g, windows[owners[t].window].id);
            }
            sort += Since(t0);
        }

        t0 = Clock::now();
        std::vector<std::string> cons(windows.size());
        poa::GraphStats stats;
        for (size_t w = 0; w < windows.size(); ++w) {
            cons[w] = graphs[w].Consensus();
            stats.Add(graphs[w]);
        }
        consensus += Since(t0);
        double run = Since(t_run);

        std::ofstream file;
        if (!opt.out_path.empty()) {
            file.open(opt.out_path);
            if (!file) throw std::runtime_error("cannot write " + opt.out_path);
        }
        std::ostream& out = opt.out_path.empty() ? std::cout : file;
        for (size_t w = 0; w < windows.size(); ++w) out << ">w" << windows[w].id << '\n' << cons[w] << '\n';

        const auto& a = aligner.stats();
        const double align = a.pack + a.h2d + a.kernel + a.d2h + a.unpack;
        std::fprintf(stderr,
                     "windows %zu  reads %zu  k %d  steps %d%s\n"
                     "gpu       %s\n"
                     "load      %8.3f s\n"
                     "align     %8.3f s  (%.1f%%)  %lld tasks in %lld batches\n"
                     "  pack    %8.3f s\n"
                     "  h2d     %8.3f s\n"
                     "  kernel  %8.3f s  %.3g cells, %.1f Mcells/s\n"
                     "  d2h     %8.3f s\n"
                     "  unpack  %8.3f s\n"
                     "fuse      %8.3f s  (%.1f%%)\n"
                     "toposort  %8.3f s  (%.1f%%)\n"
                     "consensus %8.3f s  (%.1f%%)\n"
                     "total     %8.3f s  (excluding load)\n",
                     windows.size(), reads, opt.k, steps, opt.check ? "  (checked)" : "",
                     aligner.DeviceName().c_str(), load, align, 100 * align / run,
                     static_cast<long long>(a.tasks), static_cast<long long>(a.batches), a.pack, a.h2d,
                     a.kernel, static_cast<double>(a.cells), a.cells / a.kernel / 1e6, a.d2h, a.unpack,
                     fuse, 100 * fuse / run, sort, 100 * sort / run, consensus, 100 * consensus / run,
                     run);
        std::fprintf(stderr, "scores    %lld int16 / %lld int32 tasks; peak DP %zu bytes\n",
                     static_cast<long long>(a.tasks16), static_cast<long long>(a.tasks32),
                     a.peak_dp_bytes);
        stats.Print();
        std::fprintf(stderr, "scheduler %s; %lld queued tasks in %lld batches; max workers %d\n",
                     opt.scheduler.c_str(), static_cast<long long>(a.queued_tasks),
                     static_cast<long long>(a.queue_batches), a.max_queue_workers);
    } catch (const poa::gpu::NoGpuError& e) {
        std::fprintf(stderr, "poa_gpu: %s\n", e.what());
        return 77;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "poa_gpu: %s\n", e.what());
        return 1;
    }
    return 0;
}
