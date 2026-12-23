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
#include <cstddef>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "driver.hpp"
#include "graph.hpp"
#include "gpu/gpu_align.hpp"
#include "io.hpp"

#if defined(PARAPOA_WINDOW_DIAGNOSTICS) || defined(PARAPOA_PARALLEL_CONSENSUS)
#include <omp.h>
#endif
#ifdef PARAPOA_WINDOW_DIAGNOSTICS
#include <time.h>

// Each worker writes its own cache line so the timer cannot create false sharing.
struct alignas(64) ThreadSeconds {
    double value = 0;
    double cpu = 0;
};

double ThreadCpuNow() {
    timespec ts{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0)
        throw std::runtime_error("thread CPU clock unavailable");
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}
#endif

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
#ifdef PARAPOA_PROFILE_STAGES
        double task_build = 0, consensus_gen = 0, graph_stats = 0;
#endif

        t0 = Clock::now();
        std::vector<poa::Graph> graphs(windows.size());
        size_t reads = 0, max_reads = 0;
#ifdef PARAPOA_PARALLEL_INIT
        std::exception_ptr init_error;
#pragma omp parallel for schedule(dynamic, 1) reduction(+:reads) reduction(max:max_reads)
        for (std::ptrdiff_t wi = 0; wi < static_cast<std::ptrdiff_t>(windows.size()); ++wi) {
            try {
                const size_t w = static_cast<size_t>(wi);
                graphs[w].Fuse(windows[w].backbone, {});
                graphs[w].TopoSort();
                reads += windows[w].reads.size();
                max_reads = std::max(max_reads, windows[w].reads.size());
            } catch (...) {
#pragma omp critical
                {
                    if (!init_error) init_error = std::current_exception();
                }
            }
        }
        if (init_error) std::rethrow_exception(init_error);
#else
        for (size_t w = 0; w < windows.size(); ++w) {
            graphs[w].Fuse(windows[w].backbone, {});
            graphs[w].TopoSort();
            reads += windows[w].reads.size();
            max_reads = std::max(max_reads, windows[w].reads.size());
        }
#endif
        const double init_graph = Since(t0);
        fuse += init_graph;

#ifdef PARAPOA_WINDOW_DIAGNOSTICS
        const int diagnostic_threads = omp_get_max_threads();
        std::vector<ThreadSeconds> worker_seconds(diagnostic_threads);
        double fuse_parallel = 0, fuse_worker_sum = 0, fuse_worker_cpu_sum = 0;
        double fuse_step_max_sum = 0;
        double sort_parallel = 0, sort_worker_sum = 0, sort_worker_cpu_sum = 0;
        double sort_step_max_sum = 0;
        auto collect_work = [&](double& worker_sum, double& worker_cpu_sum,
                                double& step_max_sum) {
            double maximum = 0;
            for (const ThreadSeconds& worker : worker_seconds) {
                worker_sum += worker.value;
                worker_cpu_sum += worker.cpu;
                maximum = std::max(maximum, worker.value);
            }
            step_max_sum += maximum;
        };
#endif

        struct Owner {
            size_t window, read;
        };
        std::vector<poa::gpu::Task> tasks;
        std::vector<Owner> owners;
#ifdef PARAPOA_PARALLEL_WINDOWS
        std::vector<size_t> task_begin(windows.size() + 1);
#endif
        int steps = 0;
        for (size_t start = 0; start < max_reads; start += opt.k, ++steps) {
#ifdef PARAPOA_PROFILE_STAGES
            auto t_task_build = Clock::now();
#endif
            tasks.clear();
            owners.clear();
            for (size_t w = 0; w < windows.size(); ++w) {
#ifdef PARAPOA_PARALLEL_WINDOWS
                task_begin[w] = tasks.size();
#endif
                const auto& rs = windows[w].reads;
                for (size_t r = start; r < std::min(rs.size(), start + opt.k); ++r) {
                    tasks.push_back({&graphs[w], &rs[r]});
                    owners.push_back({w, r});
                }
            }
#ifdef PARAPOA_PARALLEL_WINDOWS
            task_begin[windows.size()] = tasks.size();
#endif
#ifdef PARAPOA_PROFILE_STAGES
            task_build += Since(t_task_build);
#endif

            std::vector<poa::Alignment> alns = aligner.Align(tasks);

            // Tasks are grouped by window with reads in increasing order, so
            // each window's reads are fused in the same order as on the CPU.
            t0 = Clock::now();
#ifdef PARAPOA_PARALLEL_WINDOWS
#ifdef PARAPOA_WINDOW_DIAGNOSTICS
            for (ThreadSeconds& worker : worker_seconds) worker = {};
#endif
            std::exception_ptr worker_error;
#ifdef PARAPOA_WINDOWS_DYNAMIC
#pragma omp parallel for schedule(dynamic, 1)
#else
#pragma omp parallel for schedule(static)
#endif
            for (std::ptrdiff_t wi = 0; wi < static_cast<std::ptrdiff_t>(windows.size()); ++wi) {
                try {
#ifdef PARAPOA_WINDOW_DIAGNOSTICS
                    const auto work_start = Clock::now();
                    const double cpu_start = ThreadCpuNow();
#endif
                    const size_t w = static_cast<size_t>(wi);
                    for (size_t t = task_begin[w]; t < task_begin[w + 1]; ++t) {
                        const std::string& read = windows[w].reads[owners[t].read];
                        std::vector<int> path = graphs[w].Fuse(read, alns[t]);
                        if (opt.check) poa::CheckPath(graphs[w], read, path, windows[w].id);
                    }
#ifdef PARAPOA_WINDOW_DIAGNOSTICS
                    ThreadSeconds& worker = worker_seconds[omp_get_thread_num()];
                    worker.cpu += ThreadCpuNow() - cpu_start;
                    worker.value += Since(work_start);
#endif
                } catch (...) {
#pragma omp critical
                    {
                        if (!worker_error) worker_error = std::current_exception();
                    }
                }
            }
            if (worker_error) std::rethrow_exception(worker_error);
#else
            for (size_t t = 0; t < tasks.size(); ++t) {
                const auto& w = windows[owners[t].window];
                const std::string& read = w.reads[owners[t].read];
                std::vector<int> path = graphs[owners[t].window].Fuse(read, alns[t]);
                if (opt.check) poa::CheckPath(graphs[owners[t].window], read, path, w.id);
            }
#endif
            const double fuse_step = Since(t0);
            fuse += fuse_step;
#ifdef PARAPOA_WINDOW_DIAGNOSTICS
            fuse_parallel += fuse_step;
            collect_work(fuse_worker_sum, fuse_worker_cpu_sum, fuse_step_max_sum);
#endif

            t0 = Clock::now();
#ifdef PARAPOA_PARALLEL_WINDOWS
#ifdef PARAPOA_WINDOW_DIAGNOSTICS
            for (ThreadSeconds& worker : worker_seconds) worker = {};
#endif
            worker_error = nullptr;
#ifdef PARAPOA_WINDOWS_DYNAMIC
#pragma omp parallel for schedule(dynamic, 1)
#else
#pragma omp parallel for schedule(static)
#endif
            for (std::ptrdiff_t wi = 0; wi < static_cast<std::ptrdiff_t>(windows.size()); ++wi) {
                try {
#ifdef PARAPOA_WINDOW_DIAGNOSTICS
                    const auto work_start = Clock::now();
                    const double cpu_start = ThreadCpuNow();
#endif
                    const size_t w = static_cast<size_t>(wi);
                    if (task_begin[w] == task_begin[w + 1]) continue;
                    graphs[w].TopoSort();
                    if (opt.check) poa::CheckGraph(graphs[w], windows[w].id);
#ifdef PARAPOA_WINDOW_DIAGNOSTICS
                    ThreadSeconds& worker = worker_seconds[omp_get_thread_num()];
                    worker.cpu += ThreadCpuNow() - cpu_start;
                    worker.value += Since(work_start);
#endif
                } catch (...) {
#pragma omp critical
                    {
                        if (!worker_error) worker_error = std::current_exception();
                    }
                }
            }
            if (worker_error) std::rethrow_exception(worker_error);
#else
            for (size_t t = 0; t < tasks.size(); ++t) {
                if (t > 0 && owners[t].window == owners[t - 1].window) continue;
                poa::Graph& g = graphs[owners[t].window];
                g.TopoSort();
                if (opt.check) poa::CheckGraph(g, windows[owners[t].window].id);
            }
#endif
            const double sort_step = Since(t0);
            sort += sort_step;
#ifdef PARAPOA_WINDOW_DIAGNOSTICS
            sort_parallel += sort_step;
            collect_work(sort_worker_sum, sort_worker_cpu_sum, sort_step_max_sum);
#endif
        }

        t0 = Clock::now();
        std::vector<std::string> cons(windows.size());
        poa::GraphStats stats;
#ifdef PARAPOA_PARALLEL_CONSENSUS
        struct alignas(64) LocalStats {
            poa::GraphStats graph;
#ifdef PARAPOA_PROFILE_STAGES
            double consgen = 0, graphstats = 0;
#endif
        };
        std::vector<LocalStats> local_stats(omp_get_max_threads());
        std::exception_ptr consensus_error;
#pragma omp parallel for schedule(dynamic, 1)
        for (std::ptrdiff_t wi = 0; wi < static_cast<std::ptrdiff_t>(windows.size()); ++wi) {
            try {
                const size_t w = static_cast<size_t>(wi);
                LocalStats& local = local_stats[omp_get_thread_num()];
#ifdef PARAPOA_PROFILE_STAGES
                auto t_part = Clock::now();
#endif
                cons[w] = graphs[w].Consensus();
#ifdef PARAPOA_PROFILE_STAGES
                local.consgen += Since(t_part);
                t_part = Clock::now();
#endif
                local.graph.Add(graphs[w]);
#ifdef PARAPOA_PROFILE_STAGES
                local.graphstats += Since(t_part);
#endif
            } catch (...) {
#pragma omp critical
                {
                    if (!consensus_error) consensus_error = std::current_exception();
                }
            }
        }
        if (consensus_error) std::rethrow_exception(consensus_error);
        for (const LocalStats& local : local_stats) {
            stats.windows += local.graph.windows;
            stats.nodes += local.graph.nodes;
            stats.duplicates += local.graph.duplicates;
#ifdef PARAPOA_PROFILE_STAGES
            consensus_gen += local.consgen;
            graph_stats += local.graphstats;
#endif
        }
#elif defined(PARAPOA_PROFILE_STAGES)
        for (size_t w = 0; w < windows.size(); ++w) {
            auto t_part = Clock::now();
            cons[w] = graphs[w].Consensus();
            consensus_gen += Since(t_part);
            t_part = Clock::now();
            stats.Add(graphs[w]);
            graph_stats += Since(t_part);
        }
#else
        for (size_t w = 0; w < windows.size(); ++w) {
            cons[w] = graphs[w].Consensus();
            stats.Add(graphs[w]);
        }
#endif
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
                     "initgraph %8.3f s  (part of fuse)\n"
                     "fuse      %8.3f s  (%.1f%%)\n"
                     "toposort  %8.3f s  (%.1f%%)\n"
                     "consensus %8.3f s  (%.1f%%)\n"
                     "total     %8.3f s  (excluding load)\n",
                     windows.size(), reads, opt.k, steps, opt.check ? "  (checked)" : "",
                     aligner.DeviceName().c_str(), load, align, 100 * align / run,
                     static_cast<long long>(a.tasks), static_cast<long long>(a.batches), a.pack, a.h2d,
                     a.kernel, static_cast<double>(a.cells), a.cells / a.kernel / 1e6, a.d2h, a.unpack,
                     init_graph, fuse, 100 * fuse / run, sort, 100 * sort / run,
                     consensus, 100 * consensus / run,
                     run);
#ifdef PARAPOA_PROFILE_STAGES
        std::fprintf(stderr,
                     "batchsize  %.6f s  (part of pack)\n"
                     "graphpack  %.6f s  (part of pack)\n"
                     "readpack   %.6f s  (part of pack)\n"
                     "taskdesc   %.6f s  (part of pack)\n"
                     "packother  %.6f s  (remaining pack overhead and timers)\n"
                     "taskbuild  %.6f s  (outside pack)\n"
                     "readfuse   %.6f s  (fuse excluding initgraph)\n"
                     "consgen    %.6f s  (part of consensus)\n"
                     "graphstats %.6f s  (part of consensus)\n"
                     "vram_initial_mib %.1f\n"
                     "vram_peak_mib    %.1f\n",
                     a.batch_sizing, a.graph_pack, a.read_pack, a.task_desc,
                     a.pack - a.batch_sizing - a.graph_pack - a.read_pack - a.task_desc,
                     task_build, fuse - init_graph, consensus_gen, graph_stats,
                     a.gpu_used_initial_mib, a.gpu_used_peak_mib);
#endif
#ifdef PARAPOA_WINDOW_DIAGNOSTICS
        std::fprintf(stderr,
                     "diag_init_graph       %.6f s\n"
                     "diag_fuse_parallel    %.6f s\n"
                     "diag_fuse_worker_sum  %.6f s\n"
                     "diag_fuse_worker_cpu  %.6f s\n"
                     "diag_fuse_step_max    %.6f s\n"
                     "diag_sort_parallel    %.6f s\n"
                     "diag_sort_worker_sum  %.6f s\n"
                     "diag_sort_worker_cpu  %.6f s\n"
                     "diag_sort_step_max    %.6f s\n"
                     "diag_threads          %d\n",
                     init_graph, fuse_parallel, fuse_worker_sum, fuse_worker_cpu_sum,
                     fuse_step_max_sum, sort_parallel, sort_worker_sum,
                     sort_worker_cpu_sum, sort_step_max_sum, diagnostic_threads);
#endif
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
