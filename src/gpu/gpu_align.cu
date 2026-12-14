#include "gpu/gpu_align.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <exception>
#include <unordered_map>

#include <cuda_runtime.h>
#ifdef PARAPOA_PARALLEL_SCAN
#include <cub/block/block_scan.cuh>
#endif

namespace poa::gpu {

namespace {

constexpr int kNegInf = INT_MIN / 2;
constexpr int kThreads = 128;

#define CUDA_CHECK(call)                                                                  \
    do {                                                                                  \
        cudaError_t e_ = (call);                                                          \
        if (e_ != cudaSuccess)                                                            \
            throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(e_)); \
    } while (0)

using Clock = std::chrono::steady_clock;
double Since(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

// A graph in topological order: node `node_off + r - 1` is DP row r.
struct GraphDesc {
    int node_off;
    int n;
};

struct TaskDesc {
    int graph;
    int read_off;
    int len;
    int out_off;
    long long h_off;  // start of this task's DP table in H
};

// One thread block per task. The DP table has rows 0..n (row 0 is the
// virtual start) and columns 0..len, as in poa::Align.
//
// Each row is computed in two steps:
//   1. diagonal and up moves: read predecessor rows only, so every column is
//      independent and the threads of the block split the columns;
//   2. left move: a running maximum along the row. The experimental build
//      computes it with a block-wide prefix max instead of one thread.
// Thread 0 then does the traceback with the same tie-breaking as the CPU.
//
// Output pairs are (row, pos): row 0 means "no node" (insertion) and pos -1
// means "no read base" (deletion). They are written end to start.
__global__ void AlignKernel(const GraphDesc* graphs, const TaskDesc* tasks, const char* base,
                            const char* sink, const int* pred_off, const int* preds,
                            const char* reads, int* H, int2* out, int* out_len, int match,
                            int mismatch, int gap) {
    const TaskDesc t = tasks[blockIdx.x];
    const GraphDesc g = graphs[t.graph];
    const int cols = t.len + 1;
    const char* read = reads + t.read_off;
    int* Hb = H + t.h_off;
    auto row = [&](int r) { return Hb + static_cast<long long>(r) * cols; };

    for (int j = threadIdx.x; j < cols; j += blockDim.x) Hb[j] = j * gap;
    __syncthreads();

    for (int r = 1; r <= g.n; ++r) {
        const int node = g.node_off + r - 1;
        const char b = base[node];
        const int p0 = pred_off[node], p1 = pred_off[node + 1];
        int* cur = row(r);

        for (int j = threadIdx.x; j < cols; j += blockDim.x) {
            const int s = (j > 0 && b == read[j - 1]) ? match : mismatch;
            int v = kNegInf;
            for (int q = p0; q < p1; ++q) {
                const int* prev = row(preds[q]);
                int c = prev[j] + gap;
                if (j > 0) c = max(c, prev[j - 1] + s);
                v = max(v, c);
            }
            cur[j] = v;
        }
        __syncthreads();
#ifdef PARAPOA_PARALLEL_SCAN
        // If raw[j] is the predecessor-only score, the left-move recurrence is
        // H[j] = j*gap + max_{i<=j}(raw[i] - i*gap). Scan one block-sized tile
        // at a time and carry the preceding tiles' maximum forward.
        using BlockScan = cub::BlockScan<int, kThreads, cub::BLOCK_SCAN_WARP_SCANS>;
        __shared__ typename BlockScan::TempStorage scan_storage;
        int carry = INT_MIN;
        for (int begin = 0; begin < cols; begin += kThreads) {
            const int j = begin + threadIdx.x;
            const int input = j < cols ? cur[j] - j * gap : INT_MIN;
            int prefix, aggregate;
            BlockScan(scan_storage).InclusiveScan(input, prefix, cub::Max(), aggregate);
            if (j < cols) cur[j] = max(prefix, carry) + j * gap;
            carry = max(carry, aggregate);
            // CUB's shared storage is reused on the next tile. The final
            // barrier also makes this row visible to the next DP row.
            __syncthreads();
        }
#else
        if (threadIdx.x == 0) {
            int run = cur[0];
            for (int j = 1; j < cols; ++j) {
                run = max(cur[j], run + gap);
                cur[j] = run;
            }
        }
        __syncthreads();
#endif
    }

    if (threadIdx.x != 0) return;

    int best_r = -1, best = 0;
    for (int r = 1; r <= g.n; ++r) {
        if (!sink[g.node_off + r - 1]) continue;
        const int h = row(r)[t.len];
        if (best_r < 0 || h > best) {
            best_r = r;
            best = h;
        }
    }

    int2* o = out + t.out_off;
    int cnt = 0, r = best_r, j = t.len;
    while (r != 0 || j != 0) {
        if (r == 0) {
            o[cnt++] = make_int2(0, j - 1);
            --j;
            continue;
        }
        const int node = g.node_off + r - 1;
        const int p0 = pred_off[node], p1 = pred_off[node + 1];
        const int h = row(r)[j];
        bool moved = false;
        if (j > 0) {
            const int s = (base[node] == read[j - 1]) ? match : mismatch;
            for (int q = p0; q < p1 && !moved; ++q) {
                if (h == row(preds[q])[j - 1] + s) {
                    o[cnt++] = make_int2(r, j - 1);
                    r = preds[q];
                    --j;
                    moved = true;
                }
            }
        }
        for (int q = p0; q < p1 && !moved; ++q) {
            if (h == row(preds[q])[j] + gap) {
                o[cnt++] = make_int2(r, -1);
                r = preds[q];
                moved = true;
            }
        }
        if (!moved && j > 0 && h == row(r)[j - 1] + gap) {
            o[cnt++] = make_int2(0, j - 1);
            --j;
            moved = true;
        }
        if (!moved) {
            cnt = -1;
            break;
        }
    }
    out_len[blockIdx.x] = cnt;
}

// Grow-only device buffer.
template <class T>
struct DeviceBuffer {
    T* ptr = nullptr;
    size_t cap = 0;

    ~DeviceBuffer() {
        if (ptr) cudaFree(ptr);
    }
    T* Reserve(size_t n, size_t limit = SIZE_MAX) {
        n = std::max<size_t>(n, 1);
        if (n > cap) {
            if (ptr) CUDA_CHECK(cudaFree(ptr));
            ptr = nullptr;
            cap = std::min(std::max(n, cap + cap / 2), std::max(n, limit));
            CUDA_CHECK(cudaMalloc(&ptr, cap * sizeof(T)));
        }
        return ptr;
    }
    T* Upload(const std::vector<T>& v) {
        Reserve(v.size());
        if (!v.empty()) CUDA_CHECK(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return ptr;
    }
};

}  // namespace

struct Aligner::Impl {
    Scoring sc;
    cudaDeviceProp prop{};
    size_t h_budget = 0;  // max DP cells per batch

    DeviceBuffer<GraphDesc> graphs;
    DeviceBuffer<TaskDesc> tasks;
    DeviceBuffer<char> base, sink, reads;
    DeviceBuffer<int> pred_off, preds, H, out_len;
    DeviceBuffer<int2> out;

    // Host staging, reused between batches.
    std::vector<GraphDesc> h_graphs;
    std::vector<TaskDesc> h_tasks;
    std::vector<char> h_base, h_sink, h_reads;
    std::vector<int> h_pred_off, h_preds, h_out_len;
    std::vector<int2> h_out;
};

Aligner::Aligner(int device, const Scoring& sc) : impl_(std::make_unique<Impl>()) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
        throw NoGpuError("no CUDA device available");
    if (device < 0 || device >= count)
        throw std::runtime_error("GPU " + std::to_string(device) + " does not exist (" +
                                 std::to_string(count) + " available)");
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaGetDeviceProperties(&impl_->prop, device));
    impl_->sc = sc;

    // Use up to 60% of the free memory for DP tables, so the code adapts to
    // GPUs with little memory and leaves room for other users.
    size_t free_mem = 0, total_mem = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
    impl_->h_budget = free_mem / 10 * 6 / sizeof(int);
#ifdef PARAPOA_PROFILE_STAGES
    stats_.gpu_used_initial_mib = static_cast<double>(total_mem - free_mem) / (1024 * 1024);
    stats_.gpu_used_peak_mib = stats_.gpu_used_initial_mib;
#endif
}

Aligner::~Aligner() = default;

std::string Aligner::DeviceName() const { return impl_->prop.name; }

std::vector<Alignment> Aligner::Align(const std::vector<Task>& tasks) {
    Impl& m = *impl_;
    std::vector<Alignment> result(tasks.size());

    size_t i = 0;
    while (i < tasks.size()) {
        // Greedily take tasks until the DP tables would exceed the budget.
        auto t0 = Clock::now();
        size_t j = i;
        long long cells = 0, work = 0;
        while (j < tasks.size()) {
            long long c = static_cast<long long>(tasks[j].graph->size() + 1) *
                          (static_cast<long long>(tasks[j].read->size()) + 1);
            if (static_cast<size_t>(c) > m.h_budget)
                throw std::runtime_error("one alignment does not fit in GPU memory");
            if (j > i && static_cast<size_t>(cells + c) > m.h_budget) break;
            cells += c;
            work += static_cast<long long>(tasks[j].graph->size()) * tasks[j].read->size();
            ++j;
        }
#ifdef PARAPOA_PROFILE_STAGES
        stats_.batch_sizing += Since(t0);
#endif

        // Pack the graphs (once each) and the reads of tasks i..j-1.
#ifdef PARAPOA_PARALLEL_PACKING
        // First assign each distinct graph its original first-use index, size
        // its node/pred arrays, and compute non-overlapping prefix offsets.
        std::unordered_map<const Graph*, int> graph_id;
        std::vector<const Graph*> graph_ptrs;
        std::vector<size_t> node_begin(1, 0), pred_begin(1, 0);
#ifdef PARAPOA_PROFILE_STAGES
        auto t_part = Clock::now();
#endif
        for (size_t t = i; t < j; ++t) {
            const Graph* g = tasks[t].graph;
            const auto [it, added] = graph_id.emplace(g, static_cast<int>(graph_ptrs.size()));
            if (!added) continue;
            graph_ptrs.push_back(g);
            node_begin.push_back(node_begin.back() + g->size());
            size_t predecessors = 0;
            for (const Node& node : g->nodes())
                predecessors += std::max<size_t>(node.in.size(), 1);
            pred_begin.push_back(pred_begin.back() + predecessors);
        }
#ifdef PARAPOA_PROFILE_STAGES
        stats_.graph_pack += Since(t_part);
        t_part = Clock::now();
#endif
        const size_t batch_size = j - i;
        std::vector<int> task_graph(batch_size);
        std::vector<size_t> read_begin(batch_size);
        std::vector<long long> h_begin(batch_size);
        std::vector<int> out_begin(batch_size);
        size_t read_count = 0;
        long long h_off = 0;
        int out_off = 0;
        for (size_t local = 0; local < batch_size; ++local) {
            const Task& task = tasks[i + local];
            task_graph[local] = graph_id.at(task.graph);
            read_begin[local] = read_count;
            h_begin[local] = h_off;
            out_begin[local] = out_off;
            const int len = static_cast<int>(task.read->size());
            read_count += len;
            h_off += static_cast<long long>(task.graph->size() + 1) * (len + 1);
            out_off += task.graph->size() + len;
        }
#ifdef PARAPOA_PROFILE_STAGES
        stats_.task_desc += Since(t_part);
        t_part = Clock::now();
#endif
        m.h_graphs.resize(graph_ptrs.size());
        m.h_base.resize(node_begin.back());
        m.h_sink.resize(node_begin.back());
        m.h_pred_off.assign(node_begin.back() + 1, 0);
        m.h_preds.resize(pred_begin.back());
        m.h_tasks.resize(batch_size);
        m.h_reads.resize(read_count);

        // Each graph owns a distinct slice of every staging array.
#pragma omp parallel for schedule(dynamic, 1)
        for (std::ptrdiff_t gi = 0; gi < static_cast<std::ptrdiff_t>(graph_ptrs.size()); ++gi) {
            const Graph& g = *graph_ptrs[gi];
            const size_t n0 = node_begin[gi];
            size_t p = pred_begin[gi];
            m.h_graphs[gi] = {static_cast<int>(n0), g.size()};
            const auto& nodes = g.nodes();
            const auto& rank = g.rank();
            const auto& order = g.order();
            for (size_t r = 0; r < order.size(); ++r) {
                const Node& node = nodes[order[r]];
                m.h_base[n0 + r] = node.base;
                m.h_sink[n0 + r] = node.out.empty();
                for (int predecessor : node.in) m.h_preds[p++] = rank[predecessor] + 1;
                if (node.in.empty()) m.h_preds[p++] = 0;
                m.h_pred_off[n0 + r + 1] = static_cast<int>(p);
            }
        }
#ifdef PARAPOA_PROFILE_STAGES
        stats_.graph_pack += Since(t_part);
        t_part = Clock::now();
#endif
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t local = 0; local < static_cast<std::ptrdiff_t>(batch_size); ++local) {
            const std::string& read = *tasks[i + local].read;
            m.h_tasks[local] = {task_graph[local], static_cast<int>(read_begin[local]),
                                static_cast<int>(read.size()), out_begin[local], h_begin[local]};
            std::copy(read.begin(), read.end(), m.h_reads.begin() + read_begin[local]);
        }
#ifdef PARAPOA_PROFILE_STAGES
        stats_.read_pack += Since(t_part);
#endif
#else
        m.h_graphs.clear();
        m.h_tasks.clear();
        m.h_base.clear();
        m.h_sink.clear();
        m.h_reads.clear();
        m.h_preds.clear();
        m.h_pred_off.assign(1, 0);
        std::unordered_map<const Graph*, int> graph_id;
        long long h_off = 0;
        int out_off = 0;
        for (size_t t = i; t < j; ++t) {
#ifdef PARAPOA_PROFILE_STAGES
            auto t_part = Clock::now();
#endif
            const Graph* g = tasks[t].graph;
            auto [it, added] = graph_id.emplace(g, static_cast<int>(m.h_graphs.size()));
            if (added) {
                m.h_graphs.push_back({static_cast<int>(m.h_base.size()), g->size()});
                const auto& nodes = g->nodes();
                const auto& rank = g->rank();
                for (int v : g->order()) {
                    m.h_base.push_back(nodes[v].base);
                    m.h_sink.push_back(nodes[v].out.empty());
                    for (int p : nodes[v].in) m.h_preds.push_back(rank[p] + 1);
                    if (nodes[v].in.empty()) m.h_preds.push_back(0);
                    m.h_pred_off.push_back(static_cast<int>(m.h_preds.size()));
                }
            }
#ifdef PARAPOA_PROFILE_STAGES
            stats_.graph_pack += Since(t_part);
            t_part = Clock::now();
#endif
            const std::string& read = *tasks[t].read;
            const int len = static_cast<int>(read.size());
            m.h_tasks.push_back({it->second, static_cast<int>(m.h_reads.size()), len, out_off, h_off});
            h_off += static_cast<long long>(g->size() + 1) * (len + 1);
            out_off += g->size() + len;
#ifdef PARAPOA_PROFILE_STAGES
            stats_.task_desc += Since(t_part);
            t_part = Clock::now();
#endif
            m.h_reads.insert(m.h_reads.end(), read.begin(), read.end());
#ifdef PARAPOA_PROFILE_STAGES
            stats_.read_pack += Since(t_part);
#endif
        }
#endif
        stats_.pack += Since(t0);

        t0 = Clock::now();
        const GraphDesc* d_graphs = m.graphs.Upload(m.h_graphs);
        const TaskDesc* d_tasks = m.tasks.Upload(m.h_tasks);
        const char* d_base = m.base.Upload(m.h_base);
        const char* d_sink = m.sink.Upload(m.h_sink);
        const int* d_pred_off = m.pred_off.Upload(m.h_pred_off);
        const int* d_preds = m.preds.Upload(m.h_preds);
        const char* d_reads = m.reads.Upload(m.h_reads);
        int* d_H = m.H.Reserve(static_cast<size_t>(h_off), m.h_budget);
        int2* d_out = m.out.Reserve(out_off);
        int* d_out_len = m.out_len.Reserve(j - i);
        stats_.h2d += Since(t0);

        t0 = Clock::now();
        AlignKernel<<<static_cast<unsigned>(j - i), kThreads>>>(
            d_graphs, d_tasks, d_base, d_sink, d_pred_off, d_preds, d_reads, d_H, d_out, d_out_len,
            m.sc.match, m.sc.mismatch, m.sc.gap);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        stats_.kernel += Since(t0);

        t0 = Clock::now();
        m.h_out.resize(out_off);
        m.h_out_len.resize(j - i);
        CUDA_CHECK(cudaMemcpy(m.h_out.data(), d_out, out_off * sizeof(int2), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(m.h_out_len.data(), d_out_len, (j - i) * sizeof(int), cudaMemcpyDeviceToHost));
        stats_.d2h += Since(t0);

        // Unpack: rows back to node ids, pairs back to start-to-end order.
        t0 = Clock::now();
#ifdef PARAPOA_PARALLEL_UNPACKING
        // Validate before entering OpenMP: exceptions cannot cross its workers.
        for (size_t t = i; t < j; ++t)
            if (m.h_out_len[t - i] < 0) throw std::logic_error("GPU traceback failed");
        std::exception_ptr unpack_error;
#pragma omp parallel for schedule(dynamic, 64)
        for (std::ptrdiff_t local = 0; local < static_cast<std::ptrdiff_t>(j - i); ++local) {
            try {
                const size_t t = i + local;
                const int cnt = m.h_out_len[local];
                const auto& order = tasks[t].graph->order();
                const int2* o = m.h_out.data() + m.h_tasks[local].out_off;
                Alignment& aln = result[t];
                aln.resize(cnt);
                for (int q = 0; q < cnt; ++q) {
                    const int2 p = o[cnt - 1 - q];
                    aln[q] = {p.x == 0 ? -1 : order[p.x - 1], p.y};
                }
            } catch (...) {
#pragma omp critical
                {
                    if (!unpack_error) unpack_error = std::current_exception();
                }
            }
        }
        if (unpack_error) std::rethrow_exception(unpack_error);
#else
        for (size_t t = i; t < j; ++t) {
            const int cnt = m.h_out_len[t - i];
            if (cnt < 0) throw std::logic_error("GPU traceback failed");
            const auto& order = tasks[t].graph->order();
            const int2* o = m.h_out.data() + m.h_tasks[t - i].out_off;
            Alignment& aln = result[t];
            aln.resize(cnt);
            for (int q = 0; q < cnt; ++q) {
                const int2 p = o[cnt - 1 - q];
                aln[q] = {p.x == 0 ? -1 : order[p.x - 1], p.y};
            }
        }
#endif
        stats_.unpack += Since(t0);
#ifdef PARAPOA_PROFILE_STAGES
        // All grow-only device buffers are still live here; allocations for
        // this batch have completed. The sample includes other GPU users.
        size_t free_mem = 0, total_mem = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
        stats_.gpu_used_peak_mib = std::max(
            stats_.gpu_used_peak_mib, static_cast<double>(total_mem - free_mem) / (1024 * 1024));
#endif

        stats_.cells += work;
        stats_.tasks += static_cast<int64_t>(j - i);
        ++stats_.batches;
        i = j;
    }
    return result;
}

}  // namespace poa::gpu
