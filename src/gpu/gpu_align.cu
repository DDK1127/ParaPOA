#include "gpu/gpu_align.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <unordered_map>

#include <cuda_runtime.h>

namespace poa::gpu {

namespace {

constexpr int kNegInf = INT_MIN / 2;
// One full warp owns an alignment. Warp shuffles resolve the left-move
// dependency without block-wide barriers or a serial pass over the row.
constexpr int kThreads = 32;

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

// A path advances at most |V| + |read| times. Bounding every transition by
// the largest absolute scoring parameter bounds every stored DP cell.
// Widen before negating so even an INT_MIN scoring parameter is handled.
bool FitsInt16(const Task& task, const Scoring& sc) {
    auto magnitude = [](int value) {
        return value < 0 ? -static_cast<int64_t>(value) : static_cast<int64_t>(value);
    };
    const int64_t largest = std::max({magnitude(sc.match), magnitude(sc.mismatch),
                                     magnitude(sc.gap)});
    const uint64_t steps = static_cast<uint64_t>(task.graph->size()) + task.read->size();
    return largest == 0 || steps <= static_cast<uint64_t>(INT16_MAX / largest);
}

size_t TableColumns(size_t read_length, bool compact) {
    const size_t cols = read_length + 1;
    // Pairs of int16 cells are transferred as aligned 32-bit words.
    return compact ? cols + (cols & 1) : cols;
}

// One thread block per task. The DP table has rows 0..n (row 0 is the
// virtual start) and columns 0..len, as in poa::Align.
//
// Each row is computed in two steps:
//   1. diagonal and up moves: read predecessor rows only, so every column is
//      independent and the lanes split the columns;
//   2. left move: a warp-wide prefix maximum, with the last score carried
//      between tiles. Int32 uses 32 columns per tile. Int16 packs two cells
//      per lane into aligned words, scans their right endpoints and resolves
//      their left endpoints from the preceding lane, giving 64-column tiles.
// Thread 0 then does the traceback with the same tie-breaking as the CPU.
//
// Output pairs are (row, pos): row 0 means "no node" (insertion) and pos -1
// means "no read base" (deletion). They are written end to start.
template <class Score>
__global__ void AlignKernel(const GraphDesc* graphs, const TaskDesc* tasks, const char* base,
                            const char* sink, const int* pred_off, const int* preds,
                            const char* reads, Score* H, int2* out, int* out_len, int match,
                            int mismatch, int gap) {
    const TaskDesc t = tasks[blockIdx.x];
    const GraphDesc g = graphs[t.graph];
    const int cols = t.len + 1;
    const int stride = sizeof(Score) == sizeof(int16_t) ? cols + (cols & 1) : cols;
    const int lane = static_cast<int>(threadIdx.x);
    const char* read = reads + t.read_off;
    Score* Hb = H + t.h_off;
    auto row = [&](int r) { return Hb + static_cast<long long>(r) * stride; };

    for (int j = threadIdx.x; j < stride; j += blockDim.x)
        Hb[j] = j < cols ? static_cast<Score>(j * gap) : 0;
    __syncwarp();

    for (int r = 1; r <= g.n; ++r) {
        const int node = g.node_off + r - 1;
        const char b = base[node];
        const int p0 = pred_off[node], p1 = pred_off[node + 1];
        Score* cur = row(r);

        if constexpr (sizeof(Score) == sizeof(int16_t)) {
            int carry = kNegInf;
            for (int first = 0; first < cols; first += 2 * kThreads) {
                const int j = first + 2 * lane;
                int a = kNegInf, z = kNegInf;
                const int sa = j > 0 && j < cols && b == read[j - 1] ? match : mismatch;
                const int sz = j + 1 < cols && b == read[j] ? match : mismatch;
                for (int q = p0; q < p1; ++q) {
                    const Score* prev = row(preds[q]);
                    unsigned packed = 0;
                    if (j < cols) packed = reinterpret_cast<const unsigned*>(prev)[j / 2];
                    const int pa = static_cast<int16_t>(packed & 0xffffu);
                    const int pz = static_cast<int16_t>(packed >> 16);
                    int before = __shfl_up_sync(0xffffffffu, pz, 1);
                    if (lane == 0 && j > 0) before = prev[j - 1];
                    if (j < cols) {
                        int c = pa + gap;
                        if (j > 0) c = max(c, before + sa);
                        a = max(a, c);
                        if (j + 1 < cols) z = max(z, max(pz + gap, pa + sz));
                    }
                }
                z = max(z, a + gap);
#pragma unroll
                for (int offset = 1; offset < kThreads; offset *= 2) {
                    const int left = __shfl_up_sync(0xffffffffu, z, offset);
                    if (lane >= offset) z = max(z, left + 2 * offset * gap);
                }
                const int before = __shfl_up_sync(0xffffffffu, z, 1);
                if (lane > 0) a = max(a, before + gap);
                if (first > 0) {
                    a = max(a, carry + (2 * lane + 1) * gap);
                    z = max(z, carry + (2 * lane + 2) * gap);
                }
                if (j < cols) {
                    const unsigned low = static_cast<uint16_t>(a);
                    const unsigned high = j + 1 < cols ? static_cast<uint16_t>(z) : 0;
                    reinterpret_cast<unsigned*>(cur)[j / 2] = low | (high << 16);
                }
                carry = __shfl_sync(0xffffffffu, z, kThreads - 1);
            }
        } else {
            int carry = kNegInf;
            for (int first = 0; first < cols; first += kThreads) {
                const int j = first + lane;
                int v = kNegInf;
                if (j < cols) {
                    const int s = (j > 0 && b == read[j - 1]) ? match : mismatch;
                    for (int q = p0; q < p1; ++q) {
                        const Score* prev = row(preds[q]);
                        int c = prev[j] + gap;
                        if (j > 0) c = max(c, prev[j - 1] + s);
                        v = max(v, c);
                    }
                }
#pragma unroll
                for (int offset = 1; offset < kThreads; offset *= 2) {
                    const int left = __shfl_up_sync(0xffffffffu, v, offset);
                    if (lane >= offset) v = max(v, left + offset * gap);
                }
                if (first > 0) v = max(v, carry + (lane + 1) * gap);
                if (j < cols) cur[j] = static_cast<Score>(v);
                carry = __shfl_sync(0xffffffffu, v, kThreads - 1);
            }
        }
        // Predecessors of the next graph node can include any earlier row.
        // All stores in this row must be visible before that node is read.
        __syncwarp();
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
    void Clear() {
        if (ptr) CUDA_CHECK(cudaFree(ptr));
        ptr = nullptr;
        cap = 0;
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
    AlignerOptions options;
    cudaDeviceProp prop{};
    size_t h_budget_bytes = 0;

    DeviceBuffer<GraphDesc> graphs;
    DeviceBuffer<TaskDesc> tasks;
    DeviceBuffer<char> base, sink, reads;
    DeviceBuffer<int> pred_off, preds, H32, out_len;
    DeviceBuffer<int16_t> H16;
    DeviceBuffer<int2> out;

    // Host staging, reused between batches.
    std::vector<GraphDesc> h_graphs;
    std::vector<TaskDesc> h_tasks;
    std::vector<char> h_base, h_sink, h_reads;
    std::vector<int> h_pred_off, h_preds, h_out_len;
    std::vector<int2> h_out;
};

Aligner::Aligner(int device, const Scoring& sc, const AlignerOptions& options)
    : impl_(std::make_unique<Impl>()) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
        throw NoGpuError("no CUDA device available");
    if (device < 0 || device >= count)
        throw std::runtime_error("GPU " + std::to_string(device) + " does not exist (" +
                                 std::to_string(count) + " available)");
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaGetDeviceProperties(&impl_->prop, device));
    impl_->sc = sc;
    impl_->options = options;

    // Use up to 60% of the free memory for DP tables, so the code adapts to
    // GPUs with little memory and leaves room for other users.
    size_t free_mem = 0, total_mem = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
    impl_->h_budget_bytes = free_mem / 10 * 6;
    if (options.max_dp_bytes)
        impl_->h_budget_bytes = std::min(impl_->h_budget_bytes, options.max_dp_bytes);
}

Aligner::~Aligner() = default;

std::string Aligner::DeviceName() const { return impl_->prop.name; }

std::vector<Alignment> Aligner::Align(const std::vector<Task>& tasks) {
    Impl& m = *impl_;
    std::vector<Alignment> result(tasks.size());

    size_t i = 0;
    while (i < tasks.size()) {
        const bool compact = m.options.score_storage == ScoreStorage::Auto &&
                             FitsInt16(tasks[i], m.sc);
        const size_t score_bytes = compact ? sizeof(int16_t) : sizeof(int);
        const size_t h_budget = m.h_budget_bytes / score_bytes;
        // Greedily take tasks until the DP tables would exceed the budget.
        auto t0 = Clock::now();
        size_t j = i;
        long long cells = 0, work = 0;
        while (j < tasks.size()) {
            const bool next_compact = m.options.score_storage == ScoreStorage::Auto &&
                                      FitsInt16(tasks[j], m.sc);
            if (next_compact != compact) break;
            long long c = static_cast<long long>(tasks[j].graph->size() + 1) *
                          TableColumns(tasks[j].read->size(), compact);
            if (static_cast<size_t>(c) > h_budget)
                throw std::runtime_error("one alignment does not fit in GPU memory");
            if (j > i && static_cast<size_t>(cells + c) > h_budget) break;
            cells += c;
            work += static_cast<long long>(tasks[j].graph->size()) * tasks[j].read->size();
            ++j;
        }

        // Pack the graphs (once each) and the reads of tasks i..j-1.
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
            const std::string& read = *tasks[t].read;
            const int len = static_cast<int>(read.size());
            m.h_tasks.push_back({it->second, static_cast<int>(m.h_reads.size()), len, out_off, h_off});
            m.h_reads.insert(m.h_reads.end(), read.begin(), read.end());
            h_off += static_cast<long long>(g->size() + 1) * TableColumns(read.size(), compact);
            out_off += g->size() + len;
        }
        stats_.pack += Since(t0);

        t0 = Clock::now();
        const GraphDesc* d_graphs = m.graphs.Upload(m.h_graphs);
        const TaskDesc* d_tasks = m.tasks.Upload(m.h_tasks);
        const char* d_base = m.base.Upload(m.h_base);
        const char* d_sink = m.sink.Upload(m.h_sink);
        const int* d_pred_off = m.pred_off.Upload(m.h_pred_off);
        const int* d_preds = m.preds.Upload(m.h_preds);
        const char* d_reads = m.reads.Upload(m.h_reads);
        // Release the other precision before allocating: retaining two
        // grow-only tables could otherwise exceed the shared byte budget.
        void* d_H;
        if (compact) {
            m.H32.Clear();
            d_H = m.H16.Reserve(static_cast<size_t>(h_off), h_budget);
            stats_.peak_dp_bytes = std::max(stats_.peak_dp_bytes, m.H16.cap * score_bytes);
        } else {
            m.H16.Clear();
            d_H = m.H32.Reserve(static_cast<size_t>(h_off), h_budget);
            stats_.peak_dp_bytes = std::max(stats_.peak_dp_bytes, m.H32.cap * score_bytes);
        }
        int2* d_out = m.out.Reserve(out_off);
        int* d_out_len = m.out_len.Reserve(j - i);
        stats_.h2d += Since(t0);

        t0 = Clock::now();
        if (compact) {
            AlignKernel<<<static_cast<unsigned>(j - i), kThreads>>>(
                d_graphs, d_tasks, d_base, d_sink, d_pred_off, d_preds, d_reads,
                static_cast<int16_t*>(d_H), d_out, d_out_len, m.sc.match, m.sc.mismatch, m.sc.gap);
        } else {
            AlignKernel<<<static_cast<unsigned>(j - i), kThreads>>>(
                d_graphs, d_tasks, d_base, d_sink, d_pred_off, d_preds, d_reads,
                static_cast<int*>(d_H), d_out, d_out_len, m.sc.match, m.sc.mismatch, m.sc.gap);
        }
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
        stats_.unpack += Since(t0);

        stats_.cells += work;
        stats_.tasks += static_cast<int64_t>(j - i);
        if (compact) stats_.tasks16 += static_cast<int64_t>(j - i);
        else stats_.tasks32 += static_cast<int64_t>(j - i);
        ++stats_.batches;
        i = j;
    }
    return result;
}

}  // namespace poa::gpu
