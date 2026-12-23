#include "gpu/gpu_align.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <exception>
#include <numeric>
#include <unordered_map>

#include <cuda_runtime.h>

namespace poa::gpu {

namespace {

constexpr int kNegInf = INT_MIN / 2;
// One full warp owns an alignment. Warp shuffles resolve the left-move
// dependency without block-wide barriers or a serial pass over the row.
constexpr int kThreads = 32;
constexpr int kQueueThreads = 128;
constexpr int kQueueWarps = kQueueThreads / kThreads;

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

// One warp per task. A static block has one warp; a queue block has four
// independent workers. The DP table has rows 0..n (row 0 is the
// virtual start) and columns 0..len, as in poa::Align.
//
// Each row is computed in two steps:
//   1. diagonal and up moves: read predecessor rows only, so every column is
//      independent and the lanes split the columns;
//   2. left move: a warp-wide prefix maximum, with the last score carried
//      between tiles. Int32 uses 32 columns per tile. Int16 packs two cells
//      per lane into aligned words, scans their right endpoints and resolves
//      their left endpoints from the preceding lane, giving 64-column tiles.
// Lane zero then does the traceback with the same tie-breaking as the CPU.
//
// Output pairs are (row, pos): row 0 means "no node" (insertion) and pos -1
// means "no read base" (deletion). They are written end to start.
template <class Score>
__device__ __forceinline__ void AlignTask(const GraphDesc* graphs, TaskDesc t, int task_id,
                            const char* base,
                            const char* sink, const int* pred_off, const int* preds,
                            const char* reads, Score* H, int2* out, int* out_len, int match,
                            int mismatch, int gap) {
    const GraphDesc g = graphs[t.graph];
    const int cols = t.len + 1;
    const int stride = sizeof(Score) == sizeof(int16_t) ? cols + (cols & 1) : cols;
    const int lane = static_cast<int>(threadIdx.x) & (kThreads - 1);
    const char* read = reads + t.read_off;
    Score* Hb = H + t.h_off;
    auto row = [&](int r) { return Hb + static_cast<long long>(r) * stride; };

    for (int j = lane; j < stride; j += kThreads)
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

    if (lane != 0) return;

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
    out_len[task_id] = cnt;
}

template <class Score, bool Queued>
__global__ void AlignKernel(const GraphDesc* graphs, const TaskDesc* tasks, const char* base,
                            const char* sink, const int* pred_off, const int* preds,
                            const char* reads, Score* H, int2* out, int* out_len, int match,
                            int mismatch, int gap, int count, int* next, long long slot_cells,
                            const int* queue_order, int worker_count) {
    if constexpr (!Queued) {
        AlignTask(graphs, tasks[blockIdx.x], blockIdx.x, base, sink, pred_off, preds,
                  reads, H, out, out_len, match, mismatch, gap);
    } else {
        const int lane = static_cast<int>(threadIdx.x) & (kThreads - 1);
        const int worker = blockIdx.x * kQueueWarps + threadIdx.x / kThreads;
        if (worker >= worker_count) return;
        for (;;) {
            int task_id = 0;
            if (lane == 0) task_id = atomicAdd(next, 1);
            task_id = __shfl_sync(0xffffffffu, task_id, 0);
            if (task_id >= count) break;
            task_id = queue_order[task_id];
            TaskDesc task = tasks[task_id];
            task.h_off = static_cast<long long>(worker) * slot_cells;
            AlignTask(graphs, task, task_id, base, sink, pred_off, preds,
                      reads, H, out, out_len, match, mismatch, gap);
            // Lane zero finishes traceback after the other lanes return.
            // Finish the whole task before reusing this worker's DP slot.
            __syncwarp();
        }
    }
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
    size_t staging_budget_bytes = 0;
    int resident16 = 0, resident32 = 0;

    DeviceBuffer<GraphDesc> graphs;
    DeviceBuffer<TaskDesc> tasks;
    DeviceBuffer<char> base, sink, reads;
    DeviceBuffer<int> pred_off, preds, H32, out_len;
    DeviceBuffer<int16_t> H16;
    DeviceBuffer<int> next_task, queue_order;
    DeviceBuffer<int2> out;

    // Host staging, reused between batches.
    std::vector<GraphDesc> h_graphs;
    std::vector<TaskDesc> h_tasks;
    std::vector<char> h_base, h_sink, h_reads;
    std::vector<int> h_pred_off, h_preds, h_out_len;
    std::unique_ptr<int2[]> h_out;
    size_t h_out_capacity = 0;
    std::vector<int> h_queue_order;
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
    if (options.queue_workers < 0) throw std::invalid_argument("queue_workers must be nonnegative");
    int blocks16 = 0, blocks32 = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks16, AlignKernel<int16_t, true>, kQueueThreads, 0));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks32, AlignKernel<int, true>, kQueueThreads, 0));
    impl_->resident16 = std::max(1, blocks16 * impl_->prop.multiProcessorCount * kQueueWarps);
    impl_->resident32 = std::max(1, blocks32 * impl_->prop.multiProcessorCount * kQueueWarps);
    stats_.resident_queue_workers = std::max(impl_->resident16, impl_->resident32);

    // Use up to 60% of the free memory for DP tables, so the code adapts to
    // GPUs with little memory and leaves room for other users.
    size_t free_mem = 0, total_mem = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
    impl_->h_budget_bytes = free_mem / 10 * 6;
    impl_->staging_budget_bytes = free_mem / 4;
    if (options.max_staging_bytes)
        impl_->staging_budget_bytes = std::min(impl_->staging_budget_bytes, options.max_staging_bytes);
    if (options.max_dp_bytes)
        impl_->h_budget_bytes = std::min(impl_->h_budget_bytes, options.max_dp_bytes);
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
    if (tasks.empty()) return result;
    if (tasks.size() > static_cast<size_t>(INT_MAX))
        throw std::length_error("too many GPU alignment tasks");

    // Require at least two resident waves to amortize queue preparation.
    // Small task sets keep the original one-warp-per-block grid.
    const auto order_start = Clock::now();
    bool queued = m.options.scheduling == Scheduling::Queue ||
        (m.options.scheduling == Scheduling::Auto &&
         tasks.size() >= 2 * static_cast<size_t>(stats_.resident_queue_workers));
    if (queued && m.options.scheduling == Scheduling::Auto) {
        size_t n16 = 0, n32 = 0, largest16 = 0, largest32 = 0;
        uint64_t total_bytes = 0;
        for (const auto& task : tasks) {
            const bool compact = m.options.score_storage == ScoreStorage::Auto && FitsInt16(task, m.sc);
            const size_t cells = (static_cast<size_t>(task.graph->size()) + 1) *
                                 TableColumns(task.read->size(), compact);
            if (compact) { ++n16; largest16 = std::max(largest16, cells); }
            else { ++n32; largest32 = std::max(largest32, cells); }
            total_bytes += cells * (compact ? sizeof(int16_t) : sizeof(int));
        }
        auto pool_bytes = [&](size_t count, size_t largest, int resident, size_t bytes) {
            if (!count) return size_t(0);
            size_t workers = std::min(count, static_cast<size_t>(resident));
            if (m.options.queue_workers) workers = std::min(workers, static_cast<size_t>(m.options.queue_workers));
            workers = std::min(workers, m.h_budget_bytes / bytes / largest);
            return workers * largest * bytes;
        };
        // A single large outlier can otherwise inflate every worker's slot.
        queued = pool_bytes(n16, largest16, m.resident16, sizeof(int16_t)) +
                 pool_bytes(n32, largest32, m.resident32, sizeof(int)) <= total_bytes;
    }
    std::vector<size_t> order;
    std::unordered_map<const Graph*, size_t> graph_bytes;
    if (queued) {
        order.resize(tasks.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_partition(order.begin(), order.end(), [&](size_t a) {
            return m.options.score_storage == ScoreStorage::Auto && FitsInt16(tasks[a], m.sc);
        });
        for (const auto& task : tasks) {
            if (graph_bytes.count(task.graph)) continue;
            size_t predecessors = 0;
            for (const auto& node : task.graph->nodes())
                predecessors += std::max<size_t>(1, node.in.size());
            graph_bytes[task.graph] = sizeof(GraphDesc) + sizeof(int) + predecessors * sizeof(int) +
                task.graph->size() * (2 * sizeof(char) + sizeof(int));
        }
    }
    auto original = [&](size_t position) { return queued ? order[position] : position; };
    stats_.pack += Since(order_start);

    size_t i = 0;
    while (i < tasks.size()) {
        const bool compact = m.options.score_storage == ScoreStorage::Auto &&
                             FitsInt16(tasks[original(i)], m.sc);
        const size_t score_bytes = compact ? sizeof(int16_t) : sizeof(int);
        const size_t h_budget = m.h_budget_bytes / score_bytes;
        // Greedily take tasks until the DP tables would exceed the budget.
        auto t0 = Clock::now();
        size_t j = i;
        long long cells = 0, work = 0, max_cells = 0;
        size_t staging_bytes = 0;
        while (j < tasks.size()) {
            const auto& task = tasks[original(j)];
            const bool next_compact = m.options.score_storage == ScoreStorage::Auto &&
                                      FitsInt16(task, m.sc);
            if (next_compact != compact) break;
            long long c = static_cast<long long>(task.graph->size() + 1) *
                          TableColumns(task.read->size(), compact);
            if (static_cast<size_t>(c) > h_budget)
                throw std::runtime_error("one alignment does not fit in GPU memory");
            // Counting the graph for every read deliberately overestimates
            // staging: shared snapshots are only uploaded once per batch.
            const size_t extra = queued ? graph_bytes.at(task.graph) + sizeof(TaskDesc) + sizeof(int) +
                task.read->size() + (task.graph->size() + task.read->size()) * sizeof(int2) : 0;
            if (queued && extra > m.staging_budget_bytes)
                throw std::runtime_error("one alignment's input/output exceeds GPU staging budget");
            if (j > i && ((!queued && static_cast<size_t>(cells + c) > h_budget) ||
                          (queued && extra > m.staging_budget_bytes - staging_bytes))) break;
            cells += c;
            max_cells = std::max(max_cells, c);
            staging_bytes += extra;
            work += static_cast<long long>(task.graph->size()) * task.read->size();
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
            const Graph* g = tasks[original(t)].graph;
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
            const Task& task = tasks[original(i + local)];
            task_graph[local] = graph_id.at(task.graph);
            read_begin[local] = read_count;
            h_begin[local] = h_off;
            out_begin[local] = out_off;
            const int len = static_cast<int>(task.read->size());
            read_count += len;
            h_off += static_cast<long long>(task.graph->size() + 1) * TableColumns(len, compact);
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
            const auto& node_order = g.order();
            for (size_t r = 0; r < node_order.size(); ++r) {
                const Node& node = nodes[node_order[r]];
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
            const std::string& read = *tasks[original(i + local)].read;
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
            const auto& task = tasks[original(t)];
            const Graph* g = task.graph;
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
            const std::string& read = *task.read;
            const int len = static_cast<int>(read.size());
            m.h_tasks.push_back({it->second, static_cast<int>(m.h_reads.size()), len, out_off, h_off});
            h_off += static_cast<long long>(g->size() + 1) * TableColumns(read.size(), compact);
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
        if (queued) {
            // Keep packing/unpacking in input order. Only the device's job
            // list is largest-first, preserving host allocation locality.
            m.h_queue_order.resize(j - i);
            std::iota(m.h_queue_order.begin(), m.h_queue_order.end(), 0);
            auto cost = [&](int task) {
                const TaskDesc& t = m.h_tasks[task];
                return static_cast<uint64_t>(m.h_graphs[t.graph].n) * t.len;
            };
            std::sort(m.h_queue_order.begin(), m.h_queue_order.end(), [&](int a, int b) {
                const auto ca = cost(a), cb = cost(b);
                return ca != cb ? ca > cb : a < b;
            });
        }
        stats_.pack += Since(t0);

        int workers = static_cast<int>(j - i);
        size_t allocated_cells = static_cast<size_t>(h_off);
        if (queued) {
            workers = std::min(workers, compact ? m.resident16 : m.resident32);
            if (m.options.queue_workers) workers = std::min(workers, m.options.queue_workers);
            workers = static_cast<int>(std::min<size_t>(workers, h_budget / max_cells));
            allocated_cells = static_cast<size_t>(workers) * max_cells;
        }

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
            d_H = m.H16.Reserve(allocated_cells, h_budget);
            stats_.peak_dp_bytes = std::max(stats_.peak_dp_bytes, m.H16.cap * score_bytes);
        } else {
            m.H16.Clear();
            d_H = m.H32.Reserve(allocated_cells, h_budget);
            stats_.peak_dp_bytes = std::max(stats_.peak_dp_bytes, m.H32.cap * score_bytes);
        }
        int2* d_out = m.out.Reserve(out_off);
        int* d_out_len = m.out_len.Reserve(j - i);
        CUDA_CHECK(cudaMemset(d_out_len, 0xff, (j - i) * sizeof(int)));
        int* d_next = nullptr;
        const int* d_queue_order = nullptr;
        if (queued) {
            d_next = m.next_task.Reserve(1);
            CUDA_CHECK(cudaMemset(d_next, 0, sizeof(int)));
            d_queue_order = m.queue_order.Upload(m.h_queue_order);
        }
        stats_.h2d += Since(t0);

        t0 = Clock::now();
        if (compact) {
            if (queued) AlignKernel<int16_t, true><<<(workers + kQueueWarps - 1) / kQueueWarps, kQueueThreads>>>(
                d_graphs, d_tasks, d_base, d_sink, d_pred_off, d_preds, d_reads,
                static_cast<int16_t*>(d_H), d_out, d_out_len, m.sc.match, m.sc.mismatch, m.sc.gap,
                static_cast<int>(j - i), d_next, max_cells, d_queue_order, workers);
            else AlignKernel<int16_t, false><<<workers, kThreads>>>(
                d_graphs, d_tasks, d_base, d_sink, d_pred_off, d_preds, d_reads,
                static_cast<int16_t*>(d_H), d_out, d_out_len, m.sc.match, m.sc.mismatch, m.sc.gap,
                static_cast<int>(j - i), nullptr, 0, nullptr, 0);
        } else {
            if (queued) AlignKernel<int, true><<<(workers + kQueueWarps - 1) / kQueueWarps, kQueueThreads>>>(
                d_graphs, d_tasks, d_base, d_sink, d_pred_off, d_preds, d_reads,
                static_cast<int*>(d_H), d_out, d_out_len, m.sc.match, m.sc.mismatch, m.sc.gap,
                static_cast<int>(j - i), d_next, max_cells, d_queue_order, workers);
            else AlignKernel<int, false><<<workers, kThreads>>>(
                d_graphs, d_tasks, d_base, d_sink, d_pred_off, d_preds, d_reads,
                static_cast<int*>(d_H), d_out, d_out_len, m.sc.match, m.sc.mismatch, m.sc.gap,
                static_cast<int>(j - i), nullptr, 0, nullptr, 0);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        stats_.kernel += Since(t0);

        t0 = Clock::now();
        if (static_cast<size_t>(out_off) > m.h_out_capacity) {
            const size_t capacity = std::max<size_t>(out_off, m.h_out_capacity + m.h_out_capacity / 2);
            // cudaMemcpy overwrites this buffer. Growing a vector here would
            // copy old paths and zero new cells that are about to be replaced.
            std::unique_ptr<int2[]> fresh(new int2[capacity]);
            m.h_out = std::move(fresh);
            m.h_out_capacity = capacity;
        }
        m.h_out_len.resize(j - i);
        CUDA_CHECK(cudaMemcpy(m.h_out.get(), d_out, out_off * sizeof(int2), cudaMemcpyDeviceToHost));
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
                const size_t t = original(i + local);
                const int cnt = m.h_out_len[local];
                const auto& node_order = tasks[t].graph->order();
                const int2* o = m.h_out.get() + m.h_tasks[local].out_off;
                Alignment& aln = result[t];
                aln.resize(cnt);
                for (int q = 0; q < cnt; ++q) {
                    const int2 p = o[cnt - 1 - q];
                    aln[q] = {p.x == 0 ? -1 : node_order[p.x - 1], p.y};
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
            const auto& node_order = tasks[original(t)].graph->order();
            const int2* o = m.h_out.get() + m.h_tasks[t - i].out_off;
            Alignment& aln = result[original(t)];
            aln.resize(cnt);
            for (int q = 0; q < cnt; ++q) {
                const int2 p = o[cnt - 1 - q];
                aln[q] = {p.x == 0 ? -1 : node_order[p.x - 1], p.y};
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
        if (compact) stats_.tasks16 += static_cast<int64_t>(j - i);
        else stats_.tasks32 += static_cast<int64_t>(j - i);
        ++stats_.batches;
        if (queued) {
            stats_.queued_tasks += static_cast<int64_t>(j - i);
            ++stats_.queue_batches;
            stats_.max_queue_workers = std::max(stats_.max_queue_workers, workers);
        }
        i = j;
    }
    return result;
}

}  // namespace poa::gpu
