// GPU-resident POA. Each window owns disjoint node/edge pools. Kernel launch
// boundaries synchronize alignment, ordered fusion, and topological sorting.
#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "driver.hpp"
#include "io.hpp"

namespace {

constexpr int kThreads = 128;
constexpr int kAlignThreads = PARAPOA_ALIGN_THREADS;
constexpr int kNegInf = INT_MIN / 2;
#ifdef PARAPOA_DP_INT16
using DPStorage = int16_t;
#else
using DPStorage = int;
#endif

#define CUDA_CHECK(call)                                                                  \
    do {                                                                                  \
        cudaError_t e_ = (call);                                                          \
        if (e_ != cudaSuccess)                                                            \
            throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(e_)); \
    } while (0)

struct Graph {
    int node_off, node_cap, edge_off, edge_cap;
    int read_begin, read_count, backbone_off, backbone_len;
    int n, edge_count, error;
};

// Local node and edge IDs are stable for a window's entire run. Linked lists
// retain insertion order, which matters for Kahn sorting and traceback ties.
struct Node {
    char base;
    int out_head, out_tail, in_head, in_tail, in_count;
    int aligned_count, aligned[3];  // at most the three other DNA bases
};
struct Edge {
    int from, to, weight, next_out, next_in;
};
struct Read { int off, len; };
struct Task {
    int window, read_index, read_off, len;
    long long out_off, h_off;
};
struct State { int n, error; };
struct Totals { long long nodes, duplicates; };

__device__ int NewNode(Graph& g, Node* nodes, char base) {
    if (g.n >= g.node_cap) { g.error = 1; return -1; }
    const int id = g.n++;
    Node& node = nodes[g.node_off + id];
    node.base = base;
    node.out_head = node.out_tail = node.in_head = node.in_tail = -1;
    node.in_count = node.aligned_count = 0;
    return id;
}

__device__ void AddEdge(Graph& g, Node* nodes, Edge* edges, int from, int to) {
    Node& a = nodes[g.node_off + from];
    Node& b = nodes[g.node_off + to];
    for (int e = a.out_head; e >= 0; e = edges[g.edge_off + e].next_out) {
        Edge& edge = edges[g.edge_off + e];
        if (edge.to == to) { ++edge.weight; return; }
    }
    if (g.edge_count >= g.edge_cap) { g.error = 2; return; }
    const int id = g.edge_count++;
    Edge& edge = edges[g.edge_off + id];
    edge = {from, to, 1, -1, -1};
    if (a.out_tail < 0) a.out_head = id;
    else edges[g.edge_off + a.out_tail].next_out = id;
    a.out_tail = id;
    if (b.in_tail < 0) b.in_head = id;
    else edges[g.edge_off + b.in_tail].next_in = id;
    b.in_tail = id;
    ++b.in_count;
}

__global__ void InitKernel(Graph* graphs, Node* nodes, Edge* edges,
                           int* order, int* rank, const char* input, int windows) {
    const int w = blockIdx.x;
    if (w >= windows || threadIdx.x != 0) return;
    Graph& g = graphs[w];
    g.n = g.edge_count = g.error = 0;
    int prev = -1;
    for (int i = 0; i < g.backbone_len; ++i) {
        const int v = NewNode(g, nodes, input[g.backbone_off + i]);
        if (v < 0) return;
        if (prev >= 0) AddEdge(g, nodes, edges, prev, v);
        if (g.error) return;
        order[g.node_off + i] = rank[g.node_off + i] = i;
        prev = v;
    }
}

__global__ void ExportStateKernel(const Graph* graphs, State* states, int windows) {
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w < windows) states[w] = {graphs[w].n, graphs[w].error};
}

// One GPU thread builds descriptors and prefix offsets for a scheduled batch.
// Its output is consumed directly by the one-block-per-alignment kernel.
__global__ void PackKernel(const Graph* graphs, const Read* reads, Task* tasks,
                           int first_window, int last_window, int step, int k) {
    if (blockIdx.x || threadIdx.x) return;
    long long h_off = 0;
    long long out_off = 0;
    int t = 0;
    for (int w = first_window; w < last_window; ++w) {
        const Graph& g = graphs[w];
        for (int r = step; r < g.read_count && r < step + k; ++r) {
            const int ri = g.read_begin + r;
            const Read read = reads[ri];
            tasks[t++] = {w, ri, read.off, read.len, out_off, h_off};
            h_off += static_cast<long long>(g.n + 1) * (read.len + 1);
            out_off += g.n + read.len;
        }
    }
}

#if defined(PARAPOA_PARALLEL_SCAN) || defined(PARAPOA_GPU_CSR_SNAPSHOT)
constexpr int kWarp = 32;

struct SumOp {
    static constexpr int kIdentity = 0;
    __device__ int operator()(int a, int b) const { return a + b; }
};
struct MaxOp {
    static constexpr int kIdentity = INT_MIN;
    __device__ int operator()(int a, int b) const { return a > b ? a : b; }
};

// Inclusive prefix scan of one value per thread over a block of Threads
// threads, in two levels: a Hillis-Steele scan inside each warp with shuffles,
// then every thread folds the totals of the warps before its own. `aggregate`
// receives the total of the block. warp_total is shared memory with one entry
// per warp; the caller must synchronize the block before reusing it.
template <int Threads, class Op>
__device__ __forceinline__ int BlockInclusiveScan(int value, int* warp_total, int& aggregate) {
    static_assert(Threads % kWarp == 0, "blocks must consist of full warps");
    const Op op;
    const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
#pragma unroll
    for (int offset = 1; offset < kWarp; offset *= 2) {
        const int left = __shfl_up_sync(0xffffffffu, value, offset);
        if (lane >= offset) value = op(left, value);
    }
    if (lane == kWarp - 1) warp_total[warp] = value;
    __syncthreads();
    int before = Op::kIdentity, total = Op::kIdentity;
#pragma unroll
    for (int w = 0; w < Threads / kWarp; ++w) {
        if (w == warp) before = total;
        total = op(total, warp_total[w]);
    }
    aggregate = total;
    return op(before, value);
}
#endif

#ifdef PARAPOA_GPU_CSR_SNAPSHOT
// Each window owns [node_off, node_off + node_cap) in base/sink, a separate
// [node_off + w, node_off + w + node_cap] in pred_off, and
// [node_off + edge_off, node_off + edge_off + node_cap + edge_cap) in preds.
// The extra predecessor entry per source node covers virtual row 0.
__global__ void CsrSizeKernel(const Graph* graphs, const Node* nodes, const int* order,
                              char* base, char* sink, int* pred_count, int windows) {
    const int w = blockIdx.x;
    if (w >= windows) return;
    const Graph g = graphs[w];
    const int off = g.node_off + w;
    for (int row = threadIdx.x; row < g.n; row += blockDim.x) {
        const Node node = nodes[g.node_off + order[g.node_off + row]];
        base[g.node_off + row] = node.base;
        sink[g.node_off + row] = node.out_head < 0;
        pred_count[off + row] = max(node.in_count, 1);
    }
}

__global__ void CsrPrefixKernel(const Graph* graphs, const int* pred_count,
                                int* pred_off, int windows) {
    const int w = blockIdx.x;
    if (w >= windows) return;
    const Graph g = graphs[w];
    const int off = g.node_off + w;
    __shared__ int warp_total[kThreads / kWarp];
    int carry = 0;
    for (int begin = 0; begin < g.n; begin += kThreads) {
        const int row = begin + threadIdx.x;
        const int count = row < g.n ? pred_count[off + row] : 0;
        int aggregate;
        const int prefix = BlockInclusiveScan<kThreads, SumOp>(count, warp_total, aggregate);
        if (row < g.n) pred_off[off + row] = carry + prefix - count;
        carry += aggregate;
        __syncthreads();
    }
    if (threadIdx.x == 0) pred_off[off + g.n] = carry;
}

__global__ void CsrFillKernel(Graph* graphs, const Node* nodes, const Edge* edges,
                              const int* order, const int* rank, const int* pred_off,
                              int* preds, int windows) {
    const int w = blockIdx.x;
    if (w >= windows) return;
    Graph& g = graphs[w];
    const int off = g.node_off + w;
    const int pred_base = g.node_off + g.edge_off;
    if (threadIdx.x == 0 && pred_off[off + g.n] > g.node_cap + g.edge_cap)
        g.error = 8;
    __syncthreads();
    if (g.error) return;
    for (int row = threadIdx.x; row < g.n; row += blockDim.x) {
        const Node node = nodes[g.node_off + order[g.node_off + row]];
        int out = pred_base + pred_off[off + row];
        if (node.in_head < 0) preds[out] = 0;
        else for (int e = node.in_head; e >= 0; e = edges[g.edge_off + e].next_in)
            preds[out++] = rank[g.node_off + edges[g.edge_off + e].from] + 1;
    }
}
#endif

// Same DP recurrence, block-wide prefix scan, scoring, and traceback tie order
// as the Hybrid AlignKernel; graph rows now reference resident node/edge pools.
template <int BlockThreads, typename Storage>
__global__ void AlignKernel(const Graph* graphs, const Node* nodes, const Edge* edges,
                            const int* order, const int* rank, const Task* tasks,
                            const char* input, Storage* H, int2* out, int* out_len,
                            int match, int mismatch, int gap
#ifdef PARAPOA_GPU_CSR_SNAPSHOT
                            , const char* csr_base, const char* csr_sink,
                            const int* csr_pred_off, const int* csr_preds
#endif
                            ) {
    const Task t = tasks[blockIdx.x];
    const Graph g = graphs[t.window];
    const int cols = t.len + 1;
    const char* read = input + t.read_off;
    Storage* Hb = H + t.h_off;
    auto row = [&](int r) { return Hb + static_cast<long long>(r) * cols; };

    for (int j = threadIdx.x; j < cols; j += blockDim.x) Hb[j] = j * gap;
    __syncthreads();
    for (int r = 1; r <= g.n; ++r) {
#ifdef PARAPOA_GPU_CSR_SNAPSHOT
        const int node_id = g.node_off + r - 1;
        const char b = csr_base[node_id];
        const int p0 = csr_pred_off[node_id + t.window];
        const int p1 = csr_pred_off[node_id + t.window + 1];
        const int pred_base = g.node_off + g.edge_off;
#else
        const int v = order[g.node_off + r - 1];
        const Node& node = nodes[g.node_off + v];
#endif
        Storage* cur = row(r);
        for (int j = threadIdx.x; j < cols; j += blockDim.x) {
            const int s = (j > 0 &&
#ifdef PARAPOA_GPU_CSR_SNAPSHOT
                           b
#else
                           node.base
#endif
                           == read[j - 1]) ? match : mismatch;
            int value = kNegInf;
#ifdef PARAPOA_GPU_CSR_SNAPSHOT
            for (int q = p0; q < p1; ++q) {
                const Storage* prev = row(csr_preds[pred_base + q]);
#else
            for (int e = node.in_head; e >= 0; e = edges[g.edge_off + e].next_in) {
                const int predecessor = edges[g.edge_off + e].from;
                const Storage* prev = row(rank[g.node_off + predecessor] + 1);
#endif
                int candidate = prev[j] + gap;
                if (j > 0) candidate = max(candidate, prev[j - 1] + s);
                value = max(value, candidate);
            }
#ifndef PARAPOA_GPU_CSR_SNAPSHOT
            if (node.in_head < 0) {
                const Storage* prev = row(0);
                int candidate = prev[j] + gap;
                if (j > 0) candidate = max(candidate, prev[j - 1] + s);
                value = max(value, candidate);
            }
#endif
            cur[j] = value;
        }
        __syncthreads();
#ifdef PARAPOA_PARALLEL_SCAN
        __shared__ int warp_total[BlockThreads / kWarp];
        int carry = INT_MIN;
        for (int begin = 0; begin < cols; begin += BlockThreads) {
            const int j = begin + threadIdx.x;
            const int input_value = j < cols ? cur[j] - j * gap : INT_MIN;
            int aggregate;
            const int prefix =
                BlockInclusiveScan<BlockThreads, MaxOp>(input_value, warp_total, aggregate);
            if (j < cols) cur[j] = max(prefix, carry) + j * gap;
            carry = max(carry, aggregate);
            __syncthreads();
        }
#else
        if (threadIdx.x == 0) {
            int run = cur[0];
            for (int j = 1; j < cols; ++j) { run = max(cur[j], run + gap); cur[j] = run; }
        }
        __syncthreads();
#endif
    }
    if (threadIdx.x != 0) return;

    int best_r = -1, best = 0;
    for (int r = 1; r <= g.n; ++r) {
#ifdef PARAPOA_GPU_CSR_SNAPSHOT
        if (!csr_sink[g.node_off + r - 1]) continue;
#else
        const int v = order[g.node_off + r - 1];
        if (nodes[g.node_off + v].out_head >= 0) continue;
#endif
        const int h = row(r)[t.len];
        if (best_r < 0 || h > best) { best_r = r; best = h; }
    }
    int2* output = out + t.out_off;
    int cnt = 0, r = best_r, j = t.len;
    while (r != 0 || j != 0) {
        if (r == 0) { output[cnt++] = make_int2(0, j - 1); --j; continue; }
#ifdef PARAPOA_GPU_CSR_SNAPSHOT
        const int node_id = g.node_off + r - 1;
        const int p0 = csr_pred_off[node_id + t.window];
        const int p1 = csr_pred_off[node_id + t.window + 1];
        const int pred_base = g.node_off + g.edge_off;
        const char b = csr_base[node_id];
#else
        const int v = order[g.node_off + r - 1];
        const Node& node = nodes[g.node_off + v];
#endif
        const int h = row(r)[j];
        bool moved = false;
        if (j > 0) {
            const int s = (
#ifdef PARAPOA_GPU_CSR_SNAPSHOT
                           b
#else
                           node.base
#endif
                           == read[j - 1]) ? match : mismatch;
#ifdef PARAPOA_GPU_CSR_SNAPSHOT
            for (int q = p0; q < p1 && !moved; ++q) {
                const int p = csr_preds[pred_base + q];
#else
            for (int e = node.in_head; e >= 0 && !moved; e = edges[g.edge_off + e].next_in) {
                const int p = rank[g.node_off + edges[g.edge_off + e].from] + 1;
#endif
                if (h == row(p)[j - 1] + s) {
                    output[cnt++] = make_int2(r, j - 1);
                    r = p; --j; moved = true;
                }
            }
#ifndef PARAPOA_GPU_CSR_SNAPSHOT
            if (node.in_head < 0 && h == row(0)[j - 1] + s) {
                output[cnt++] = make_int2(r, j - 1);
                r = 0; --j; moved = true;
            }
#endif
        }
#ifdef PARAPOA_GPU_CSR_SNAPSHOT
        for (int q = p0; q < p1 && !moved; ++q) {
            const int p = csr_preds[pred_base + q];
#else
        for (int e = node.in_head; e >= 0 && !moved; e = edges[g.edge_off + e].next_in) {
            const int p = rank[g.node_off + edges[g.edge_off + e].from] + 1;
#endif
            if (h == row(p)[j] + gap) {
                output[cnt++] = make_int2(r, -1);
                r = p; moved = true;
            }
        }
#ifndef PARAPOA_GPU_CSR_SNAPSHOT
        if (node.in_head < 0 && !moved && h == row(0)[j] + gap) {
            output[cnt++] = make_int2(r, -1); r = 0; moved = true;
        }
#endif
        if (!moved && j > 0 && h == row(r)[j - 1] + gap) {
            output[cnt++] = make_int2(0, j - 1); --j; moved = true;
        }
        if (!moved) { cnt = -1; break; }
    }
    out_len[blockIdx.x] = cnt;
}

__global__ void FusionKernel(Graph* graphs, Node* nodes, Edge* edges, const int* order,
                             const Task* tasks, const int2* out, const int* out_len,
                             const char* input, const int* task_begin,
                             int first_window, int first_task, int step, int k, bool check) {
    const int w = first_window + blockIdx.x;
    if (threadIdx.x != 0) return;
    Graph& g = graphs[w];
    const int count = min(k, max(0, g.read_count - step));
    const int begin = task_begin[w] - first_task;
    for (int i = 0; i < count && !g.error; ++i) {
        const int t = begin + i;
        const Task task = tasks[t];
        const int cnt = out_len[t];
        if (cnt < 0) { g.error = 3; break; }
        const int2* path = out + task.out_off;
        int prev = -1, path_len = 0;
        for (int q = cnt - 1; q >= 0 && !g.error; --q) {
            const int2 p = path[q];
            if (p.y < 0) continue;
            if (p.y >= task.len || (check && p.y != path_len)) { g.error = 4; break; }
            const char base = input[task.read_off + p.y];
            int cur = -1;
            if (p.x == 0) {
                cur = NewNode(g, nodes, base);
            } else {
                const int old = order[g.node_off + p.x - 1];
                const Node& old_node = nodes[g.node_off + old];
                if (old_node.base == base) cur = old;
                else {
                    for (int a = 0; a < old_node.aligned_count; ++a) {
                        const int candidate = old_node.aligned[a];
                        if (nodes[g.node_off + candidate].base == base) {
                            cur = candidate; break;
                        }
                    }
                    if (cur < 0) {
                        int column[4];
                        const int length = old_node.aligned_count + 1;
                        for (int a = 0; a < old_node.aligned_count; ++a)
                            column[a] = old_node.aligned[a];
                        column[length - 1] = old;
                        cur = NewNode(g, nodes, base);
                        if (cur < 0) break;
                        Node& added = nodes[g.node_off + cur];
                        for (int a = 0; a < length; ++a) {
                            Node& peer = nodes[g.node_off + column[a]];
                            if (peer.aligned_count >= 3 || added.aligned_count >= 3) {
                                g.error = 5; break;
                            }
                            peer.aligned[peer.aligned_count++] = cur;
                            added.aligned[added.aligned_count++] = column[a];
                        }
                    }
                }
            }
            if (cur < 0 || g.error) break;
            if (prev >= 0 && prev != cur) AddEdge(g, nodes, edges, prev, cur);
            prev = cur;
            ++path_len;
        }
        if (check && !g.error && path_len != task.len) g.error = 4;
    }
}

__global__ void TopoKernel(Graph* graphs, const Node* nodes, const Edge* edges,
                           int* order, int* rank, int* indeg,
                           const int* task_begin, int first_window) {
    const int w = first_window + blockIdx.x;
    if (threadIdx.x != 0 || task_begin[w] == task_begin[w + 1]) return;
    Graph& g = graphs[w];
    if (g.error) return;
    const int n = g.n;
    for (int v = 0; v < n; ++v) indeg[g.node_off + v] = nodes[g.node_off + v].in_count;
    int tail = 0;
    for (int v = 0; v < n; ++v)
        if (indeg[g.node_off + v] == 0) order[g.node_off + tail++] = v;
    for (int head = 0; head < tail; ++head) {
        const int v = order[g.node_off + head];
        for (int e = nodes[g.node_off + v].out_head; e >= 0;
             e = edges[g.edge_off + e].next_out) {
            const int to = edges[g.edge_off + e].to;
            if (--indeg[g.node_off + to] == 0) order[g.node_off + tail++] = to;
        }
    }
    if (tail != n) { g.error = 6; return; }
    for (int i = 0; i < n; ++i) rank[g.node_off + order[g.node_off + i]] = i;
}

__global__ void ValidateKernel(Graph* graphs, const Node* nodes, const Edge* edges,
                               const int* order, const int* rank,
                               const int* task_begin, int windows) {
    const int w = blockIdx.x;
    if (w >= windows || threadIdx.x != 0 || task_begin[w] == task_begin[w + 1]) return;
    Graph& g = graphs[w];
    if (g.error) return;
    for (int i = 0; i < g.n; ++i) {
        const int v = order[g.node_off + i];
        if (v < 0 || v >= g.n || rank[g.node_off + v] != i) { g.error = 7; return; }
    }
    for (int v = 0; v < g.n; ++v) {
        const Node& node = nodes[g.node_off + v];
        if (node.base != 'A' && node.base != 'C' && node.base != 'G' && node.base != 'T') {
            g.error = 7; return;
        }
        int in_count = 0;
        for (int e = node.in_head; e >= 0; e = edges[g.edge_off + e].next_in) ++in_count;
        if (in_count != node.in_count) { g.error = 7; return; }
        for (int e = node.out_head; e >= 0; e = edges[g.edge_off + e].next_out) {
            const Edge& edge = edges[g.edge_off + e];
            if (edge.to < 0 || edge.to >= g.n || edge.weight <= 0 ||
                rank[g.node_off + v] >= rank[g.node_off + edge.to]) { g.error = 7; return; }
            int links = 0;
            for (int in = nodes[g.node_off + edge.to].in_head; in >= 0;
                 in = edges[g.edge_off + in].next_in)
                if (in == e) ++links;
            if (links != 1) { g.error = 7; return; }
        }
        for (int a = 0; a < node.aligned_count; ++a) {
            const int peer = node.aligned[a];
            if (peer < 0 || peer >= g.n || peer == v ||
                nodes[g.node_off + peer].base == node.base) { g.error = 7; return; }
            int back = 0;
            for (int b = 0; b < nodes[g.node_off + peer].aligned_count; ++b)
                if (nodes[g.node_off + peer].aligned[b] == v) ++back;
            if (back != 1) { g.error = 7; return; }
        }
    }
}

__global__ void ConsensusKernel(Graph* graphs, const Node* nodes, const Edge* edges,
                                const int* order, long long* score, int* predecessor,
                                char* consensus, int* lengths, int windows) {
    const int w = blockIdx.x;
    if (w >= windows || threadIdx.x != 0) return;
    Graph& g = graphs[w];
    if (g.error) return;
    if (g.n == 0) { lengths[w] = 0; return; }
    for (int i = 0; i < g.n; ++i) {
        const int v = order[g.node_off + i];
        int best_w = -1, best_p = -1;
        for (int e = nodes[g.node_off + v].in_head; e >= 0;
             e = edges[g.edge_off + e].next_in) {
            const Edge& edge = edges[g.edge_off + e];
            const int p = edge.from;
            if (edge.weight > best_w ||
                (best_p >= 0 && edge.weight == best_w &&
                 score[g.node_off + p] > score[g.node_off + best_p])) {
                best_w = edge.weight;
                best_p = p;
            }
        }
        predecessor[g.node_off + v] = best_p;
        score[g.node_off + v] = best_p < 0 ? 0 : score[g.node_off + best_p] + best_w;
    }
    int end = order[g.node_off];
    for (int i = 0; i < g.n; ++i) {
        const int v = order[g.node_off + i];
        if (score[g.node_off + v] > score[g.node_off + end]) end = v;
    }
    int len = 0;
    for (int v = end; v >= 0; v = predecessor[g.node_off + v]) ++len;
    lengths[w] = len;
    for (int v = end; v >= 0; v = predecessor[g.node_off + v])
        consensus[g.node_off + --len] = nodes[g.node_off + v].base;
}

__device__ bool HasEdge(const Graph& g, const Node* nodes, const Edge* edges,
                        int from, int to) {
    for (int e = nodes[g.node_off + from].out_head; e >= 0;
         e = edges[g.edge_off + e].next_out)
        if (edges[g.edge_off + e].to == to) return true;
    return false;
}

__global__ void GraphStatsKernel(const Graph* graphs, const Node* nodes, const Edge* edges,
                                 char* duplicate, int* duplicate_count, int windows) {
    const int w = blockIdx.x;
    if (w >= windows || threadIdx.x != 0) return;
    const Graph g = graphs[w];
    for (int v = 0; v < g.n; ++v) duplicate[g.node_off + v] = 0;
    for (int p = 0; p < g.n; ++p) {
        const Node& parent = nodes[g.node_off + p];
        for (int i = parent.out_head; i >= 0; i = edges[g.edge_off + i].next_out) {
            const int u = edges[g.edge_off + i].to;
            for (int j = edges[g.edge_off + i].next_out; j >= 0;
                 j = edges[g.edge_off + j].next_out) {
                const int v = edges[g.edge_off + j].to;
                if (nodes[g.node_off + u].base != nodes[g.node_off + v].base) continue;
                for (int e = nodes[g.node_off + u].out_head; e >= 0;
                     e = edges[g.edge_off + e].next_out) {
                    if (HasEdge(g, nodes, edges, v, edges[g.edge_off + e].to)) {
                        duplicate[g.node_off + u] = duplicate[g.node_off + v] = 1;
                        break;
                    }
                }
            }
        }
    }
    int count = 0;
    for (int v = 0; v < g.n; ++v) count += duplicate[g.node_off + v];
    duplicate_count[w] = count;
}

__global__ void ReduceStatsKernel(const Graph* graphs, const int* duplicates,
                                  Totals* totals, int windows) {
    if (blockIdx.x || threadIdx.x) return;
    Totals result{0, 0};
    for (int w = 0; w < windows; ++w) {
        result.nodes += graphs[w].n;
        result.duplicates += duplicates[w];
    }
    *totals = result;
}

__global__ void ConsensusOffsetsKernel(const int* lengths, int* offsets,
                                       int* total, int windows) {
    if (blockIdx.x || threadIdx.x) return;
    int sum = 0;
    for (int w = 0; w < windows; ++w) { offsets[w] = sum; sum += lengths[w]; }
    offsets[windows] = sum;
    *total = sum;
}

__global__ void CompactConsensusKernel(const Graph* graphs, const char* source,
                                       const int* lengths, const int* offsets,
                                       char* compact, int windows) {
    const int w = blockIdx.x;
    if (w >= windows) return;
    for (int i = threadIdx.x; i < lengths[w]; i += blockDim.x)
        compact[offsets[w] + i] = source[graphs[w].node_off + i];
}

template <class T> struct Buffer {
    T* ptr = nullptr;
    size_t capacity = 0;
    ~Buffer() { if (ptr) cudaFree(ptr); }
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void Reserve(size_t n) {
        n = std::max<size_t>(n, 1);
        if (n <= capacity) return;
        if (ptr) CUDA_CHECK(cudaFree(ptr));
        ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
        capacity = n;
    }
    void Upload(const std::vector<T>& data, size_t& bytes) {
        Reserve(data.size());
        if (!data.empty()) {
            CUDA_CHECK(cudaMemcpy(ptr, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
            bytes += data.size() * sizeof(T);
        }
    }
};

using Clock = std::chrono::steady_clock;
double Seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
template <class F> double Launch(F launch) {
    const auto start = Clock::now();
    launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    return Seconds(start);
}

struct Timings {
    double init = 0, csr = 0, pack = 0, align = 0, fusion = 0, topo = 0;
    double consensus = 0, graph_stats = 0, output_pack = 0;
    double h2d = 0, d2h = 0, scheduling = 0, state_export = 0, validation = 0;
    size_t h2d_bytes = 0, d2h_bytes = 0;
    int batches = 0, tasks = 0, int32_fallback_rounds = 0;
    long long dp_cells = 0;
    double initial_vram_mib = 0, peak_vram_mib = 0;
};

struct Engine {
    Buffer<Graph> graphs;
    Buffer<Node> nodes;
    Buffer<Edge> edges;
    Buffer<Read> reads;
    Buffer<char> input, consensus, duplicate, compact;
    Buffer<int> order, rank, indeg, predecessor, lengths, offsets, total_len;
    Buffer<long long> score;
    Buffer<int> duplicate_count, task_begin, out_len;
    Buffer<DPStorage> H;
    Buffer<Task> tasks;
    Buffer<int2> out;
    Buffer<State> states;
    Buffer<Totals> totals;
#ifdef PARAPOA_GPU_CSR_SNAPSHOT
    Buffer<char> csr_base, csr_sink;
    Buffer<int> csr_pred_count, csr_pred_off, csr_preds;
#endif
    std::vector<Graph> host_graphs;
    std::vector<Read> host_reads;
    std::vector<char> host_input;
    std::vector<State> host_states;
    std::vector<int> host_task_begin;
    Timings timing;
    size_t h_budget = 0;
    size_t out_budget = 0;

    void SampleVram() {
        size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        timing.peak_vram_mib = std::max(timing.peak_vram_mib,
                                        static_cast<double>(total - free) / (1024 * 1024));
    }

    void Prepare(const std::vector<poa::Window>& windows) {
        long long node_total = 0, edge_total = 0;
        for (const auto& window : windows) {
            const int backbone_off = static_cast<int>(host_input.size());
            host_input.insert(host_input.end(), window.backbone.begin(), window.backbone.end());
            long long cap = window.backbone.size();
            const int read_begin = static_cast<int>(host_reads.size());
            for (const auto& read : window.reads) {
                host_reads.push_back({static_cast<int>(host_input.size()), static_cast<int>(read.size())});
                host_input.insert(host_input.end(), read.begin(), read.end());
                cap += read.size();
            }
            if (cap > INT_MAX || node_total + cap > INT_MAX || edge_total + cap > INT_MAX ||
                host_input.size() > INT_MAX || host_reads.size() > INT_MAX)
                throw std::runtime_error("GPU-resident input exceeds 32-bit pool indexing");
            host_graphs.push_back({static_cast<int>(node_total), static_cast<int>(cap),
                                   static_cast<int>(edge_total), static_cast<int>(cap),
                                   read_begin, static_cast<int>(window.reads.size()),
                                   backbone_off, static_cast<int>(window.backbone.size()), 0, 0, 0});
            node_total += cap;
            edge_total += cap;
        }
        const auto copy_start = Clock::now();
        graphs.Upload(host_graphs, timing.h2d_bytes);
        reads.Upload(host_reads, timing.h2d_bytes);
        input.Upload(host_input, timing.h2d_bytes);
        timing.h2d += Seconds(copy_start);
        nodes.Reserve(node_total);
        edges.Reserve(edge_total);
        order.Reserve(node_total);
        rank.Reserve(node_total);
        indeg.Reserve(node_total);
        predecessor.Reserve(node_total);
        score.Reserve(node_total);
        consensus.Reserve(node_total);
        duplicate.Reserve(node_total);
        compact.Reserve(node_total);
        lengths.Reserve(windows.size());
        offsets.Reserve(windows.size() + 1);
        total_len.Reserve(1);
        duplicate_count.Reserve(windows.size());
        task_begin.Reserve(windows.size() + 1);
        states.Reserve(windows.size());
        totals.Reserve(1);
        host_states.resize(windows.size());
        host_task_begin.resize(windows.size() + 1);
        size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const size_t available_bytes = free / 10 * 5;
        h_budget = available_bytes / sizeof(DPStorage);
        if (const char* fixed = std::getenv("PARAPOA_H_BUDGET_BYTES")) {
            const size_t requested = std::stoull(fixed);
            if (!requested || requested > available_bytes)
                throw std::runtime_error("PARAPOA_H_BUDGET_BYTES exceeds available DP budget");
            if (std::getenv("PARAPOA_H_BUDGET_CELLS"))
                throw std::runtime_error("set only one DP budget override: BYTES or CELLS");
            h_budget = requested / sizeof(DPStorage);
        }
        if (const char* fixed = std::getenv("PARAPOA_H_BUDGET_CELLS")) {
            const size_t requested = std::stoull(fixed);
            if (!requested || requested > h_budget)
                throw std::runtime_error("PARAPOA_H_BUDGET_CELLS exceeds available DP budget");
            h_budget = requested;
        }
        H.Reserve(h_budget);
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        out_budget = free / 10 * 7 / sizeof(int2);
#ifdef PARAPOA_GPU_CSR_SNAPSHOT
        csr_base.Reserve(node_total);
        csr_sink.Reserve(node_total);
        csr_pred_count.Reserve(node_total + windows.size());
        csr_pred_off.Reserve(node_total + windows.size());
        csr_preds.Reserve(node_total + edge_total);
#endif
        SampleVram();
    }

    void ExportStates() {
        const int count = static_cast<int>(host_graphs.size());
        timing.state_export += Launch([&] {
            ExportStateKernel<<<(count + 127) / 128, 128>>>(graphs.ptr, states.ptr, count);
        });
        const auto start = Clock::now();
        CUDA_CHECK(cudaMemcpy(host_states.data(), states.ptr, count * sizeof(State),
                              cudaMemcpyDeviceToHost));
        timing.d2h += Seconds(start);
        timing.d2h_bytes += count * sizeof(State);
        for (int w = 0; w < count; ++w)
            if (host_states[w].error)
                throw std::runtime_error("GPU-resident graph error " +
                                         std::to_string(host_states[w].error) + " in window " +
                                         std::to_string(w));
    }

    std::vector<std::string> Run(const std::vector<poa::Window>& windows,
                                 int k, const poa::Scoring& sc, bool check,
                                 Totals& graph_totals) {
        const int count = static_cast<int>(windows.size());
        std::ofstream batch_csv;
        if (const char* path = std::getenv("PARAPOA_BATCH_CSV")) {
            batch_csv.open(path);
            if (!batch_csv) throw std::runtime_error(std::string("cannot write ") + path);
            batch_csv << "batch,step,first_window,last_window,tasks,dp_cells,out_pairs,dp_storage_bits\n";
        }
        std::ofstream sizes_csv;
        if (const char* path = std::getenv("PARAPOA_GRAPH_SIZES_CSV")) {
            sizes_csv.open(path);
            if (!sizes_csv) throw std::runtime_error(std::string("cannot write ") + path);
            sizes_csv << "step,window,nodes\n";
        }
        auto dump_sizes = [&](int step) {
            if (sizes_csv)
                for (int w = 0; w < count; ++w)
                    sizes_csv << step << ',' << w << ',' << host_states[w].n << '\n';
        };
        Prepare(windows);
        timing.init += Launch([&] {
            InitKernel<<<count, 128>>>(graphs.ptr, nodes.ptr, edges.ptr,
                                       order.ptr, rank.ptr, input.ptr, count);
        });
        ExportStates();
        dump_sizes(1);
        int max_reads = 0;
        for (const auto& window : windows)
            max_reads = std::max(max_reads, static_cast<int>(window.reads.size()));
        for (int step = 0; step < max_reads; step += k) {
            size_t round_h_budget = h_budget;
#ifdef PARAPOA_DP_INT16
            bool use_int32 = false;
            const int64_t max_abs = std::max({std::llabs(static_cast<int64_t>(sc.match)),
                std::llabs(static_cast<int64_t>(sc.mismatch)),
                std::llabs(static_cast<int64_t>(sc.gap))});
            for (int w = 0; w < count; ++w) {
                const Graph& g = host_graphs[w];
                for (int r = step; r < g.read_count && r < step + k; ++r) {
                    const int64_t steps = static_cast<int64_t>(host_states[w].n) +
                        host_reads[g.read_begin + r].len;
                    // Every finite path has at most n + read_len score terms.
                    // The looser int32 bound also keeps scan offsets and the
                    // negative-infinity accumulator well away from overflow.
                    if (max_abs && steps > (INT_MAX / 8) / max_abs)
                        throw std::runtime_error("scoring exceeds safe int32 DP range");
                    if (max_abs && steps > INT16_MAX / max_abs) use_int32 = true;
                }
            }
            if (use_int32) round_h_budget = h_budget / 2;
            if (use_int32) ++timing.int32_fallback_rounds;
#endif
#ifdef PARAPOA_GPU_CSR_SNAPSHOT
            timing.csr += Launch([&] {
                CsrSizeKernel<<<count, kThreads>>>(graphs.ptr, nodes.ptr, order.ptr,
                    csr_base.ptr, csr_sink.ptr, csr_pred_count.ptr, count);
            });
            timing.csr += Launch([&] {
                CsrPrefixKernel<<<count, kThreads>>>(graphs.ptr, csr_pred_count.ptr,
                    csr_pred_off.ptr, count);
            });
            timing.csr += Launch([&] {
                CsrFillKernel<<<count, kThreads>>>(graphs.ptr, nodes.ptr, edges.ptr,
                    order.ptr, rank.ptr, csr_pred_off.ptr, csr_preds.ptr, count);
            });
#endif
            const auto scheduling_start = Clock::now();
            host_task_begin[0] = 0;
            for (int w = 0; w < count; ++w) {
                const int remaining = std::max(0, host_graphs[w].read_count - step);
                host_task_begin[w + 1] = host_task_begin[w] + std::min(k, remaining);
            }
            timing.scheduling += Seconds(scheduling_start);
            const auto copy_start = Clock::now();
            CUDA_CHECK(cudaMemcpy(task_begin.ptr, host_task_begin.data(),
                                  (count + 1) * sizeof(int), cudaMemcpyHostToDevice));
            timing.h2d += Seconds(copy_start);
            timing.h2d_bytes += (count + 1) * sizeof(int);
            for (int first = 0; first < count;) {
                if (host_task_begin[first] == host_task_begin[first + 1]) { ++first; continue; }
                const auto batch_start = Clock::now();
                int last = first;
                size_t cells = 0, out_pairs = 0;
                while (last < count) {
                    size_t next_cells = 0, next_out = 0;
                    const Graph& g = host_graphs[last];
                    for (int r = step; r < g.read_count && r < step + k; ++r) {
                        const Read read = host_reads[g.read_begin + r];
                        next_cells += static_cast<size_t>(host_states[last].n + 1) * (read.len + 1);
                        next_out += host_states[last].n + read.len;
                    }
                    if (next_cells > round_h_budget || next_out > out_budget)
                        throw std::runtime_error("one window's snapshot group exceeds GPU batch pool");
                    if (last > first &&
                        (cells + next_cells > round_h_budget || out_pairs + next_out > out_budget)) break;
                    cells += next_cells;
                    out_pairs += next_out;
                    ++last;
                }
                const int first_task = host_task_begin[first];
                const int task_count = host_task_begin[last] - first_task;
                timing.scheduling += Seconds(batch_start);
                timing.dp_cells += static_cast<long long>(cells);
                if (batch_csv)
                    batch_csv << timing.batches + 1 << ',' << step / k + 1 << ',' << first
                              << ',' << last << ',' << task_count << ',' << cells << ','
                              << out_pairs << ',' <<
#ifdef PARAPOA_DP_INT16
                              (use_int32 ? 32 : 16)
#else
                              32
#endif
                              << '\n';
                tasks.Reserve(task_count);
                out.Reserve(out_pairs);
                out_len.Reserve(task_count);
                SampleVram();
                timing.pack += Launch([&] {
                    PackKernel<<<1, 1>>>(graphs.ptr, reads.ptr, tasks.ptr, first, last, step, k);
                });
                timing.align += Launch([&] {
#ifdef PARAPOA_DP_INT16
                    if (use_int32) {
                        AlignKernel<kAlignThreads, int><<<task_count, kAlignThreads>>>(
                            graphs.ptr, nodes.ptr, edges.ptr, order.ptr, rank.ptr, tasks.ptr,
                            input.ptr, reinterpret_cast<int*>(H.ptr), out.ptr, out_len.ptr,
                            sc.match, sc.mismatch, sc.gap
#ifdef PARAPOA_GPU_CSR_SNAPSHOT
                            , csr_base.ptr, csr_sink.ptr, csr_pred_off.ptr, csr_preds.ptr
#endif
                        );
                    } else
#endif
                    AlignKernel<kAlignThreads, DPStorage><<<task_count, kAlignThreads>>>(
                        graphs.ptr, nodes.ptr, edges.ptr, order.ptr, rank.ptr, tasks.ptr,
                        input.ptr, H.ptr, out.ptr, out_len.ptr, sc.match, sc.mismatch, sc.gap
#ifdef PARAPOA_GPU_CSR_SNAPSHOT
                        , csr_base.ptr, csr_sink.ptr, csr_pred_off.ptr, csr_preds.ptr
#endif
                    );
                });
                timing.fusion += Launch([&] {
                    FusionKernel<<<last - first, 128>>>(
                        graphs.ptr, nodes.ptr, edges.ptr, order.ptr, tasks.ptr, out.ptr,
                        out_len.ptr, input.ptr, task_begin.ptr, first, first_task, step, k, check);
                });
                timing.topo += Launch([&] {
                    TopoKernel<<<last - first, 128>>>(graphs.ptr, nodes.ptr, edges.ptr,
                        order.ptr, rank.ptr, indeg.ptr, task_begin.ptr, first);
                });
                ++timing.batches;
                timing.tasks += task_count;
                first = last;
            }
            if (check)
                timing.validation += Launch([&] {
                    ValidateKernel<<<count, 128>>>(graphs.ptr, nodes.ptr, edges.ptr,
                                                   order.ptr, rank.ptr, task_begin.ptr, count);
                });
            ExportStates();  // small sizes/error flags only; graphs never leave VRAM
            dump_sizes(step / k + 2);
        }
        timing.consensus += Launch([&] {
            ConsensusKernel<<<count, 128>>>(graphs.ptr, nodes.ptr, edges.ptr, order.ptr,
                score.ptr, predecessor.ptr, consensus.ptr, lengths.ptr, count);
        });
        timing.graph_stats += Launch([&] {
            GraphStatsKernel<<<count, 128>>>(graphs.ptr, nodes.ptr, edges.ptr,
                                             duplicate.ptr, duplicate_count.ptr, count);
        });
        timing.graph_stats += Launch([&] {
            ReduceStatsKernel<<<1, 1>>>(graphs.ptr, duplicate_count.ptr, totals.ptr, count);
        });
        timing.output_pack += Launch([&] {
            ConsensusOffsetsKernel<<<1, 1>>>(lengths.ptr, offsets.ptr, total_len.ptr, count);
        });
        timing.output_pack += Launch([&] {
            CompactConsensusKernel<<<count, 128>>>(graphs.ptr, consensus.ptr, lengths.ptr,
                                                    offsets.ptr, compact.ptr, count);
        });
        int compact_size = 0;
        std::vector<int> host_lengths(count);
        const auto copy_start = Clock::now();
        CUDA_CHECK(cudaMemcpy(host_lengths.data(), lengths.ptr, count * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&compact_size, total_len.ptr, sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<char> host_compact(compact_size);
        if (compact_size)
            CUDA_CHECK(cudaMemcpy(host_compact.data(), compact.ptr, compact_size,
                                  cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&graph_totals, totals.ptr, sizeof(Totals), cudaMemcpyDeviceToHost));
        timing.d2h += Seconds(copy_start);
        timing.d2h_bytes += count * sizeof(int) + sizeof(int) + compact_size + sizeof(Totals);
        SampleVram();
        std::vector<std::string> result;
        result.reserve(count);
        int off = 0;
        for (int w = 0; w < count; ++w) {
            if (host_lengths[w]) result.emplace_back(host_compact.data() + off, host_lengths[w]);
            else result.emplace_back();
            off += host_lengths[w];
        }
        if (off != compact_size) throw std::runtime_error("GPU consensus output size mismatch");
        return result;
    }
};

}  // namespace

int main(int argc, char** argv) {
    const poa::Options opt = poa::ParseOptions(argc, argv, "poa_gpu_resident", true);
    if (opt.score_bits != 0 || opt.scheduler != "auto" || opt.queue_workers != 0) {
        std::fprintf(stderr, "poa_gpu_resident: --score-bits, --scheduler and --queue-workers "
                             "are only supported by poa_gpu\n");
        return 2;
    }
    try {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
            std::fprintf(stderr, "poa_gpu_resident: no CUDA device available\n");
            return 77;
        }
        if (opt.device < 0 || opt.device >= count)
            throw std::runtime_error("GPU device index out of range");
        CUDA_CHECK(cudaSetDevice(opt.device));
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, opt.device));
        const auto load_start = Clock::now();
        const std::vector<poa::Window> windows = poa::ReadWindows(opt.in_path);
        const double load = Seconds(load_start);
        if (windows.empty()) throw std::runtime_error("empty window set");
        const auto run_start = Clock::now();
        Engine engine;
        size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        engine.timing.initial_vram_mib = static_cast<double>(total - free) / (1024 * 1024);
        engine.timing.peak_vram_mib = engine.timing.initial_vram_mib;
        Totals graph_totals{};
        const std::vector<std::string> consensus =
            engine.Run(windows, opt.k, opt.sc, opt.check, graph_totals);
        const double run = Seconds(run_start);
        std::ofstream file;
        if (!opt.out_path.empty()) {
            file.open(opt.out_path);
            if (!file) throw std::runtime_error("cannot write " + opt.out_path);
        }
        std::ostream& out = opt.out_path.empty() ? std::cout : file;
        for (size_t w = 0; w < windows.size(); ++w)
            out << ">w" << windows[w].id << '\n' << consensus[w] << '\n';
        const Timings& t = engine.timing;
        std::fprintf(stderr,
            "windows %zu  reads %zu  k %d  steps %d%s\n"
            "gpu       %s\n"
            "load      %.6f s\n"
            "initgpu   %.6f s\n"
            "csrgpu    %.6f s\n"
            "packgpu   %.6f s\n"
            "kernel    %.6f s\n"
            "fusegpu   %.6f s\n"
            "topogpu   %.6f s\n"
            "consgpu   %.6f s\n"
            "statsgpu  %.6f s\n"
            "outpack   %.6f s\n"
            "h2d       %.6f s  %zu bytes\n"
            "d2h       %.6f s  %zu bytes\n"
            "schedule  %.6f s\n"
            "stateexp  %.6f s\n"
            "validation %.6f s\n"
            "vram_initial_mib %.1f\n"
            "vram_peak_mib    %.1f\n"
            "tasks %d batches %d\n"
            "dp_cells %lld\n"
            "dp_int32_fallback_rounds %d\n"
            "total     %.6f s  (excluding load and output writing)\n"
            "graph     %.1f nodes/window, %lld duplicate nodes (%.2f%%)\n",
            windows.size(), engine.host_reads.size(), opt.k,
            windows.empty() ? 0 : static_cast<int>(([&] {
                size_t n = 0; for (const auto& w : windows) n = std::max(n, w.reads.size());
                return (n + opt.k - 1) / opt.k;
            })()), opt.check ? "  (checked)" : "", prop.name, load,
            t.init, t.csr, t.pack, t.align, t.fusion, t.topo, t.consensus, t.graph_stats,
            t.output_pack, t.h2d, t.h2d_bytes, t.d2h, t.d2h_bytes,
            t.scheduling, t.state_export, t.validation,
            t.initial_vram_mib, t.peak_vram_mib, t.tasks, t.batches, t.dp_cells,
            t.int32_fallback_rounds, run,
            windows.empty() ? 0.0 : static_cast<double>(graph_totals.nodes) / windows.size(),
            graph_totals.duplicates,
            graph_totals.nodes ? 100.0 * graph_totals.duplicates / graph_totals.nodes : 0.0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "poa_gpu_resident: %s\n", e.what());
        return 1;
    }
    return 0;
}
