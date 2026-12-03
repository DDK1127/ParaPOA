#include "align.hpp"

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <vector>

namespace poa {

namespace {
constexpr int kNegInf = INT_MIN / 2;
}

// DP table H has one row per graph node (in topological order) plus a
// virtual start row 0, and one column per read position plus column 0.
//
//   H[v][j] = max( max_{p in pred(v)} H[p][j-1] + s(base(v), seq[j-1]),  // diagonal
//                  max_{p in pred(v)} H[p][j]   + gap,                     // up (deletion)
//                  H[v][j-1] + gap )                                       // left (insertion)
//
// Nodes without predecessors use row 0 as their only predecessor.
Alignment Align(const Graph& graph, const std::string& seq, const Scoring& sc,
                int64_t* cells) {
    const int n = graph.size();
    const int len = static_cast<int>(seq.size());
    if (n == 0) return {};

    const auto& nodes = graph.nodes();
    const auto& order = graph.order();
    const auto& rank = graph.rank();
    const int cols = len + 1;

    std::vector<int> H(static_cast<size_t>(n + 1) * cols, kNegInf);
    auto row = [&](int r) { return H.data() + static_cast<size_t>(r) * cols; };

    for (int j = 0; j < cols; ++j) row(0)[j] = j * sc.gap;

    std::vector<int> preds;
    auto pred_rows = [&](int v) {
        preds.clear();
        for (int p : nodes[v].in) preds.push_back(rank[p] + 1);
        if (preds.empty()) preds.push_back(0);
    };

    for (int r = 1; r <= n; ++r) {
        const int v = order[r - 1];
        const char base = nodes[v].base;
        int* cur = row(r);
        pred_rows(v);

        // Diagonal and up moves only read predecessor rows, so every column
        // is independent here (this is the part that parallelizes easily).
        for (int p : preds) {
            const int* prev = row(p);
            cur[0] = std::max(cur[0], prev[0] + sc.gap);
            for (int j = 1; j < cols; ++j) {
                int s = (base == seq[j - 1]) ? sc.match : sc.mismatch;
                cur[j] = std::max(cur[j], std::max(prev[j - 1] + s, prev[j] + sc.gap));
            }
        }
        // Left move: a running maximum along the row (serial dependency).
        for (int j = 1; j < cols; ++j) cur[j] = std::max(cur[j], cur[j - 1] + sc.gap);
    }
    if (cells) *cells += static_cast<int64_t>(n) * len;

    // Global alignment ends at a sink node, after the last read base.
    int best_r = -1;
    for (int r = 1; r <= n; ++r) {
        if (!nodes[order[r - 1]].out.empty()) continue;
        if (best_r < 0 || row(r)[len] > row(best_r)[len]) best_r = r;
    }

    Alignment aln;
    int r = best_r, j = len;
    while (r != 0 || j != 0) {
        if (r == 0) {  // read bases before the first node
            aln.push_back({-1, j - 1});
            --j;
            continue;
        }
        const int v = order[r - 1];
        const int h = row(r)[j];
        pred_rows(v);
        bool moved = false;
        if (j > 0) {
            int s = (nodes[v].base == seq[j - 1]) ? sc.match : sc.mismatch;
            for (int p : preds) {
                if (h == row(p)[j - 1] + s) {
                    aln.push_back({v, j - 1});
                    r = p;
                    --j;
                    moved = true;
                    break;
                }
            }
        }
        if (!moved) {
            for (int p : preds) {
                if (h == row(p)[j] + sc.gap) {
                    aln.push_back({v, -1});
                    r = p;
                    moved = true;
                    break;
                }
            }
        }
        if (!moved && j > 0 && h == row(r)[j - 1] + sc.gap) {
            aln.push_back({-1, j - 1});
            --j;
            moved = true;
        }
        if (!moved) throw std::logic_error("traceback failed");
    }
    std::reverse(aln.begin(), aln.end());
    return aln;
}

}  // namespace poa
