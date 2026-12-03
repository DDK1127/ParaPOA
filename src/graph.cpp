#include "graph.hpp"

#include <algorithm>
#include <stdexcept>

namespace poa {

int Graph::AddNode(char base) {
    nodes_.push_back(Node{base, {}, {}, {}});
    return static_cast<int>(nodes_.size()) - 1;
}

void Graph::AddEdge(int from, int to, int weight) {
    for (Edge& e : nodes_[from].out) {
        if (e.to == to) {
            e.weight += weight;
            return;
        }
    }
    nodes_[from].out.push_back(Edge{to, weight});
    nodes_[to].in.push_back(from);
}

void Graph::Fuse(const std::string& seq, const Alignment& aln, int weight) {
    int prev = -1;

    if (aln.empty()) {  // first sequence: a plain chain
        for (char c : seq) {
            int cur = AddNode(c);
            if (prev >= 0) AddEdge(prev, cur, weight);
            prev = cur;
        }
        return;
    }

    for (const AlignedPair& p : aln) {
        if (p.pos < 0) continue;  // graph node skipped by the read
        char c = seq[p.pos];
        int cur;
        if (p.node < 0) {
            // Insertion: the read has a base that matches no node.
            cur = AddNode(c);
        } else if (nodes_[p.node].base == c) {
            // Match: reuse the node.
            cur = p.node;
        } else {
            // Mismatch: reuse a node in the same column with this base if one
            // exists (e.g. added by an earlier read); otherwise add one.
            cur = -1;
            for (int a : nodes_[p.node].aligned) {
                if (nodes_[a].base == c) {
                    cur = a;
                    break;
                }
            }
            if (cur < 0) {
                std::vector<int> column = nodes_[p.node].aligned;
                column.push_back(p.node);
                cur = AddNode(c);
                for (int a : column) {
                    nodes_[a].aligned.push_back(cur);
                    nodes_[cur].aligned.push_back(a);
                }
            }
        }
        if (prev >= 0 && prev != cur) AddEdge(prev, cur, weight);
        prev = cur;
    }
}

void Graph::TopoSort() {
    const int n = size();
    std::vector<int> indeg(n);
    for (int v = 0; v < n; ++v) indeg[v] = static_cast<int>(nodes_[v].in.size());

    order_.clear();
    order_.reserve(n);
    for (int v = 0; v < n; ++v)
        if (indeg[v] == 0) order_.push_back(v);

    // Kahn's algorithm, using order_ itself as the FIFO queue.
    for (size_t head = 0; head < order_.size(); ++head) {
        for (const Edge& e : nodes_[order_[head]].out)
            if (--indeg[e.to] == 0) order_.push_back(e.to);
    }
    if (static_cast<int>(order_.size()) != n)
        throw std::runtime_error("POA graph has a cycle");

    rank_.assign(n, 0);
    for (int i = 0; i < n; ++i) rank_[order_[i]] = i;
}

// Heaviest-bundle consensus (as in spoa): each node keeps its heaviest
// incoming edge (ties go to the predecessor with the higher score), and the
// consensus is traced back from the node with the highest score.
std::string Graph::Consensus() const {
    const int n = size();
    if (n == 0) return "";

    std::vector<long long> score(n, 0);
    std::vector<int> pred(n, -1);
    for (int v : order_) {
        int best_w = -1;
        for (int p : nodes_[v].in) {
            int w = 0;
            for (const Edge& e : nodes_[p].out)
                if (e.to == v) w = e.weight;
            if (w > best_w || (w == best_w && score[p] > score[pred[v]])) {
                best_w = w;
                pred[v] = p;
            }
        }
        if (pred[v] >= 0) score[v] = score[pred[v]] + best_w;
    }

    int end = order_[0];
    for (int v : order_)
        if (score[v] > score[end]) end = v;

    std::string out;
    for (int v = end; v >= 0; v = pred[v]) out.push_back(nodes_[v].base);
    std::reverse(out.begin(), out.end());
    return out;
}

}  // namespace poa
