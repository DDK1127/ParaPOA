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

std::vector<int> Graph::Fuse(const std::string& seq, const Alignment& aln, int weight) {
    std::vector<int> path;
    path.reserve(seq.size());
    int prev = -1;

    if (aln.empty()) {  // first sequence: a plain chain
        for (char c : seq) {
            int cur = AddNode(c);
            if (prev >= 0) AddEdge(prev, cur, weight);
            path.push_back(cur);
            prev = cur;
        }
        return path;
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
        path.push_back(cur);
        prev = cur;
    }
    return path;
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

namespace {

bool HasEdge(const Node& from, int to) {
    for (const Edge& e : from.out)
        if (e.to == to) return true;
    return false;
}

std::string Where(int v) { return "node " + std::to_string(v) + ": "; }

}  // namespace

std::string Graph::Validate() const {
    const int n = size();
    for (int v = 0; v < n; ++v) {
        const Node& node = nodes_[v];
        if (std::string("ACGT").find(node.base) == std::string::npos)
            return Where(v) + "base is not A/C/G/T";

        std::vector<int> seen;
        for (const Edge& e : node.out) {
            if (e.to < 0 || e.to >= n) return Where(v) + "edge to a missing node";
            if (e.to == v) return Where(v) + "self loop";
            if (e.weight <= 0) return Where(v) + "edge with weight <= 0";
            if (std::find(seen.begin(), seen.end(), e.to) != seen.end())
                return Where(v) + "repeated edge to " + std::to_string(e.to);
            seen.push_back(e.to);
            const auto& in = nodes_[e.to].in;
            if (std::count(in.begin(), in.end(), v) != 1)
                return Where(v) + "edge to " + std::to_string(e.to) + " missing from its in-list";
        }
        for (int p : node.in) {
            if (p < 0 || p >= n || !HasEdge(nodes_[p], v))
                return Where(v) + "in-list has " + std::to_string(p) + " without a matching edge";
        }

        std::string column(1, node.base);
        for (int a : node.aligned) {
            if (a < 0 || a >= n || a == v) return Where(v) + "bad aligned node";
            const auto& back = nodes_[a].aligned;
            if (std::count(back.begin(), back.end(), v) != 1)
                return Where(v) + "aligned with " + std::to_string(a) + " only one way";
            if (column.find(nodes_[a].base) != std::string::npos)
                return Where(v) + "two nodes with the same base in one column";
            column.push_back(nodes_[a].base);
        }
    }

    if (static_cast<int>(order_.size()) != n || static_cast<int>(rank_.size()) != n)
        return "order is stale (call TopoSort)";
    for (int i = 0; i < n; ++i)
        if (order_[i] < 0 || order_[i] >= n || rank_[order_[i]] != i) return "order and rank disagree";
    for (int v = 0; v < n; ++v)
        for (const Edge& e : nodes_[v].out)
            if (rank_[v] >= rank_[e.to]) return Where(v) + "order is not topological";
    return "";
}

std::string Graph::ValidatePath(const std::string& seq, const std::vector<int>& path) const {
    if (path.size() != seq.size()) return "path length differs from sequence length";
    for (size_t i = 0; i < path.size(); ++i) {
        if (path[i] < 0 || path[i] >= size()) return "path has a missing node";
        if (nodes_[path[i]].base != seq[i])
            return "path spells a different base at position " + std::to_string(i);
        if (i > 0 && !HasEdge(nodes_[path[i - 1]], path[i]))
            return "path uses a missing edge at position " + std::to_string(i);
    }
    return "";
}

int Graph::CountDuplicateNodes() const {
    const int n = size();
    std::vector<char> dup(n, 0);
    for (int p = 0; p < n; ++p) {
        const auto& succ = nodes_[p].out;
        for (size_t i = 0; i < succ.size(); ++i) {
            for (size_t j = i + 1; j < succ.size(); ++j) {
                const Node& u = nodes_[succ[i].to];
                const Node& w = nodes_[succ[j].to];
                if (u.base != w.base) continue;
                for (const Edge& e : u.out) {
                    if (HasEdge(w, e.to)) {
                        dup[succ[i].to] = dup[succ[j].to] = 1;
                        break;
                    }
                }
            }
        }
    }
    return static_cast<int>(std::count(dup.begin(), dup.end(), 1));
}

}  // namespace poa
