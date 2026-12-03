// Small hand-checked cases (the examples from the proposal).
#include <cstdio>
#include <string>
#include <vector>

#include "align.hpp"
#include "graph.hpp"

namespace {

int failures = 0;

void Check(bool ok, const char* what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    failures += !ok;
}

// Builds a graph from `seqs`, aligning each group of k sequences against the
// same snapshot before fusing them.
poa::Graph Build(const std::vector<std::string>& seqs, int k) {
    poa::Scoring sc;
    poa::Graph g;
    g.Fuse(seqs[0], {});
    g.TopoSort();
    for (size_t i = 1; i < seqs.size(); i += k) {
        std::vector<poa::Alignment> alns;
        for (size_t r = i; r < seqs.size() && r < i + k; ++r) alns.push_back(poa::Align(g, seqs[r], sc));
        for (size_t r = i; r < seqs.size() && r < i + k; ++r) g.Fuse(seqs[r], alns[r - i]);
        g.TopoSort();
    }
    return g;
}

}  // namespace

int main() {
    // Figure 1 of the proposal: r2 has a substitution, r3 a deletion.
    {
        poa::Graph g = Build({"ACGTA", "ACTTA", "ACGA"}, 1);
        Check(g.size() == 6, "figure 1: graph has 6 nodes (one extra T)");
        Check(g.Consensus() == "ACGTA", "figure 1: consensus is ACGTA");
    }
    {
        poa::Graph g = Build({"ACGTA", "ACTTA", "ACGA"}, 2);
        Check(g.size() == 6 && g.Consensus() == "ACGTA",
              "figure 1 with k=2: same graph and consensus as k=1");
    }

    // Same substitution in two reads of one snapshot group: the second read
    // reuses the T node added by the first (aligned-node lookup in Fuse).
    {
        poa::Graph g = Build({"ACGTA", "ACTTA", "ACTTA"}, 2);
        Check(g.size() == 6, "substitution twice, k=2: T node is shared");
    }

    // Same insertion in two reads: sequential POA shares the new C node, but
    // with k=2 neither read sees the other's C, so it is added twice and its
    // votes are split. This is the accuracy risk of snapshot-parallel POA.
    {
        poa::Graph seq = Build({"ACGTA", "ACGCTA", "ACGCTA"}, 1);
        poa::Graph snap = Build({"ACGTA", "ACGCTA", "ACGCTA"}, 2);
        Check(seq.size() == 6, "insertion twice, k=1: one new C node");
        Check(snap.size() == 7, "insertion twice, k=2: two duplicate C nodes");
        Check(seq.Consensus() == "ACGCTA", "insertion twice, k=1: consensus keeps the C");
    }

    std::printf("%s\n", failures ? "SOME TESTS FAILED" : "all tests passed");
    return failures ? 1 : 0;
}
