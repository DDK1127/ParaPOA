// Hand-checked cases plus a randomized structure test.
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "align.hpp"
#include "graph.hpp"

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failures += !ok;
}

// Builds a graph from seqs[0] (backbone) and the reads seqs[1..], aligning
// each group of k reads against the same snapshot before fusing them. If
// `error` is given, every fused path and graph is validated and the first
// problem is stored there.
poa::Graph Build(const std::vector<std::string>& seqs, int k, std::string* error = nullptr) {
    poa::Scoring sc;
    poa::Graph g;
    g.Fuse(seqs[0], {});
    g.TopoSort();
    for (size_t i = 1; i < seqs.size(); i += k) {
        const size_t end = std::min(seqs.size(), i + k);
        std::vector<poa::Alignment> alns;
        for (size_t r = i; r < end; ++r) alns.push_back(poa::Align(g, seqs[r], sc));
        for (size_t r = i; r < end; ++r) {
            std::vector<int> path = g.Fuse(seqs[r], alns[r - i]);
            if (error && error->empty()) *error = g.ValidatePath(seqs[r], path);
        }
        g.TopoSort();
        if (error && error->empty()) *error = g.Validate();
    }
    return g;
}

std::string Mutate(const std::string& s, std::mt19937& rng, double sub, double ins, double del) {
    std::uniform_real_distribution<double> u(0, 1);
    std::uniform_int_distribution<int> b(0, 3);
    const char* bases = "ACGT";
    std::string out;
    for (char c : s) {
        double r = u(rng);
        if (r < del) {
        } else if (r < del + sub) {
            char x;
            do x = bases[b(rng)]; while (x == c);
            out.push_back(x);
        } else {
            out.push_back(c);
        }
        if (u(rng) < ins) out.push_back(bases[b(rng)]);
    }
    return out;
}

}  // namespace

int main() {
    // Figure 1 of the proposal: r2 has a substitution, r3 a deletion.
    {
        poa::Graph g = Build({"ACGTA", "ACTTA", "ACGA"}, 1);
        Check(g.size() == 6, "figure 1: graph has 6 nodes (one extra T)");
        Check(g.Consensus() == "ACGTA", "figure 1: consensus is ACGTA");
        Check(g.Validate().empty(), "figure 1: graph is valid");
    }
    {
        poa::Graph g = Build({"ACGTA", "ACTTA", "ACGA"}, 2);
        Check(g.size() == 6 && g.Consensus() == "ACGTA",
              "figure 1 with k=2: same graph and consensus as k=1");
    }

    // Deletion: the read skips a node, which adds an edge but no node. With
    // a majority of reads skipping it, the consensus drops the base.
    {
        poa::Graph g = Build({"ACGTA", "ACGA"}, 1);
        Check(g.size() == 5, "deletion: no new node");
        poa::Graph m = Build({"ACGTA", "ACGA", "ACGA", "ACGA"}, 1);
        Check(m.Consensus() == "ACGA", "deletion in most reads: consensus drops the T");
    }

    // Substitution in two reads of one snapshot group: the second read
    // reuses the T node added by the first (aligned-node lookup in Fuse).
    {
        poa::Graph g = Build({"ACGTA", "ACTTA", "ACTTA"}, 2);
        Check(g.size() == 6, "substitution twice, k=2: T node is shared");
        Check(g.CountDuplicateNodes() == 0, "substitution twice, k=2: no duplicate nodes");
    }

    // Insertion in two reads: sequential POA shares the new C node, but with
    // k=2 neither read sees the other's C, so it is added twice and its votes
    // are split. This is the accuracy risk of snapshot-parallel POA.
    {
        poa::Graph seq = Build({"ACGTA", "ACGCTA", "ACGCTA"}, 1);
        poa::Graph snap = Build({"ACGTA", "ACGCTA", "ACGCTA"}, 2);
        Check(seq.size() == 6, "insertion twice, k=1: one new C node");
        Check(snap.size() == 7, "insertion twice, k=2: two C nodes");
        Check(seq.CountDuplicateNodes() == 0, "insertion twice, k=1: no duplicate nodes");
        Check(snap.CountDuplicateNodes() == 2, "insertion twice, k=2: the two C nodes are duplicates");
        Check(seq.Consensus() == "ACGCTA", "insertion twice, k=1: consensus keeps the C");
    }

    // Multi-branch graph: a substitution, a deletion and an insertion at
    // different places, so several nodes have more than one predecessor. A
    // later read that combines two variants must follow both existing
    // branches instead of adding nodes.
    {
        std::string err;
        std::vector<std::string> seqs = {"ACGTACGT", "ACTTACGT", "ACGTAGGT", "ACGACGT",
                                         "ACGTTACGT", "ACGTACGT", "ACGTACGT", "ACGTACGT"};
        poa::Graph g = Build(seqs, 1, &err);
        Check(err.empty(), "multi-branch: paths and graph valid" + (err.empty() ? "" : " (" + err + ")"));
        Check(g.size() == 11, "multi-branch: 8 + 3 variant nodes");
        int multi = 0;
        for (const auto& n : g.nodes()) multi += n.in.size() > 1;
        Check(multi >= 3, "multi-branch: several nodes with more than one predecessor");
        Check(g.Consensus() == "ACGTACGT", "multi-branch: consensus is the majority sequence");

        seqs.push_back("ACTTAGGT");  // both substitutions at once
        poa::Graph g2 = Build(seqs, 1);
        Check(g2.size() == 11, "multi-branch: read with two known variants adds no nodes");
    }

    // Randomized: many noisy windows for several k; every fused path must
    // spell its read and every graph must stay a valid DAG.
    {
        std::mt19937 rng(12345);
        std::uniform_int_distribution<int> b(0, 3);
        std::string first_error;
        int runs = 0;
        for (int w = 0; w < 40; ++w) {
            std::string truth;
            for (int i = 0; i < 150; ++i) truth.push_back("ACGT"[b(rng)]);
            std::vector<std::string> seqs = {Mutate(truth, rng, 0.01, 0.01, 0.01)};
            for (int r = 0; r < 15; ++r) seqs.push_back(Mutate(truth, rng, 0.05, 0.05, 0.05));
            for (int k : {1, 2, 3, 8, 15}) {
                std::string err;
                Build(seqs, k, &err);
                ++runs;
                if (!err.empty() && first_error.empty())
                    first_error = "window " + std::to_string(w) + " k=" + std::to_string(k) + ": " + err;
            }
        }
        Check(first_error.empty(), "random: " + std::to_string(runs) + " graphs valid" +
                                       (first_error.empty() ? "" : " (" + first_error + ")"));
    }

    std::printf("%s\n", failures ? "SOME TESTS FAILED" : "all tests passed");
    return failures ? 1 : 0;
}
