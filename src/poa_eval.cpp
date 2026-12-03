// Compares two FASTA files sequence by sequence (matched by name) and
// reports edit distance and identity.
//
// Usage: poa_eval query.fa reference.fa
//
// Identity of one window = 1 - edit_distance / len(reference).
// Use the truth as reference to measure accuracy, or the k = 1 consensus as
// reference to measure how much snapshot-parallel POA changes the result.
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "io.hpp"

namespace {

int EditDistance(const std::string& a, const std::string& b) {
    std::vector<int> prev(b.size() + 1), cur(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j) prev[j] = static_cast<int>(j);
    for (size_t i = 1; i <= a.size(); ++i) {
        cur[0] = static_cast<int>(i);
        for (size_t j = 1; j <= b.size(); ++j)
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1])});
        std::swap(prev, cur);
    }
    return prev[b.size()];
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: poa_eval query.fa reference.fa\n");
        return 2;
    }
    try {
        auto query = poa::ReadFasta(argv[1]);
        auto ref = poa::ReadFasta(argv[2]);

        size_t compared = 0, exact = 0, missing = 0;
        long long total_ed = 0, total_len = 0;
        double min_identity = 1.0;
        for (const auto& [name, r] : ref) {
            auto it = query.find(name);
            if (it == query.end()) {
                ++missing;
                continue;
            }
            int ed = EditDistance(it->second, r);
            ++compared;
            exact += (ed == 0);
            total_ed += ed;
            total_len += static_cast<long long>(r.size());
            if (!r.empty()) min_identity = std::min(min_identity, 1.0 - double(ed) / r.size());
        }
        double identity = total_len ? 1.0 - double(total_ed) / total_len : 0.0;
        std::printf("compared %zu  missing %zu  exact %zu (%.1f%%)\n", compared, missing, exact,
                    compared ? 100.0 * exact / compared : 0.0);
        std::printf("edit distance %lld over %lld bases\n", total_ed, total_len);
        std::printf("identity %.5f  (worst window %.5f)\n", identity, min_identity);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "poa_eval: %s\n", e.what());
        return 1;
    }
    return 0;
}
