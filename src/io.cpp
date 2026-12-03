#include "io.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace poa {

namespace {

std::ifstream Open(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    return in;
}

// Next line that is neither empty nor a comment; false at end of file.
bool NextLine(std::istream& in, std::string& line) {
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty() && line[0] != '#') return true;
    }
    return false;
}

}  // namespace

std::vector<Window> ReadWindows(const std::string& path) {
    std::ifstream in = Open(path);
    std::vector<Window> windows;
    std::string line;
    while (NextLine(in, line)) {
        std::istringstream header(line);
        std::string tag;
        int n = -1;
        Window w;
        if (!(header >> tag >> w.id >> n) || tag != "W" || n < 0)
            throw std::runtime_error(path + ": bad window header: " + line);
        if (!NextLine(in, w.backbone))
            throw std::runtime_error(path + ": missing backbone of window " + std::to_string(w.id));
        w.reads.resize(n);
        for (auto& r : w.reads)
            if (!NextLine(in, r))
                throw std::runtime_error(path + ": missing reads in window " + std::to_string(w.id));
        windows.push_back(std::move(w));
    }
    return windows;
}

std::map<std::string, std::string> ReadFasta(const std::string& path) {
    std::ifstream in = Open(path);
    std::map<std::string, std::string> seqs;
    std::string line, name;
    while (NextLine(in, line)) {
        if (line[0] == '>') {
            name = line.substr(1, line.find_first_of(" \t") - 1);
            seqs[name];
        } else if (!name.empty()) {
            seqs[name] += line;
        }
    }
    return seqs;
}

}  // namespace poa
