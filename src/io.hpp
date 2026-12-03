// Input/output formats.
//
// Windows file (text):
//   # comment lines are ignored
//   W <window_id> <num_reads>
//   <backbone sequence>
//   <read 1>
//   ...
//   <read num_reads>
//
// Sequences (truth, consensus) are written as FASTA with names "w<window_id>".
#pragma once

#include <map>
#include <string>
#include <vector>

namespace poa {

struct Window {
    int id = 0;
    std::string backbone;
    std::vector<std::string> reads;
};

std::vector<Window> ReadWindows(const std::string& path);

// name -> sequence
std::map<std::string, std::string> ReadFasta(const std::string& path);

}  // namespace poa
