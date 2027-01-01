// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "kt_v7r_math.h"

struct V9Record {
    std::string pattern;
    kt_uint128 base;
    unsigned bits;
    std::string prefix;
};

inline std::vector<V9Record> v9_records(int k_filter, uint64_t modulus,
                                        const std::string &manifest, const std::string &extra) {
    if (!modulus || k_filter < 0) throw std::runtime_error("invalid record filter or modulus");
    // The smallest power of two covering eight wheel periods is less than
    // sixteen periods. Leave at least one leading bit fixed on small bases.
    unsigned suffix = 0;
    while ((kt_uint128(1) << suffix) < kt_uint128(modulus) * 8) ++suffix;

    std::vector<V9Record> records;
    for (const auto &path : {manifest, extra}) {
        std::ifstream in(path);
        std::string line;
        if (!std::getline(in, line)) throw std::runtime_error("cannot read " + path);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line != "k\tpattern\tbase_dec" && line.rfind("k\tpattern\tbase_dec\t", 0) != 0)
            throw std::runtime_error("invalid record header in " + path);
        unsigned row = 1;
        while (std::getline(in, line)) {
            ++row;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            auto invalid = [&] {
                return std::runtime_error("invalid record in " + path + " at row " + std::to_string(row));
            };
            std::istringstream fields(line);
            std::string k, pattern, decimal;
            if (!std::getline(fields, k, '\t') || !std::getline(fields, pattern, '\t') ||
                !std::getline(fields, decimal, '\t')) throw invalid();
            if (k.empty() || k.size() > 2 || k[0] == '0' ||
                k.find_first_not_of("0123456789") != std::string::npos) throw invalid();
            const std::string stem = "KT" + k + "_P";
            if (pattern.rfind(stem, 0) != 0 || pattern.size() == stem.size() ||
                pattern.find_first_not_of("0123456789", stem.size()) != std::string::npos) throw invalid();
            kt_uint128 base = 0;
            const kt_uint128 limit = (kt_uint128(1) << 126) - 1;
            for (char c : decimal) {
                if (c < '0' || c > '9' || base > (limit - (c - '0')) / 10) throw invalid();
                base = base * 10 + (c - '0');
            }
            if (base < 2) throw invalid();
            if (k_filter && std::stoi(k) != k_filter) continue;
            unsigned bits = 0;
            for (auto v = base; v; v >>= 1) ++bits;
            std::string prefix = "0b";
            for (unsigned b = bits; b > std::min(suffix, bits - 1); --b)
                prefix += ((base >> (b - 1)) & 1) ? '1' : '0';
            records.push_back({pattern, base, bits, prefix});
        }
        if (in.bad()) throw std::runtime_error("error reading " + path);
    }
    if (records.empty()) throw std::runtime_error("no matching records");
    std::sort(records.begin(), records.end(), [](const V9Record &a, const V9Record &b) {
        return a.pattern == b.pattern ? a.base < b.base : a.pattern < b.pattern;
    });
    return records;
}
