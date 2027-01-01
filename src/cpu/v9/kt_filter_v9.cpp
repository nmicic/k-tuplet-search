// SPDX-License-Identifier: Apache-2.0
#include <chrono>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <sstream>
#include "filter.h"
#include "wheel.h"

using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;

static std::string decimal(U128 x) {
    std::string s;
    do { s += char('0' + x % 10); x /= 10; } while (x);
    return std::string(s.rbegin(), s.rend());
}

static U128 number(const std::string &s, U128 max = (U128(1) << 127) - 1) {
    U128 x = 0;
    for (char c : s) {
        if (c < '0' || c > '9' || x > (max - (c - '0')) / 10)
            throw std::invalid_argument("invalid number or out of range: " + s);
        x = x * 10 + c - '0';
    }
    if (!x || x > max) throw std::invalid_argument("expected positive integer: " + s);
    return x;
}

static const KTupletPattern &lookup(const char *name) {
    auto p = kt_pattern_by_name(name);
    if (!p) throw std::invalid_argument(std::string("unknown pattern: ") + name);
    return *p;
}

struct Totals {
    uint64_t l2, ext, line, fermat;
    std::vector<U128> hits;
    explicit Totals(const Result &r)
        : l2(r.rejected[L2]), ext(r.rejected[Ext]), line(r.rejected[Line]),
          fermat(r.rejected[Fermat]), hits(r.hits) {}
    bool matches(const Result &r) const {
        return l2 == r.rejected[L2] && ext == r.rejected[Ext] && line == r.rejected[Line]
            && fermat == r.rejected[Fermat] && hits == r.hits;
    }
};

// Outside the timer, compare every decision. On quotient wheels a dropped
// prime can move a rejection into L2. Check that change independently.
static std::vector<Totals> check(Filter &f, const KTupletPattern &p, const Work &w,
                                 uint64_t M, const std::vector<uint32_t> &dropped) {
    auto ref = f.run(V8, w, true);
    std::vector<Totals> results{Totals(ref)};
    for (auto q : dropped) {
        if (q >= 41) continue;
        for (size_t id = 0; id < w.size(); ++id) {
            if (ref.trace[id] == L2) continue;
            const U128 n = w.base + U128(id / w.count) * M + w.offsets[id % w.count];
            for (int i = 0; i < p.k; ++i)
                if ((n + p.offsets[i]) % q == 0) { ref.trace[id] = L2; break; }
        }
    }
    for (int i = 1; i < Variants; ++i) {
        auto r = f.run(Variant(i), w, true);
        if (r.hits != ref.hits) throw std::runtime_error(std::string(names[i]) + " hit mismatch");
        // The two complete tile sieves combine L2, ext-L2 and line into one decision.
        auto pos = std::mismatch(r.trace.begin(), r.trace.end(), ref.trace.begin(),
            [i](uint8_t a, uint8_t b) {
                return a == b || ((i == Tile || i == Words) && a == Line && b < Line);
            });
        if (pos.first != r.trace.end()) {
            size_t id = pos.first - r.trace.begin();
            U128 n = w.base + U128(id / w.count) * M + w.offsets[id % w.count];
            throw std::runtime_error(std::string(names[i]) + " decision mismatch at n=" + decimal(n));
        }
        results.emplace_back(r);
    }
    return results;
}

// Positive controls inject the actual record offset in a short segment.
// Check wheel admissibility explicitly, without building a huge wheel per row.
static void validate(const std::string &path) {
    std::ifstream records(path);
    std::string row;
    if (!std::getline(records, row)) throw std::runtime_error("cannot read " + path);
    constexpr uint64_t M = 7420738134810ULL;
    int count = 0;
    while (std::getline(records, row)) {
        std::istringstream input(row);
        int k;
        std::string name, base;
        if (!(input >> k >> name >> base)) throw std::runtime_error("invalid manifest row");
        const auto &p = lookup(name.c_str());
        const U128 n = number(base);
        if (p.k != k || n < (U128(1) << 64) || n >= (U128(1) << 126))
            throw std::runtime_error("invalid record " + base);
        uint64_t off = n % M;
        for (uint32_t q = 2; q <= 37; ++q)
            if (M % q == 0)
                for (int i = 0; i < k; ++i)
                    if ((off + p.offsets[i]) % q == 0) throw std::runtime_error("wheel rejected " + base);
        Filter f(p, M);
        // Place hits at different positions, including tails and word boundaries.
        constexpr unsigned edges[] = {0, 15, 16, 31, 32, 63, 64, 1023, 1024, 1030};
        unsigned t = size_t(count) < std::size(edges) ? edges[count] : (count * 113u) % 1031;
        const Work w{n - off - U128(t) * M, &off, 1, 1031};
        auto hits = check(f, p, w, M, {}).front().hits;
        if (!std::binary_search(hits.begin(), hits.end(), n))
            throw std::runtime_error("missed record " + base + " " + name);
        ++count;
    }
    if (records.bad() || !count) throw std::runtime_error("manifest read failed");
    std::cout << "PASS " << count << " records at 37# across " << Variants << " variants including GMP\n";
}

static void self_test() {
    const auto &p = lookup("KT19_P0");
    Wheel full(p, "37#", 0), ranks(p, "37#", 266112);
    if (full.count != ranks.count || !std::equal(full.offsets, full.offsets + full.count, ranks.offsets))
        throw std::runtime_error("CRT rank enumeration differs from v8");
    const U128 record = number("204480527545513119437376727");
    if (!std::binary_search(full.offsets, full.offsets + full.count, uint64_t(record % full.modulus)))
        throw std::runtime_error("known offset missing from canonical wheel");
    for (const char *expr : {"37#", "43#", "47#", "47#/31", "47#/17/31"}) {
        Wheel wheel(p, expr, 257);
        Filter f(p, wheel.modulus);
        U128 aligned = record / wheel.modulus * wheel.modulus;
        for (unsigned tiles : {1u, 15u, 16u, 17u, 63u, 64u, 65u, 1024u, 1031u})
            check(f, p, {aligned, wheel.offsets, wheel.count, tiles}, wheel.modulus, wheel.dropped);
    }
    std::cout << "PASS canonical wheel, CRT ranks and 45 full/partial segment comparisons\n";
}

static void usage() {
    std::cout <<
        "kt_filter_v9 --test | --validate-known MANIFEST.tsv\n"
        "kt_filter_v9 [--pattern KT19_P0] [--bits 100 | --tile-at DECIMAL]\n"
        "      [--wheel-expr '37#' | --primorial 11..14] [--tiles 16]\n"
        "      [--variant v8|primes|barrett|reuse|mont|tile|words|hybrid | --bench REPEATS]\n"
        "      [--sample OFFSET_COUNT]\n"
        "Search whole tiles starting at the first aligned base inside the bit band,\n"
        "or the tile containing DECIMAL. Default variant is v8. --bench compares all\n"
        "variants and prints CSV. --sample selects a fixed subset of wheel offsets.\n";
}

int main(int argc, char **argv) try {
    if (argc == 2 && std::string(argv[1]) == "--help") { usage(); return 0; }
    if (argc == 2 && std::string(argv[1]) == "--test") { self_test(); return 0; }
    if (argc == 3 && std::string(argv[1]) == "--validate-known") { validate(argv[2]); return 0; }

    std::string pattern = "KT19_P0", expr, variant;
    U128 at = 0;
    unsigned bits = 0, tiles = 16, repeats = 0;
    size_t sample = 0;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (++i == argc) throw std::invalid_argument("missing value for " + arg);
        std::string value = argv[i];
        if (arg == "--pattern") pattern = value;
        else if (arg == "--bits") bits = number(value, 126);
        else if (arg == "--tile-at") at = number(value);
        else if (arg == "--tiles") tiles = number(value, 1000000000);
        else if (arg == "--sample") sample = number(value, 1ULL << 29);
        else if (arg == "--bench") repeats = number(value, 1000);
        else if (arg == "--variant") variant = value;
        else if ((arg == "--wheel-expr" || arg == "--primorial") && expr.empty()) {
            if (arg == "--wheel-expr") expr = value;
            else {
                int idx = number(value, 14);
                if (idx < 11) throw std::invalid_argument("expected --primorial 11..14");
                expr = std::array<const char *, 4>{"37#", "41#", "43#", "47#"}[idx - 11];
            }
        } else throw std::invalid_argument("unknown or conflicting option: " + arg);
    }
    if (bits && at) throw std::invalid_argument("choose --bits or --tile-at");
    if (!bits) bits = 100;
    if (bits < 65) throw std::invalid_argument("--bits must be in 65..126");
    if (repeats && !variant.empty()) throw std::invalid_argument("--bench runs all variants");
    if (variant.empty()) variant = "v8";
    auto selected = std::find(std::begin(names), std::end(names), variant);
    if (selected == std::end(names)) throw std::invalid_argument("unknown variant " + variant);

    const auto &p = lookup(pattern.c_str());
    auto start = Clock::now();
    Wheel wheel(p, expr.empty() ? "37#" : expr, sample,
                repeats ? (128ULL << 20) / tiles : SIZE_MAX);
    const auto M = wheel.modulus;
    const U128 first = at ? at / M * M : ((U128(1) << (bits - 1)) + M - 1) / M * M;
    const U128 end = first + U128(tiles) * M;
    if (first < 864 || end > (U128(1) << (at ? 126 : bits)))
        throw std::invalid_argument("tile range outside supported band");
    const Work w{first, wheel.offsets, wheel.count, tiles};
    Filter filter(p, M);
    std::cerr << p.name << " " << wheel.name << " offsets=" << w.count << "/" << wheel.total
              << " tiles=" << tiles << " candidates=" << w.size()
              << " interval=[" << decimal(first) << "," << decimal(end) << ")"
              << " setup_s=" << Seconds(Clock::now() - start).count() << "\n";

    std::vector<Totals> expected;
    if (repeats) {
        expected = check(filter, p, w, M, wheel.dropped);
        std::cerr << "PASS all candidate decisions and GMP hits\n";
    }
    std::cout << "pattern,wheel,base,offsets,total_offsets,tiles,candidates,variant,run,"
                 "seconds,Mcand_s,l2_rej,ext_rej,line_in,passed_line,passed_fermat,hits\n";
    // Rotate the starting variant so that run order is not tied to one method.
    for (unsigned rep = 0; rep < std::max(1u, repeats); ++rep) {
        for (int j = 0; j < (repeats ? Variants : 1); ++j) {
            Variant v = Variant(repeats ? (j + rep) % Variants : selected - names);
            start = Clock::now();
            auto r = filter.run(v, w);
            double s = Seconds(Clock::now() - start).count();
            if (repeats && !expected[v].matches(r)) throw std::runtime_error("timed pass mismatch");
            std::cout << p.name << ',' << wheel.name << ',' << decimal(first) << ',' << w.count
                      << ',' << wheel.total << ',' << tiles << ',' << w.size() << ',' << names[v]
                      << ',' << rep + 1 << ',' << std::setprecision(9) << s << ',' << w.size() / (s * 1e6) << ',';
            if (v != Tile && v != Words)
                std::cout << r.rejected[L2] << ',' << r.rejected[Ext] << ','
                          << r.rejected[Line] + r.passed_line();
            else std::cout << ",,";
            std::cout << ',' << r.passed_line() << ',' << r.hits.size() + r.rejected[Prover]
                      << ',' << r.hits.size() << std::endl;
            if (rep == 0 && j == 0)
                for (U128 n : r.hits) std::cerr << "HIT " << p.name << " " << decimal(n) << '\n';
        }
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << "kt_filter_v9: " << e.what() << '\n';
    return 1;
}
