// SPDX-License-Identifier: Apache-2.0
// Bounded sequential search. One process per GPU, one owner per wheel tile.
#include <chrono>
#include <iomanip>
#include <iostream>
#include <climits>
#include "kt_v9_kernel.cuh"
#include "kt_v9_records.h"
#include "filter.h" // CPU v9 oracle and common GMP interface
#include "wheel.h"

using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;
using v9::Counters;

static void cuda_check(cudaError_t rc, const char *what) {
    if (rc != cudaSuccess)
        throw std::runtime_error(std::string(what) + " failed: " + cudaGetErrorString(rc));
}
#define CUDA_OK(expr) cuda_check((expr), #expr)

template<class T> struct Device {
    T *ptr = nullptr;
    explicit Device(size_t n) { if (n) CUDA_OK(cudaMalloc(&ptr, n * sizeof(T))); }
    ~Device() { if (ptr) cudaFree(ptr); }
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
    void upload(const T *data, size_t n) {
        CUDA_OK(cudaMemcpy(ptr, data, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    void read(T *data, size_t n) const {
        CUDA_OK(cudaMemcpy(data, ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
};

static std::string decimal(U128 x) {
    std::string s;
    do { s += char('0' + x % 10); x /= 10; } while (x);
    return std::string(s.rbegin(), s.rend());
}

static U128 number(const std::string &text, U128 limit) {
    U128 x = 0;
    for (char c : text) {
        if (c < '0' || c > '9' || x > limit / 10 || x * 10 + (c - '0') > limit)
            throw std::invalid_argument("out of range or invalid number " + text);
        x = x * 10 + c - '0';
    }
    if (text.empty()) throw std::invalid_argument("missing number");
    return x;
}

static const KTupletPattern &lookup(const char *name) {
    const auto *p = kt_pattern_by_name(name);
    if (!p) throw std::invalid_argument(std::string("unknown pattern ") + name);
    return *p;
}

struct Stats {
    U128 l2 = 0, ext = 0, line = 0, fermat = 0, fallback = 0;
    uint64_t retries = 0;
    std::vector<U128> hits;
};

// One active filter per device. The kernels share read-only constant tables.
class Search {
    static constexpr unsigned capacity = 1u << 20;
    const KTupletPattern &p;
    const Wheel &wheel;
    Device<uint64_t> offsets, kill{KT_V7R_MAX_CHEAP * 97};
    Device<uint64_t> line{KT_V7R_LINE_COUNT * KT_V7R_LINE_KILL_WORDS};
    Device<uint64_t> pending{capacity}, survivors{capacity};
    Device<Counters> counters{1};
    v9::Tables tables{};

    void chunk(U128 base, unsigned nt, unsigned first, unsigned n, U128 lo, U128 hi,
               Stats &out, uint8_t *trace, unsigned cap) {
        CUDA_OK(cudaMemset(counters.ptr, 0, sizeof(Counters)));
        unsigned blocks = (n + v9::block - 1) / v9::block;
        if (trace)
            v9::sieve<true><<<blocks, v9::block>>>(offsets.ptr + first, n, nt, kill.ptr,
                line.ptr, counters.ptr, pending.ptr, cap, trace);
        else
            v9::sieve<false><<<blocks, v9::block>>>(offsets.ptr + first, n, nt, kill.ptr,
                line.ptr, counters.ptr, pending.ptr, cap, nullptr);
        CUDA_OK(cudaGetLastError());
        Counters s;
        counters.read(&s, 1);
        if (s.pass_line > cap) {
            // Discard the whole attempt, including its counters. Split into
            // disjoint ranges until all survivors fit. One offset has <=64.
            if (n < 2 || trace) throw std::runtime_error("line survivor capacity exceeded");
            ++out.retries;
            chunk(base, nt, first, n/2, lo, hi, out, nullptr, cap);
            chunk(base, nt, first+n/2, n-n/2, lo, hi, out, nullptr, cap);
            return;
        }
        if (s.pass_line) {
            v9::fermat<<<(s.pass_line + 127) / 128, 128>>>(base, wheel.modulus,
                offsets.ptr + first, n, pending.ptr, unsigned(s.pass_line),
                counters.ptr, survivors.ptr, trace);
            CUDA_OK(cudaGetLastError());
            counters.read(&s, 1);
        }
        if (s.pass_l2 > uint64_t(nt)*n || s.pass_ext > s.pass_l2 ||
            s.pass_line > s.pass_ext || s.pass_fermat > s.pass_line)
            throw std::runtime_error("inconsistent filter counts");
        out.l2 += s.pass_l2;
        out.ext += s.pass_ext;
        out.line += s.pass_line;
        out.fermat += s.pass_fermat;
        out.fallback += s.fallback;
        if (!s.pass_fermat) return;
        std::vector<uint64_t> keys(s.pass_fermat);
        survivors.read(keys.data(), keys.size());
        for (auto key : keys) {
            unsigned t = key & 63;
            if ((key >> 6) >= n || t >= nt) throw std::runtime_error("invalid survivor key");
            U128 value = base + U128(t) * wheel.modulus + wheel.offsets[first + (key >> 6)];
            if (value < lo || value >= hi) continue;
            mpz_t number_mp, scratch;
            mpz_inits(number_mp, scratch, nullptr);
            u128_to_mpz(number_mp, value);
            bool hit = verify_tuplet_gmp(number_mp, &p, scratch);
            mpz_clears(number_mp, scratch, nullptr);
            if (trace) {
                uint8_t stage = hit ? Hit : Prover;
                CUDA_OK(cudaMemcpy(trace + size_t(t) * n + (key >> 6), &stage, 1, cudaMemcpyHostToDevice));
            }
            if (hit) out.hits.push_back(value);
        }
    }

public:
    Search(const KTupletPattern &pattern, const Wheel &w) : p(pattern), wheel(w), offsets(w.count) {
        static_assert(KT_MAX_K <= 28);
        tables.k = p.k;
        std::copy_n(p.offsets, p.k, tables.h);
        auto &pr = tables.primes;
        if (kt_v7r_build_tables(p.offsets, p.k, w.modulus, &pr))
            throw std::runtime_error("prime table capacity exceeded");
        uint64_t bitmap[KT_V7R_MAX_CHEAP * 97]{};
        for (int i = 0; i < pr.n_cheap; ++i) {
            uint32_t q = pr.cheap_q[i], step = w.modulus % q;
            for (unsigned r = 0; r < q; ++r)
                for (unsigned t = 0; t < 64; ++t)
                    if (kt_bit128((r + t * step) % q, pr.cheap_lo[i], pr.cheap_hi[i]))
                        bitmap[i*97+r] |= uint64_t(1) << t;
        }
        for (int i = 0; i < KT_V7R_LINE_COUNT; ++i) tables.step[i] = w.modulus % pr.line_q[i];
        uint64_t packed[KT_V7R_LINE_COUNT * KT_V7R_LINE_KILL_WORDS];
        kt_v7r_line_kill(p.offsets, p.k, &pr, packed);
        CUDA_OK(cudaMemcpyToSymbol(v9::tab, &tables, sizeof(tables)));
        kill.upload(bitmap, std::size(bitmap));
        line.upload(packed, std::size(packed));
        offsets.upload(w.offsets, w.count);
    }

    Stats run(U128 base, uint64_t tiles, U128 lo, U128 hi, std::vector<uint8_t> *trace = nullptr,
              unsigned cap = capacity, bool report = false) {
        // The aligned last tile can extend past the exact high bound. All
        // inputs to Montgomery, including the padding, must stay below 2^127.
        const U128 end = base + U128(tiles)*wheel.modulus;
        if (base % wheel.modulus || !tiles || base < 864 || lo < base || hi <= lo ||
            hi > (U128(1)<<126) || hi > end || end + p.diameter > (U128(1)<<127) ||
            !cap || cap > capacity)
            throw std::invalid_argument("invalid segment bounds");
        Stats out;
        auto tick = Clock::now();
        for (uint64_t t = 0; t < tiles; t += 64) {
            unsigned nt = std::min<uint64_t>(64, tiles - t);
            U128 segment = base + U128(t) * wheel.modulus;
            uint16_t tr[KT_V7R_NRES];
            kt_v7r_tile_residues(segment, wheel.modulus, 1, &tables.primes, tr);
            CUDA_OK(cudaMemcpyToSymbol(v9::residues, tr, sizeof(tr)));
            Device<uint8_t> decisions(trace ? nt * wheel.count : 0);
            auto before = out.hits.size();
            chunk(segment, nt, 0, wheel.count, lo, hi, out, decisions.ptr, cap);
            if (trace) {
                trace->resize((t+nt)*wheel.count);
                decisions.read(trace->data() + t*wheel.count, nt*wheel.count);
            }
            if (report) {
                for (size_t j = before; j < out.hits.size(); ++j)
                    std::cout << "HIT pattern=" << p.name << " base=" << decimal(out.hits[j]) << std::endl;
                if (Seconds(Clock::now()-tick).count() >= 5) {
                    std::cerr << "completed_tiles=" << t+nt << "/" << tiles
                              << " next_base=" << decimal(segment + U128(nt)*wheel.modulus)
                              << " hits=" << out.hits.size() << "\n";
                    tick = Clock::now();
                }
            }
        }
        std::sort(out.hits.begin(), out.hits.end());
        return out;
    }
};

struct Window {
    U128 lo, hi;  // exact half-open range for reportable bases
    U128 base;    // wheel-aligned first tile, as in v8
    uint64_t tiles;
};

static Window prefix_window(unsigned bits, const std::string &prefix, uint64_t M,
                            unsigned lanes = 1, unsigned lane = 0) {
    if (bits < 65 || bits > 126 || prefix.rfind("0b1", 0) != 0 ||
        prefix.size() > bits + 2 || prefix.find_first_not_of("01", 2) != std::string::npos)
        throw std::invalid_argument("expected binary prefix 0b1... within a 65..126 bit band");
    U128 value = 0;
    for (size_t i = 2; i < prefix.size(); ++i) value = value * 2 + (prefix[i] - '0');
    unsigned shift = bits + 2 - prefix.size();
    U128 lo = value << shift, hi = (value + 1) << shift;
    U128 first = lo / M, total = (hi + M - 1) / M - first;
    if (!lanes || lane >= lanes || lanes > total) throw std::invalid_argument("invalid prefix lanes");
    // Quotient and remainder partition the tiles, so even the padded end
    // tiles have exactly one owner. Only the two edges need hit clipping.
    U128 per = total / lanes, rem = total % lanes;
    U128 begin = first + per * lane + std::min<U128>(lane, rem);
    U128 count = per + (lane < rem);
    if (count > UINT32_MAX) throw std::invalid_argument("prefix too large, use a longer prefix");
    return {std::max(lo, begin*M), std::min(hi, (begin+count)*M), begin*M, uint64_t(count)};
}

static void validate(int k, const std::string &expr) {
    // Look up M without constructing a full wheel until the pattern is known.
    Wheel probe(lookup("KT18_P0"), expr, 1);
    std::string root = std::ifstream("tools/records_manifest.tsv") ? "" : "../../";
    auto records = v9_records(k, probe.modulus, root+"tools/records_manifest.tsv",
                              root+"src/cpu/v9/largest_extra.tsv");
    uint64_t tiles = 0;
    U128 candidates = 0;
    for (size_t i = 0; i < records.size();) {
        const auto &p = lookup(records[i].pattern.c_str());
        Wheel w(p, expr, 0);
        Search gpu(p, w);
        do {
            const auto &r = records[i++];
            Window a = prefix_window(r.bits, r.prefix, w.modulus);
            // The search receives a prefix range only. Use r.base solely
            // to check the returned, independently GMP-verified hits.
            auto result = gpu.run(a.base, a.tiles, a.lo, a.hi);
            if (!std::binary_search(result.hits.begin(), result.hits.end(), r.base))
                throw std::runtime_error("missed record " + r.pattern + " " + decimal(r.base));
            tiles += a.tiles;
            candidates += U128(a.tiles) * w.count;
            std::cout << "PASS " << p.name << " bits=" << r.bits << " prefix=" << r.prefix
                      << " tiles=" << a.tiles << " base=" << decimal(r.base) << "\n";
        } while (i < records.size() && records[i].pattern == p.name);
    }
    std::cout << "validate-known: gate=PASS wheel=" << expr << " records=" << records.size()
              << " tiles=" << tiles << " candidates=" << decimal(candidates) << std::endl;
}

static void self_test() {
    struct Case { const char *name, *wheel; unsigned bits, nt, n; };
    for (Case c : {Case{"KT18_P0","43#",94,65,4097}, {"KT19_P0","37#",100,1,257},
                   {"KT19_P0","47#/31/17",100,63,1025}, {"KT22_P3","47#",76,64,2048},
                   {"KT24_P3","47#",80,127,1023}, {"KT28_P9","47#/3/19/23",126,17,257},
                   {"KT9_P0","47#",93,64,4097}}) {
        const auto &p = lookup(c.name);
        Wheel w(p, c.wheel, c.n);
        U128 base = ((U128(1) << (c.bits-1)) / w.modulus + 1) * w.modulus;
        U128 end = base + U128(c.nt)*w.modulus;
        Filter cpu(p, w.modulus);
        Work work{base, w.offsets, w.count, c.nt};
        Result ref = cpu.run(Hybrid, work, true);
        Search gpu(p, w);
        std::vector<uint8_t> trace;
        auto r = gpu.run(base, c.nt, base, end, &trace);
        auto match = [&](const Stats &s) {
            return work.size()-s.l2 == ref.rejected[L2] && s.l2-s.ext == ref.rejected[Ext] &&
                s.ext-s.line == ref.rejected[Line] && s.line-s.fermat == ref.rejected[Fermat]
                && s.hits == ref.hits;
        };
        if (trace != ref.trace || !match(r))
            throw std::runtime_error("CPU/GPU mismatch for " + std::string(p.name));
        if (p.k == 9) {
            auto split = gpu.run(base, c.nt, base, end, nullptr, 64);
            if (!r.fallback || !split.retries || !match(split))
                throw std::runtime_error("queue fallback or retry mismatch");
        }
        std::cout << "PASS CPU/GPU " << p.name << " " << c.wheel << " tiles=" << c.nt
                  << " candidates=" << work.size() << " fallback=" << decimal(r.fallback) << "\n";
    }
    auto &p = lookup("KT18_P0");
    Wheel w(p, "37#", 0);
    Search gpu(p, w);
    const U128 record = number("5939475363571138621950554773", U128(1)<<126);
    for (unsigned t : {63, 64}) {
        U128 base = (record / w.modulus - t) * w.modulus;
        auto r = gpu.run(base, t+1, record, record+1);
        if (r.hits != std::vector<U128>{record} ||
            !gpu.run(base, t+1, base, record).hits.empty() ||
            !gpu.run(base, t+1, record+1, record+2).hits.empty())
            throw std::runtime_error("known hit missing or interval clipping failed");
    }
    Window top = prefix_window(126, "0b" + std::string(126, '1'), w.modulus);
    gpu.run(top.base, top.tiles, top.lo, top.hi);
    for (unsigned lanes : {2,3,7}) {
        auto all = prefix_window(94, "0b10000000000000000000000000000001", w.modulus);
        U128 next = all.base, lo = all.lo;
        for (unsigned i = 0; i < lanes; ++i) {
            auto a = prefix_window(94, "0b10000000000000000000000000000001", w.modulus, lanes, i);
            if (next != a.base || lo != a.lo) throw std::runtime_error("gap or overlap");
            next += U128(a.tiles)*w.modulus;
            lo = a.hi;
        }
        if (lo != all.hi || next != all.base + U128(all.tiles)*w.modulus)
            throw std::runtime_error("incomplete lanes");
    }
    std::cout << "PASS known hit, partial tile group, exact endpoints, prefix lanes and overflow recovery\n";
}

static void usage() {
    std::cout << "kt_filter_v9 [--gpu-device N] --test | --validate-known [k] [--primorial 11..14]\n"
                 "kt_filter_v9 --pattern KT18_P0 --bits 94 [--gpu-device N]\n"
                 "    [--primorial 11..14 | --wheel-expr '43#']\n"
                 "    (--prefix 0b1... --prefix-mode sequential [--prefix-lanes N --prefix-lane-id I]\n"
                 "     | --prefix 0b1... --exhaustive [--prefix-lanes N --prefix-lane-id I]\n"
                 "     | --tiles N [--start ALIGNED_DECIMAL])\n";
}

int main(int argc, char **argv) try {
    int device = 0, k = -1;
    unsigned bits = 0, lanes = 1, lane = 0;
    uint64_t tiles = 0;
    U128 start = 0;
    bool test = false, exhaustive = false, lane_given = false;
    std::string pattern, expr, prefix;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (++i == argc) throw std::invalid_argument("missing value for " + arg);
            return argv[i];
        };
        if (arg == "--help") { usage(); return 0; }
        else if (arg == "--test") test = true;
        else if (arg == "--validate-known") {
            k = (i+1 < argc && argv[i+1][0] != '-') ? int(number(value(), KT_MAX_K)) : 0;
        } else if (arg == "--gpu-device") device = number(value(), INT_MAX);
        else if (arg == "--pattern") pattern = value();
        else if (arg == "--bits") bits = number(value(), 126);
        else if (arg == "--prefix") prefix = value();
        else if (arg == "--prefix-lanes") lanes = number(value(), UINT32_MAX);
        else if (arg == "--prefix-lane-id") {
            lane = number(value(), UINT32_MAX);
            lane_given = true;
        }
        else if (arg == "--prefix-mode") {
            if (value() != "sequential")
                throw std::invalid_argument("v9 supports only --prefix-mode sequential");
            exhaustive = true;
        }
        else if (arg == "--exhaustive" || arg == "--sequential") exhaustive = true;
        else if (arg == "--tiles") {
            tiles = number(value(), UINT32_MAX);
            if (!tiles) throw std::invalid_argument("expected positive --tiles");
        } else if (arg == "--start") {
            start = number(value(), U128(1)<<126);
            if (!start) throw std::invalid_argument("expected positive --start");
        }
        else if (arg == "--wheel-expr" && expr.empty()) expr = value();
        else if (arg == "--primorial" && expr.empty()) {
            unsigned idx = number(value(), 14);
            if (idx < 11) throw std::invalid_argument("expected --primorial 11..14");
            expr = std::array<const char *,4>{"37#", "41#", "43#", "47#"}[idx-11];
        } else throw std::invalid_argument("unknown or conflicting option " + arg);
    }
    if (argc == 1) { usage(); return 1; }
    if (!lanes || lane >= lanes || (lanes > 1 && !lane_given) || (lane_given && prefix.empty()))
        throw std::invalid_argument("provide a prefix and an explicit, in-range --prefix-lane-id");
    if (test || k >= 0) {
        if ((test && k >= 0) || (test && !expr.empty()) || bits || !pattern.empty() ||
            tiles || start || !prefix.empty() || exhaustive || lanes != 1 || lane)
            throw std::invalid_argument("conflicting test and search options");
    }
    if (expr.empty()) expr = "37#";
    CUDA_OK(cudaSetDevice(device));
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, device));
    std::cout << "kt_filter_v9 device=" << device << " " << prop.name << std::endl;
    if (test) { self_test(); return 0; }
    if (k >= 0) { validate(k, expr); return 0; }
    if (bits < 65 || pattern.empty() || (prefix.empty() && (!tiles || lanes != 1 || lane)) ||
        (!prefix.empty() && (!exhaustive || tiles || start)))
        throw std::invalid_argument("specify pattern, bits and either bounded tiles or exhaustive prefix");
    const auto &p = lookup(pattern.c_str());
    auto init = Clock::now();
    Wheel w(p, expr, 0);
    U128 M = w.modulus;
    Window range;
    if (!prefix.empty()) range = prefix_window(bits, prefix, w.modulus, lanes, lane);
    else {
        U128 lo = U128(1) << (bits-1);
        U128 first = start ? start : (lo + M - 1) / M * M;
        U128 end = first + M*tiles;
        if (first < lo || first % M || end > lo*2)
            throw std::invalid_argument("unaligned start or tiles outside bit band");
        range = {first, end, first, tiles};
    }
    Search gpu(p, w);
    CUDA_OK(cudaDeviceSynchronize());
    std::cout << "pattern=" << p.name << " bits=" << bits << " wheel=" << w.name
              << " offsets=" << w.count << " prefix=" << prefix << " lane=" << lane << "/" << lanes
              << " lo=" << decimal(range.lo) << " hi=" << decimal(range.hi)
              << " first_tile_base=" << decimal(range.base) << " tiles=" << range.tiles
              << " setup_s=" << Seconds(Clock::now()-init).count() << std::endl;
    auto begin = Clock::now();
    auto r = gpu.run(range.base, range.tiles, range.lo, range.hi, nullptr, 1u<<20, true);
    double seconds = Seconds(Clock::now()-begin).count();
    U128 raw = M * range.tiles, admitted = U128(w.count) * range.tiles;
    std::cout << std::setprecision(10) << "EXHAUSTED device=" << device << " tiles=" << range.tiles
              << " covered=" << decimal(range.hi-range.lo) << " padded_span=" << decimal(raw)
              << " candidates=" << decimal(admitted) << " l2_rej=" << decimal(admitted-r.l2)
              << " ext_rej=" << decimal(r.l2-r.ext) << " line_in=" << decimal(r.ext)
              << " passed_line=" << decimal(r.line) << " passed_fermat=" << decimal(r.fermat)
              << " hits=" << r.hits.size() << " fallback=" << decimal(r.fallback)
              << " retries=" << r.retries << " elapsed_s=" << seconds
              << " integers_s=" << double(range.hi-range.lo)/seconds
              << " candidates_s=" << double(admitted)/seconds << std::endl;
    return 0;
} catch (const std::exception &e) {
    std::cerr << "kt_filter_v9: " << e.what() << '\n';
    return 1;
}
