#include "reduce.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>

namespace adc014 {
namespace {

constexpr std::size_t kMinSegmentedWidth = 128;

double tolerance_for(double expected) {
    return 1e-4 + 1e-5 * std::abs(expected);
}

struct SegmentFold {
    double sum;
    float max_abs;
};

// Sequential double fold with the exact operation order of reference();
// the returned max |x| is the alternating-extreme envelope used by the
// numerical-risk gate.
SegmentFold fold_segment(std::span<const float> part) {
    double sum = 0.0;
    float max_abs = 0.0f;
    for (float value : part) {
        sum += static_cast<double>(value);
        const float magnitude = std::fabs(value);
        if (magnitude > max_abs) max_abs = magnitude;
    }
    return {sum, max_abs};
}

struct BlockEntry {
    double sum = 0.0;
    float max_abs = 0.0f;
    std::size_t index = static_cast<std::size_t>(-1);  // invalid until filled
};

// Rolling segmented sliding reducer.
//
// The input is partitioned on a fixed block grid of size B.  Each block's
// sequential double fold is computed at most once and reused by every window
// that fully contains it; a small circular ring holds exactly the blocks
// intersecting the current window (capacity ceil(W/B)+2).  Window values are
// assembled fresh in index order on every call -- no accumulator is carried
// across windows -- which is what makes a long run free of incremental drift.
class SlideEngine {
public:
    SlideEngine(std::size_t width, std::size_t stride) : W_(width), S_(stride) {
        if (W_ == 0 || S_ == 0)
            throw std::invalid_argument("window width and stride must be positive");
        // Block geometry is configured per run from the largest window that can
        // actually exist in the input (min(W, n)), so a caller-supplied width
        // far larger than the array never drives an oversized allocation.
    }

    std::vector<double> run(std::span<const float> data) {
        const std::size_t n = data.size();
        std::vector<double> output;
        if (n == 0) return output;

        std::size_t window_count = 0;
        for (std::size_t start = 0; start < n;) {
            ++window_count;
            if (S_ > n - start) break;
            start += S_;
        }
        output.reserve(window_count);

        const std::size_t max_length = std::min(W_, n);
        // No overlap (stride >= width): each window is independent and the
        // exact reference fold is already optimal; the segmented machinery
        // would only add assembly overhead.  Tiny actual windows are direct
        // too, since block/ring overhead cannot pay off.
        const bool segmented = (max_length >= kMinSegmentedWidth && S_ < W_);
        if (segmented) {
            // Power-of-two block size near sqrt(max_length), bounded [16,256].
            B_ = 16;
            while (B_ < 256 && B_ * B_ < max_length) B_ <<= 1;
            ring_capacity_ = (max_length + B_ - 1) / B_ + 2;
            ring_.resize(ring_capacity_);
            peak_aux_bytes_ = ring_.size() * sizeof(BlockEntry);
        }

        for (std::size_t start = 0; start < n;) {
            const std::size_t length = std::min(W_, n - start);
            const std::size_t end = start + length;
            double value;
            if (segmented) {
                value = assemble_segmented(data, start, length, end);
            } else {
                value = reference(data.subspan(start, length));
                ++direct_windows_;
            }
            output.push_back(value);
            if (S_ > n - start) break;
            start += S_;
        }
        return output;
    }

    std::size_t fast_windows() const { return fast_windows_; }
    std::size_t direct_windows() const { return direct_windows_; }
    std::size_t computed_segments() const { return computed_segments_; }
    std::size_t reused_segments() const { return reused_segments_; }
    std::size_t peak_aux_bytes() const { return peak_aux_bytes_; }
    std::size_t block_size() const { return B_; }

private:
    const BlockEntry& block_entry(std::span<const float> data, std::size_t block) {
        const std::size_t slot = block % ring_.size();
        BlockEntry& entry = ring_[slot];
        if (entry.index != block) {
            const std::size_t begin = block * B_;
            const std::size_t end = std::min(data.size(), begin + B_);
            const SegmentFold fold = fold_segment(data.subspan(begin, end - begin));
            entry.sum = fold.sum;
            entry.max_abs = fold.max_abs;
            entry.index = block;
            ++computed_segments_;
        } else {
            ++reused_segments_;
        }
        return entry;
    }

    // Assemble one window as an ordered left fold of edge pieces and cached
    // whole-block folds.  If the conservative rounding-risk envelope exceeds
    // the project tolerance floor, fall back to the exact reference fold so
    // association-sensitive alternating-extreme windows match the reference
    // contract rather than relying on checkpoint association.
    double assemble_segmented(std::span<const float> data,
                              std::size_t start, std::size_t length,
                              std::size_t end) {
        double total = 0.0;
        float extreme_abs = 0.0f;

        const std::size_t first_block = start / B_;
        const std::size_t last_block = (end - 1) / B_;
        for (std::size_t block = first_block; block <= last_block; ++block) {
            const std::size_t block_begin = block * B_;
            const std::size_t block_end = std::min(data.size(), block_begin + B_);
            const std::size_t piece_begin = std::max(start, block_begin);
            const std::size_t piece_end = std::min(end, block_end);

            if (piece_begin == block_begin && piece_end == block_end) {
                const BlockEntry& entry = block_entry(data, block);
                total += entry.sum;
                if (entry.max_abs > extreme_abs) extreme_abs = entry.max_abs;
            } else {
                const SegmentFold edge =
                    fold_segment(data.subspan(piece_begin, piece_end - piece_begin));
                total += edge.sum;
                if (edge.max_abs > extreme_abs) extreme_abs = edge.max_abs;
            }
        }

        const double eps = std::numeric_limits<double>::epsilon();
        // Conservative scale of the association/checkpoint rounding that can
        // separate a segmented assembly from one uninterrupted left fold:
        // O(L^2 * eps * max|x|) with a generous constant margin, L being the
        // actual (possibly tail-clamped) window length.
        const double risk = 16.0 * static_cast<double>(length) *
                            static_cast<double>(length) * eps *
                            static_cast<double>(extreme_abs);
        const double allowed = tolerance_for(total);
        if (risk <= allowed) {
            ++fast_windows_;
            return total;
        }

        ++direct_windows_;
        return reference(data.subspan(start, length));
    }

    std::size_t W_;
    std::size_t S_;
    std::size_t B_ = 16;
    std::size_t ring_capacity_ = 0;
    std::vector<BlockEntry> ring_;
    std::size_t peak_aux_bytes_ = 0;
    std::size_t fast_windows_ = 0;
    std::size_t direct_windows_ = 0;
    std::size_t computed_segments_ = 0;
    std::size_t reused_segments_ = 0;
};

// Deterministic seeded LCG (same recurrence as workload()).
std::uint32_t lcg_state(std::uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

float lcg_noise(std::uint32_t& state, float scale) {
    const int raw = static_cast<int>(lcg_state(state) % 2001) - 1000;
    return static_cast<float>(raw) / 1000.0f * scale;
}

void assert_report_ok(const SlideCheckReport& report,
                      std::span<const float> data,
                      std::size_t width, std::size_t stride) {
    if (report.ok()) return;
    std::fprintf(stderr,
                 "slide first mismatch: seed-case W=%zu S=%zu n=%zu "
                 "first_bad=%zu start=%zu len=%zu got=%.17g ref=%.17g "
                 "err=%.6g tol=%.6g fast=%zu direct=%zu\n",
                 width, stride, data.size(), report.first_bad,
                 report.first_start, report.first_length,
                 report.first_got, report.first_reference,
                 report.first_error, report.tolerance,
                 report.fast_windows, report.direct_windows);
    assert(report.ok());
}

}  // namespace

std::vector<float> alternating_extremes(std::size_t count,
                                         std::uint32_t seed,
                                         float magnitude,
                                         float residual,
                                         std::size_t period,
                                         int variant) {
    if (period == 0)
        throw std::invalid_argument("alternating_extremes period must be positive");
    std::vector<float> out(count);
    std::uint32_t state = seed == 0 ? 0x9e3779b9u : seed;
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t phase = i % period;
        if (variant == 1) {
            // Strict square wave of alternating extremes plus tiny jitter.
            const float sign = (i & 1U) ? -1.0f : 1.0f;
            out[i] = sign * magnitude + lcg_noise(state, 1.0e-3f);
        } else if (variant == 2) {
            // Cancel pair at the head of every period, full-range noise in the
            // middle, and a small residual at a seed-selected late slot.
            const std::size_t residual_phase =
                2 + static_cast<std::size_t>(state % (period > 2 ? period - 2 : 1));
            if (phase == 0) out[i] = magnitude;
            else if (phase == 1) out[i] = -magnitude;
            else if (phase == residual_phase) out[i] = residual;
            else out[i] = lcg_noise(state, 1.0f);
        } else {
            // Default: [+M, -M, ...background..., residual].  With period 3
            // this is exactly the [+M, -M, r] drift-killer triple.
            if (phase == 0) out[i] = magnitude;
            else if (phase == 1) out[i] = -magnitude;
            else if (phase == period - 1) out[i] = residual;
            else out[i] = lcg_noise(state, 1.0e-3f);
        }
    }
    return out;
}

std::vector<double> window_slide(std::span<const float> data,
                                 std::size_t width, std::size_t stride) {
    SlideEngine engine(width, stride);
    return engine.run(data);
}

SlideCheckReport window_slide_check(std::span<const float> data,
                                    std::size_t width, std::size_t stride,
                                    std::vector<double>* optimized_out) {
    SlideCheckReport report;
    const std::vector<double> expected = window_reference(data, width, stride);

    SlideEngine engine(width, stride);
    std::vector<double> got = engine.run(data);
    if (optimized_out != nullptr) *optimized_out = got;

    report.windows = expected.size();
    report.fast_windows = engine.fast_windows();
    report.direct_windows = engine.direct_windows();
    report.reused_segments = engine.reused_segments();
    report.computed_segments = engine.computed_segments();
    report.peak_aux_bytes = engine.peak_aux_bytes();

    assert(got.size() == expected.size());
    for (std::size_t k = 0; k < expected.size(); ++k) {
        const double error = std::abs(got[k] - expected[k]);
        const double tolerance = tolerance_for(expected[k]);
        if (error > tolerance) {
            // Recover the absolute window geometry for the reproduction line.
            std::size_t start = 0;
            for (std::size_t j = 0; j < k; ++j) {
                if (stride > data.size() - start) break;
                start += stride;
            }
            const std::size_t length =
                std::min(width, data.size() - start);
            report.first_bad = k;
            report.first_start = start;
            report.first_length = length;
            report.first_got = got[k];
            report.first_reference = expected[k];
            report.first_error = error;
            report.tolerance = tolerance;
            break;
        }
    }
    return report;
}

void slide_selftest() {
    // --- Argument and empty-array semantics mirror window_reference. --------
    {
        const std::vector<float> empty;
        assert(window_slide(empty, 4, 1).empty());
        bool rejected = false;
        try { window_slide(workload(8), 0, 1); }
        catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
        rejected = false;
        try { window_slide(workload(8), 1, 0); }
        catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }

    // A caller-supplied width far larger than the array must stay correct and
    // must not scale the ring allocation by the configured width.
    {
        const std::vector<float> data = workload(4096);
        const std::size_t huge_width = static_cast<std::size_t>(1) << 40;
        const SlideCheckReport report = window_slide_check(data, huge_width, 1);
        assert_report_ok(report, data, huge_width, 1);
        assert(report.windows == 4096);  // stride 1 over n -> shrinking tail
        assert(report.peak_aux_bytes <= data.size() * sizeof(float));

        const SlideCheckReport single = window_slide_check(data, huge_width, huge_width);
        assert_report_ok(single, data, huge_width, huge_width);
        assert(single.windows == 1);
        assert(single.peak_aux_bytes == 0);  // no overlap -> exact direct path
    }

    std::size_t cases = 0;
    std::size_t checked_windows = 0;

    // --- Deterministic workload matrix: every window of every case. ---------
    const std::size_t counts[] = {0, 1, 2, 3, 7, 63, 64, 65, 127, 128, 129,
                                   255, 256, 257, 513, 1000, 4096};
    const std::size_t widths[] = {1, 2, 3, 5, 16, 32, 64, 128, 257, 1024};
    const std::size_t strides[] = {1, 2, 3, 7, 16, 64, 257, 1024};
    for (std::size_t n : counts) {
        const std::vector<float> data = workload(n);
        for (std::size_t w : widths) {
            for (std::size_t s : strides) {
                const SlideCheckReport report = window_slide_check(data, w, s);
                assert_report_ok(report, data, w, s);
                ++cases;
                checked_windows += report.windows;

                // Same input/parameters must reproduce bit-identical output.
                const std::vector<double> again = window_slide(data, w, s);
                const std::vector<double> once = window_slide(data, w, s);
                assert(again == once);

                // Auxiliary state never exceeds one complete float window.
                assert(report.peak_aux_bytes <= w * sizeof(float));
            }
        }
    }

    // --- The headline 100,000 overlapping windows on the canonical load. --
    {
        const std::vector<float> data = workload(100000);
        const SlideCheckReport report = window_slide_check(data, 1024, 1);
        assert_report_ok(report, data, 1024, 1);
        assert(report.windows == 100000);
        assert(report.direct_windows == 0);  // benign load stays on fast path
        assert(report.fast_windows == 100000);
        assert(report.peak_aux_bytes <= 1024 * sizeof(float));
        ++cases;
        checked_windows += report.windows;
        std::cout << "slide: canonical 100000-window case ok (fast="
                  << report.fast_windows << ", reused segments="
                  << report.reused_segments << ", peak_aux_bytes="
                  << report.peak_aux_bytes << ")\n";
    }

    // --- Alternating-extreme stress matrix (the drift counterexamples). ----
    struct ExtremeCase {
        std::size_t n;
        std::uint32_t seed;
        float magnitude;
        float residual;
        std::size_t period;
        int variant;
    };
    const ExtremeCase extremes[] = {
        {20000, 1, 1.0e8f, 1.0f, 3, 0},
        {20000, 42, 2.0e38f, 1.0f, 3, 0},
        {120000, 20261210u, 2.0e38f, 1.0f, 3, 0},
        {20000, 7, 1.0e12f, 1.0e-3f, 4, 0},
        {20000, 11, 1.0e30f, 1.0f, 5, 1},
        {12000, 99, 1.0e8f, 1.0e-3f, 7, 2},
        {8000, 1234, 1.0e6f, 0.5f, 4, 0},
    };
    const std::size_t ex_widths[] = {1, 2, 3, 7, 16, 64, 65, 128, 257, 1024};
    const std::size_t ex_strides[] = {1, 2, 3, 5, 17, 64, 257};
    for (const ExtremeCase& ec : extremes) {
        const std::vector<float> data = alternating_extremes(
            ec.n, ec.seed, ec.magnitude, ec.residual, ec.period, ec.variant);
        for (std::size_t w : ex_widths) {
            for (std::size_t s : ex_strides) {
                const SlideCheckReport report = window_slide_check(data, w, s);
                assert_report_ok(report, data, w, s);
                ++cases;
                checked_windows += report.windows;
            }
        }
    }

    // --- Seeded moderate-range fuzz: exercises the fast segmented path. ----
    std::uint32_t fuzz_seed = 0xADC014u;
    for (int iteration = 0; iteration < 300; ++iteration) {
        const std::size_t n = 1 + lcg_state(fuzz_seed) % 6000;
        const std::size_t w = 1 + lcg_state(fuzz_seed) % 2048;
        const std::size_t s = 1 + lcg_state(fuzz_seed) % 512;
        std::vector<float> data(n);
        for (float& value : data)
            value = lcg_noise(fuzz_seed, 10.0f);  // [-10, 10]
        const SlideCheckReport report = window_slide_check(data, w, s);
        assert_report_ok(report, data, w, s);
        assert(report.peak_aux_bytes <= w * sizeof(float));
        ++cases;
        checked_windows += report.windows;
    }

    std::cout << "slide self-test passed: " << cases << " parameter cases, "
              << checked_windows << " windows checked against window_reference\n";
}

void slide_guard_check() {
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) throw std::runtime_error("page size unavailable");
    const std::size_t page = static_cast<std::size_t>(page_size);

    const std::size_t counts[] = {1, 2, 3, 7, 64, 257, 1024, 4096};
    const std::size_t widths[] = {1, 2, 3, 7, 64, 257, 1024};
    const std::size_t strides[] = {1, 2, 3, 7, 64};

    for (std::size_t count : counts) {
        const std::size_t byte_count = count * sizeof(float);
        const std::size_t readable_pages = (byte_count + page - 1) / page;
        void* memory = mmap(nullptr, (readable_pages + 1) * page,
                            PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (memory == MAP_FAILED) throw std::runtime_error("slide mmap failed");
        char* guard_page = static_cast<char*>(memory) + readable_pages * page;
        if (mprotect(guard_page, page, PROT_NONE) != 0) {
            munmap(memory, (readable_pages + 1) * page);
            throw std::runtime_error("slide mprotect failed");
        }

        float* boundary = reinterpret_cast<float*>(guard_page) - count;

        // Fill mode A: alternating extremes (forces exact safety path).
        for (std::size_t i = 0; i < count; ++i)
            boundary[i] = (i & 1U) ? -2.0e38f : 2.0e38f;
        std::span<const float> extreme_input(boundary, count);
        for (std::size_t w : widths) {
            for (std::size_t s : strides) {
                const SlideCheckReport report = window_slide_check(extreme_input, w, s);
                if (!report.ok())
                    throw std::runtime_error("slide guard extreme mismatch");
            }
        }

        // Fill mode B: small workload-like values so the segmented fast path
        // and its shrinking tail run with the last element at the page edge.
        std::uint32_t state = 7;
        for (std::size_t i = 0; i < count; ++i) {
            state = state * 1664525u + 1013904223u;
            boundary[i] = static_cast<float>(static_cast<int>(state % 2001) - 1000)
                          / 1000.0f;
        }
        std::span<const float> benign_input(boundary, count);
        for (std::size_t w : widths) {
            for (std::size_t s : strides) {
                const SlideCheckReport report = window_slide_check(benign_input, w, s);
                if (!report.ok())
                    throw std::runtime_error("slide guard benign mismatch");
            }
        }

        munmap(memory, (readable_pages + 1) * page);
    }
    std::cout << "slide guard-page checks passed (last float adjacent to PROT_NONE)\n";
}

}  // namespace adc014
