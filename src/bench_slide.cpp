// ADC-014-G02 performance comparison:
//   window_reference (per-window full recompute, the existing real reference)
//   vs window_slide (rolling segmented reuse + risk-gated exact refold).
//
// The headline case is exactly 100,000 consecutive windows on the project's
// canonical deterministic finite workload with heavy overlap (W=1024, S=1,
// n=100000 -> K=100000 windows, including the clamped sub-window tail).
// Every compared run is first verified window-by-window against the
// reference; timing uses best-of-7 after a warmup, matching bench_batch style.

#include "reduce.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace adc014;

namespace {

using Clock = std::chrono::steady_clock;

// External-linkage calls in another translation unit cannot be folded away;
// fold a checksum of each result into a sink that is printed at exit so the
// timed calls and their returned vectors stay observable.
double bench_sink = 0.0;

template <class Callable>
double best_ms(Callable&& call, int timed_runs) {
    auto warm = call();
    bench_sink += static_cast<double>(warm.size());
    double best = 1.0e100;
    for (int run = 0; run < timed_runs; ++run) {
        const auto begin = Clock::now();
        auto result = call();
        const auto end = Clock::now();
        bench_sink += result.empty() ? 0.0 : result.front();
        const double ms = std::chrono::duration<double, std::milli>(end - begin).count();
        best = std::min(best, ms);
    }
    return best;
}

struct Config {
    std::string name;
    std::size_t n;
    std::size_t width;
    std::size_t stride;
    bool alternating;
    std::uint32_t seed;
};

}  // namespace

int main() {
    std::cout << std::fixed << std::setprecision(3);

    const Config configs[] = {
        {"canonical-100k-overlap", 100000, 1024, 1, false, 42},
        {"wide-4096-overlap",       100000, 4096, 1, false, 42},
        {"stride3-W257",            120000, 257, 3, false, 42},
        {"stride16-W128",           200000, 128, 16, false, 42},
        {"alternating-extremes-100k", 100000, 1024, 1, true, 20261210u},
    };

    int failures = 0;
    for (const Config& cfg : configs) {
        const std::vector<float> data = cfg.alternating
            ? alternating_extremes(cfg.n, cfg.seed, 2.0e38f, 1.0f, 3, 0)
            : workload(cfg.n);

        const SlideCheckReport report =
            window_slide_check(data, cfg.width, cfg.stride);
        if (!report.ok()) {
            std::cerr << cfg.name << ": first bad k=" << report.first_bad
                      << " got=" << report.first_got
                      << " ref=" << report.first_reference << "\n";
            return 1;
        }

        const double ref_ms = best_ms(
            [&] { return window_reference(data, cfg.width, cfg.stride); }, 7);
        const double slide_ms = best_ms(
            [&] { return window_slide(data, cfg.width, cfg.stride); }, 7);
        const double speedup = ref_ms / slide_ms;
        const double state_ratio =
            static_cast<double>(report.peak_aux_bytes) /
            static_cast<double>(cfg.width * sizeof(float));
        const double ref_windows_per_s = report.windows / (ref_ms / 1000.0);
        const double slide_windows_per_s = report.windows / (slide_ms / 1000.0);

        std::cout << "SLIDE_BENCH name=" << cfg.name
                  << " n=" << cfg.n
                  << " W=" << cfg.width
                  << " S=" << cfg.stride
                  << " windows=" << report.windows
                  << " ref_best_ms=" << ref_ms
                  << " slide_best_ms=" << slide_ms
                  << " speedup=" << speedup
                  << " ref_win_per_s=" << ref_windows_per_s
                  << " slide_win_per_s=" << slide_windows_per_s
                  << " fast=" << report.fast_windows
                  << " exact_direct=" << report.direct_windows
                  << " reused_segments=" << report.reused_segments
                  << " peak_aux_bytes=" << report.peak_aux_bytes
                  << " state_over_one_window_float=" << state_ratio
                  << "\n";

        if (cfg.name == "canonical-100k-overlap") {
            if (report.windows != 100000) {
                std::cerr << "expected exactly 100000 windows, got "
                          << report.windows << "\n";
                failures = 1;
            }
            if (report.direct_windows != 0) {
                std::cerr << "canonical load must stay on the fast segmented "
                             "path, direct=" << report.direct_windows << "\n";
                failures = 1;
            }
            if (state_ratio > 1.0) {
                std::cerr << "auxiliary state exceeds one window: ratio="
                          << state_ratio << "\n";
                failures = 1;
            }
            if (speedup < 2.0) {
                std::cerr << "canonical 100k run not faster than full "
                             "recompute: speedup=" << speedup << "\n";
                failures = 1;
            }
        }
    }

    if (failures) return 1;
    std::cerr << "bench checksum sink=" << bench_sink << "\n";
    std::cout << "slide-bench: all 100k-window comparisons passed and the "
                 "canonical sliding run is faster than full recompute\n";
    return 0;
}
