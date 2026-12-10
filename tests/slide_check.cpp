// ADC-014-G02 sliding-window verification / first-bad reproduction tool.
//
// Default run:
//   ./build/slide_check
//     - runs the library deterministic self-test (matrix + 100k canonical
//       windows + alternating-extreme stress + guard pages are exercised via
//       `make check`; here we additionally demonstrate the first-bad reporter
//       on the known-drifting naive add/remove baseline and prove the exact
//       first-bad position reproduces across repeated runs).
//
// Reproduction mode for a single deterministic case:
//   ./build/slide_check --repro <seed> <width> <stride> <count> [variant] [magnitude] [residual] [period]
//     regenerates the alternating-extreme input, checks EVERY window of
//     window_slide against window_reference and prints the first out-of-
//     tolerance position.  Exit status is 0 when all windows pass, 1 otherwise.

#include "reduce.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace adc014;

namespace {

double tolerance_for(double expected) {
    return 1e-4 + 1e-5 * std::abs(expected);
}

// The naive previous-result reuse the task warns about: carry one double
// accumulator and apply remove/add deltas.  Kept here as the local
// counterexample so the first-bad machinery can be demonstrated and
// reproduced; it is NOT part of the delivered sliding API.
std::vector<double> naive_incremental_windows(std::span<const float> data,
                                                std::size_t width,
                                                std::size_t stride) {
    if (width == 0 || stride == 0) throw std::invalid_argument("bad geometry");
    const std::size_t n = data.size();
    std::vector<double> output;
    if (n == 0) return output;

    double current = reference(data.subspan(0, std::min(width, n)));
    output.push_back(current);

    std::size_t start = 0;
    while (true) {
        const std::size_t remaining = n - start;
        if (stride > remaining) break;
        const std::size_t next_start = start + stride;
        const std::size_t old_end = start + std::min(width, remaining);
        const std::size_t new_end = std::min(n, next_start + width);
        const std::size_t remove_end = std::min(start + stride, old_end);
        for (std::size_t i = start; i < remove_end; ++i)
            current -= static_cast<double>(data[i]);
        for (std::size_t i = old_end; i < new_end; ++i)
            current += static_cast<double>(data[i]);
        start = next_start;
        output.push_back(current);
    }
    return output;
}

std::size_t first_bad_index(const std::vector<double>& got,
                            const std::vector<double>& expected,
                            double* got_value = nullptr,
                            double* ref_value = nullptr,
                            double* error_value = nullptr) {
    for (std::size_t k = 0; k < expected.size() && k < got.size(); ++k) {
        const double error = std::abs(got[k] - expected[k]);
        if (error > tolerance_for(expected[k])) {
            if (got_value) *got_value = got[k];
            if (ref_value) *ref_value = expected[k];
            if (error_value) *error_value = error;
            return k;
        }
    }
    return SlideCheckReport::npos;
}

int run_repro(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "usage: slide_check --repro <seed> <width> <stride> "
                     "<count> [variant] [magnitude] [residual] [period]\n";
        return 2;
    }
    const std::uint32_t seed = static_cast<std::uint32_t>(std::strtoul(argv[2], nullptr, 10));
    const std::size_t width = static_cast<std::size_t>(std::strtoull(argv[3], nullptr, 10));
    const std::size_t stride = static_cast<std::size_t>(std::strtoull(argv[4], nullptr, 10));
    const std::size_t count = static_cast<std::size_t>(std::strtoull(argv[5], nullptr, 10));
    const int variant = argc > 6 ? std::atoi(argv[6]) : 0;
    const float magnitude = argc > 7 ? static_cast<float>(std::atof(argv[7])) : 2.0e38f;
    const float residual = argc > 8 ? static_cast<float>(std::atof(argv[8])) : 1.0f;
    const std::size_t period = argc > 9 ? static_cast<std::size_t>(std::strtoull(argv[9], nullptr, 10)) : 3;

    std::cout << "repro seed=" << seed << " W=" << width << " S=" << stride
              << " n=" << count << " variant=" << variant
              << " M=" << magnitude << " r=" << residual << " P=" << period << "\n";

    const std::vector<float> data =
        alternating_extremes(count, seed, magnitude, residual, period, variant);
    const SlideCheckReport report = window_slide_check(data, width, stride);

    std::cout << "windows=" << report.windows
              << " fast=" << report.fast_windows
              << " direct=" << report.direct_windows
              << " peak_aux_bytes=" << report.peak_aux_bytes << "\n";
    if (report.ok()) {
        std::cout << "RESULT all windows within tolerance "
                     "(1e-4 + 1e-5*|reference|); no first-bad position\n";
        return 0;
    }
    std::cout << "RESULT first out-of-tolerance window k=" << report.first_bad
              << " start=" << report.first_start << " length=" << report.first_length
              << "\n  got=" << std::setprecision(17) << report.first_got
              << "\n  ref=" << report.first_reference
              << "\n  err=" << report.first_error
              << " tolerance=" << report.tolerance << "\n";
    return 1;
}

void demonstrate_naive_counterexample() {
    // The exact alternating-extreme long run used in the task's drift scenario.
    constexpr std::size_t n = 300000;
    constexpr std::size_t width = 1024;
    constexpr std::size_t stride = 1;
    const std::vector<float> data =
        alternating_extremes(n, 42, 2.0e38f, 1.0f, 3, 0);
    const std::vector<double> expected = window_reference(data, width, stride);

    double g1 = 0, r1 = 0, e1 = 0;
    const std::vector<double> naive1 = naive_incremental_windows(data, width, stride);
    const std::size_t bad1 = first_bad_index(naive1, expected, &g1, &r1, &e1);

    // Reproduce the first-bad position from the same deterministic input.
    double g2 = 0, r2 = 0, e2 = 0;
    const std::vector<double> naive2 = naive_incremental_windows(data, width, stride);
    const std::size_t bad2 = first_bad_index(naive2, expected, &g2, &r2, &e2);

    std::cout << "naive add/remove counterexample: windows=" << expected.size()
              << " first_bad_run1=" << bad1;
    if (bad1 != SlideCheckReport::npos)
        std::cout << " (k=" << bad1 << ", got=" << std::setprecision(17) << g1
                  << ", ref=" << r1 << ", err=" << e1
                  << ", tol=" << tolerance_for(r1) << ")";
    std::cout << "\n  reproducibility: first_bad_run2=" << bad2
              << (bad1 == bad2 && g1 == g2 ? " [identical]\n" : " [MISMATCH]\n");

    // The delivered sliding reducer must pass the identical case window by window.
    const SlideCheckReport slide_report = window_slide_check(data, width, stride);
    std::cout << "window_slide on same case: "
              << (slide_report.ok() ? "ALL WINDOWS PASS" : "FIRST BAD at k=" + std::to_string(slide_report.first_bad))
              << " (fast=" << slide_report.fast_windows
              << ", exact_direct=" << slide_report.direct_windows << ")\n";

    if (bad1 == SlideCheckReport::npos || bad1 != bad2 || g1 != g2)
        throw std::runtime_error("first-bad reproduction demo failed");
    if (!slide_report.ok())
        throw std::runtime_error("window_slide failed the drift counterexample");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::string(argv[1]) == "--repro")
            return run_repro(argc, argv);

        std::cout << "== ADC-014-G02 slide verification ==\n";
        slide_selftest();
        demonstrate_naive_counterexample();
        std::cout << "slide_check: all deterministic checks and first-bad "
                     "reproduction demonstrations passed\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "slide_check failed: " << ex.what() << "\n";
        return 1;
    }
}
