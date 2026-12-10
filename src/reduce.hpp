#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace adc014 {
struct ParallelResult {
    double sum;
    std::vector<std::size_t> completion_order;
};
struct ViewTask { std::size_t begin; std::size_t length; };
using Reducer = double (*)(std::span<const float>);
std::vector<float> workload(std::size_t count);
double reference(std::span<const float> data);
double scalar_tail(std::span<const float> data);
double masked_tail(std::span<const float> data);
double segmented_tail(std::span<const float> data);
double vector_prefix(std::span<const float> data, std::size_t& consumed);
void guard_check();
ParallelResult parallel_unordered(std::span<const float> data,
                                  std::span<const std::size_t> ends);
// Deterministic timing fixture for the numerical-order regression test.
ParallelResult parallel_test_schedule(std::span<const float> data,
                                      std::span<const std::size_t> ends,
                                      std::span<const int> pause_us);
std::vector<double> window_reference(std::span<const float> data,
                                     std::size_t width, std::size_t stride);
std::vector<double> reduce_many(std::span<const float> data,
                                std::span<const ViewTask> views);

// ---------------------------------------------------------------------------
// ADC-014-G02: long-running sliding-window reduction.
//
// window_slide has exactly the same window geometry and output order as
// window_reference (starts at 0, stride, 2*stride, ... while start < n; the
// last window is clamped to the remaining elements) but reuses immutable
// per-segment sequential double folds across overlapping windows.  No running
// accumulator is ever carried from one window to the next, so large
// cancelling values added/removed over a long run cannot accumulate drift.
//
// Each window is assembled in index order from freshly folded edge pieces and
// cached whole-segment folds.  A conservative rounding-risk envelope (driven by
// the window's alternating-extreme magnitude) routes association-sensitive
// windows to the exact sequential reference fold; those windows are computed
// bit-for-bit by `reference`.  The report below records that split and the
// peak auxiliary storage, which stays below one complete window of floats.
// ---------------------------------------------------------------------------

// Reproducible alternating-extreme stress input: a deterministic LCG drives
// the non-extreme slots while the period slots alternate between +magnitude
// and -magnitude with a small residual, the pattern that defeats naive
// add/remove sliding sums.
std::vector<float> alternating_extremes(std::size_t count,
                                        std::uint32_t seed,
                                        float magnitude = 1.0e8f,
                                        float residual = 1.0f,
                                        std::size_t period = 4,
                                        int variant = 0);

struct SlideCheckReport {
    static constexpr std::size_t npos = static_cast<std::size_t>(-1);
    std::size_t windows = 0;                 // compared window count
    std::size_t first_bad = npos;            // first window over tolerance
    std::size_t first_start = 0;              // absolute start of that window
    std::size_t first_length = 0;             // its clamped length
    double first_got = 0.0;
    double first_reference = 0.0;
    double first_error = 0.0;
    double tolerance = 0.0;
    std::size_t fast_windows = 0;              // served by segmented rolling path
    std::size_t direct_windows = 0;           // served by exact reference fold
    std::size_t reused_segments = 0;          // cached segment folds reused
    std::size_t computed_segments = 0;         // segment folds computed once
    std::size_t peak_aux_bytes = 0;           // peak extra heap state
    bool ok() const { return first_bad == npos; }
};

// Faster counterpart of window_reference with the identical contract.
std::vector<double> window_slide(std::span<const float> data,
                                  std::size_t width, std::size_t stride);

// Run window_slide and compare EVERY window against window_reference using the
// project tolerance 1e-4 + 1e-5*|reference|.  Stops at the first mismatch and
// fills the reproducible first-bad fields.  When `optimized_out` is non-null
// the optimized values are copied there.
SlideCheckReport window_slide_check(std::span<const float> data,
                                    std::size_t width, std::size_t stride,
                                    std::vector<double>* optimized_out = nullptr);

// Deterministic correctness matrix + first-bad machinery + state budget.
// Throws/asserts on failure; invoked by `make check`.
void slide_selftest();

// Guard-page safety for the sliding paths: the final element of every tested
// array is placed immediately before a PROT_NONE page, so any out-of-bounds
// read kills the process.
void slide_guard_check();
}
