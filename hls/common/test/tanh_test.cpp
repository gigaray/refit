// Unit test for tanh_lut() (plan task 3.1). Also the C-sim / co-sim testbench for tanh_top.
//
// 1. Bit-exact: tanh_vectors.h (generated from the Python model, fixedpoint.TANH_RECOMMENDED).
// 2. Accuracy vs. std::tanh on a dense accum_t grid: max error <= 1 state LSB, mean <= 2e-5.
// 3. Exactly odd, monotonic, and +-1 for |x| >= 8.
// 4. Narrow input type (state_t) agrees with the accum_t path.
//
// g++ without the Vitis tools, from the repo root (the Vitis include directory is needed because
// refit_common.h includes hls_stream.h, which the open-source ap_fixed headers don't have):
//   g++ -std=c++17 -O2 -isystem E:/Xilinx/2026.1/Vitis/include
//       hls/common/test/tanh_test.cpp hls/common/test/tanh_top.cpp -o build/tanh_test.exe
// In Vitis HLS: cd hls/common/test && vitis-run --mode hls --tcl run_hls.tcl
// Argument "quick" (run_hls.tcl passes it to co-simulation) runs a shorter sweep.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../refit_common.h"
#include "tanh_vectors.h"

state_t tanh_top(accum_t x);

static int failures = 0;
#define CHECK(cond, ...)                         \
    do {                                         \
        if (!(cond)) {                           \
            if (failures < 10) {                 \
                std::printf("FAIL: " __VA_ARGS__); \
                std::printf("\n");               \
            }                                    \
            failures++;                          \
        }                                        \
    } while (0)

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::strcmp(argv[1], "quick") == 0;
    const double lsb = std::ldexp(1.0, -(state_t::width - state_t::iwidth));

    // 1. bit-exact vectors
    for (int k = 0; k < TANH_VEC_N; k++) {
        accum_t x = std::ldexp((double)tanh_vectors[k][0], -TANH_VEC_X_F);  // exact
        state_t want = std::ldexp((double)tanh_vectors[k][1], -TANH_VEC_Y_F);
        state_t got = tanh_top(x);
        CHECK(got == want, "vector %d: x=%.9f got %.9f want %.9f", k, x.to_double(), got.to_double(),
              want.to_double());
    }
    std::printf("bit-exact vectors: %d checked\n", TANH_VEC_N);

    // 2.-3. dense sweep over [-12, 12] in steps of 2^-STEP (all values exact in accum_t)
    const int STEP = quick ? 6 : 14;
    const int N_RAND = quick ? 1000 : 200000;
    const long long n_half = 12LL << STEP;
    double max_err = 0, sum_err = 0, worst_x = 0;
    long long n = 0, n_inner = 0;
    state_t prev = -2;
    for (long long i = -n_half; i <= n_half; i++) {
        accum_t x = std::ldexp((double)i, -STEP);
        state_t y = tanh_top(x);
        double e = std::fabs(y.to_double() - std::tanh(x.to_double()));
        if (e > max_err) { max_err = e; worst_x = x.to_double(); }
        if (std::fabs(x.to_double()) <= 8) { sum_err += e; n_inner++; }
        CHECK(y >= prev, "not monotonic at x=%.9f", x.to_double());
        CHECK(tanh_top(accum_t(-x)) == state_t(-y), "not odd at x=%.9f", x.to_double());
        if (std::fabs(x.to_double()) >= 8) CHECK(y == state_t(x < 0 ? -1 : 1), "no saturation at %.3f", x.to_double());
        prev = y;
        n++;
    }
    // full-resolution random inputs (22 fraction bits)
    std::srand(2101);
    for (int k = 0; k < N_RAND; k++) {
        long long raw = ((long long)std::rand() * (RAND_MAX + 1LL) + std::rand()) % (24LL << 22) - (12LL << 22);
        accum_t x = std::ldexp((double)raw, -22);
        double e = std::fabs(tanh_top(x).to_double() - std::tanh(x.to_double()));
        if (e > max_err) { max_err = e; worst_x = x.to_double(); }
    }
    double mean_err = sum_err / n_inner;
    std::printf("sweep: %lld grid points (2^-%d) + %d random; max err %.3e (%.3f LSB) at x=%.6f; "
                "mean err (|x|<=8) %.3e\n", n, STEP, N_RAND, max_err, max_err / lsb, worst_x, mean_err);
    CHECK(max_err <= lsb, "max error %.3e > 1 LSB", max_err);
    CHECK(mean_err <= 2e-5, "mean error %.3e > 2e-5", mean_err);

    // extremes of accum_t
    accum_t mn = 0;
    mn[accum_t::width - 1] = 1;                         // most negative accum_t (-512)
    CHECK(tanh_top(mn) == state_t(-1), "most negative accum_t");
    CHECK(tanh_top(accum_t(511.99)) == state_t(1), "large positive accum_t");

    // 4. narrow input type: same answer as going through accum_t
    for (int i = -(2 << 14); i < (2 << 14); i += 7) {
        state_t xs = std::ldexp((double)i, -14);
        CHECK(tanh_lut(xs) == tanh_lut(accum_t(xs)), "state_t input differs at %.6f", xs.to_double());
    }

    if (failures) {
        std::printf("tanh_test: %d FAILURES\n", failures);
        return 1;
    }
    std::printf("tanh_test: PASS\n");
    return 0;
}
