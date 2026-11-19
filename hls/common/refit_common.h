// ReFIT — Shared HLS definitions
// Common constants, fixed-point types, and helper functions for all HLS kernels.
// Conforms to spec/model_spec.md sections 2 and 5.

#ifndef REFIT_COMMON_H
#define REFIT_COMMON_H

#include <ap_fixed.h>
#include <ap_int.h>
#include <hls_stream.h>

// ============================================================================
// Model dimensions (spec section 2, AGREED)
// ============================================================================

constexpr int N_IN = 6;    // Input channels (total_acc x/y/z, body_gyro x/y/z)
constexpr int N_H = 64;    // Reservoir / hidden units
constexpr int N_OUT = 6;   // Output classes
constexpr int T = 128;     // Time steps per window

// ============================================================================
// Fixed-point types (spec section 5, TBD → initial candidates)
// ============================================================================
// These types follow the spec's proposed formats. Adjust after quantization
// simulation if needed.

// State vector x[t] and tanh output: range (-1, 1)
// ap_fixed<16,2> gives 1 sign bit + 1 integer bit + 14 fractional bits
typedef ap_fixed<16, 2> state_t;

// Normalized input u[t]: z-scores, measured |u| max ~15 on fit set
// ap_fixed<16,5> gives 1 sign bit + 4 integer bits + 11 fractional bits
typedef ap_fixed<16, 5> input_t;

// Weights W_res, W_in: spectral radius scaled, typically in (-1, 1) range
// Using same format as state for now; check actual weight ranges
typedef ap_fixed<16, 2> weight_t;

// Bias terms: same format as weights initially
typedef ap_fixed<16, 2> bias_t;

// Accumulator for matrix-vector products: sum of up to N_H products
// ap_fixed<32,10> gives 1 sign + 9 integer bits + 22 fractional bits
// Sufficient for 64 products of 16-bit values
typedef ap_fixed<32, 10> accum_t;

// Readout logits z: wider range, depends on W_out magnitudes
// Using accumulator type for now; refine after weight export
typedef ap_fixed<32, 10> logit_t;

// Class index: 0..5
typedef ap_uint<3> class_t;

// ============================================================================
// Memory access hints for HLS
// ============================================================================

// Suggested AXI interface widths (in bits)
constexpr int AXI_DATA_WIDTH = 32;    // AXI-Lite for control/status
constexpr int AXI_STREAM_WIDTH = 64;  // AXI-Stream for data (optional)

// ============================================================================
// Utility macros
// ============================================================================

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))

// Argmax helper: returns index of maximum element in array
template<typename T, int N>
inline int argmax(const T arr[N]) {
    #pragma HLS INLINE
    int max_idx = 0;
    T max_val = arr[0];
    for (int i = 1; i < N; i++) {
        #pragma HLS UNROLL
        if (arr[i] > max_val) {
            max_val = arr[i];
            max_idx = i;
        }
    }
    return max_idx;
}

// ============================================================================
// Tanh lookup table (spec section 5, option a: LUT with linear interpolation)
// ============================================================================
// Table spans [-4, 4] with linear interpolation, saturates to ±1 outside range.
// Table size TBD; using 256 entries for now (0.03125 spacing).

constexpr int TANH_LUT_SIZE = 256;
constexpr float TANH_LUT_MIN = -4.0f;
constexpr float TANH_LUT_MAX = 4.0f;
constexpr float TANH_LUT_STEP = (TANH_LUT_MAX - TANH_LUT_MIN) / (TANH_LUT_SIZE - 1);

// Tanh LUT implementation
// Note: In production, the LUT would be initialized with precomputed tanh values.
// For now, we declare the interface; actual table will be populated in implementation.
template<typename T>
state_t tanh_lut(T x) {
    #pragma HLS INLINE

    // Convert input to float for table lookup
    float x_f = x.to_float();

    // Saturate to [-4, 4]
    if (x_f <= TANH_LUT_MIN) return state_t(-1.0f);
    if (x_f >= TANH_LUT_MAX) return state_t(1.0f);

    // Compute table index and interpolation factor
    float normalized = (x_f - TANH_LUT_MIN) / TANH_LUT_STEP;
    int idx = int(normalized);
    float frac = normalized - float(idx);

    // Table lookup with linear interpolation
    // In actual implementation, tanh_table would be a ROM initialized with tanh values
    // For synthesis, this would be: return tanh_table[idx] + frac * (tanh_table[idx+1] - tanh_table[idx]);

    // Placeholder: use standard tanh for C simulation
    // Replace with actual LUT in synthesis
    #ifdef __SYNTHESIS__
        // Actual LUT access would go here
        #error "Tanh LUT table must be implemented for synthesis"
    #else
        #include <cmath>
        return state_t(std::tanh(x_f));
    #endif
}

// ============================================================================
// Weight array sizes (for weight loading interface)
// ============================================================================

constexpr int W_IN_SIZE = N_H * N_IN;        // 384 elements
constexpr int W_RES_SIZE = N_H * N_H;        // 4096 elements
constexpr int B_RES_SIZE = N_H;              // 64 elements
constexpr int W_OUT_SIZE = N_OUT * N_H;      // 384 elements
constexpr int B_OUT_SIZE = N_OUT;            // 6 elements

constexpr int TOTAL_WEIGHT_COUNT = W_IN_SIZE + W_RES_SIZE + B_RES_SIZE + W_OUT_SIZE + B_OUT_SIZE;  // 4934 elements

// ============================================================================
// Function prototypes for weight loading (implemented per kernel)
// ============================================================================

// Each kernel will implement its own weight loading from the generated weights.h
// This header declares the interface; actual weight data comes from python/export.py

#endif // REFIT_COMMON_H
