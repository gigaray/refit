// ReFIT readout kernel (spec/model_spec.md section 3).
//
// Arithmetic: each product W_out[i][j] * x_final[j] is exact in
// ap_fixed<32,4> (28 fractional bits) and is truncated once to accum_t
// (22 fractional bits). The sum of accum_t values is then exact, so all
// variants produce bit-identical logits regardless of summation order.
// Range: |W_out|, |x|, |b_out| < 2 (16,2 types), so |z| < 64*4 + 2 < 512.

#include "readout_kernel.h"

class_t readout_kernel(
    const state_t x_final[N_H],
    logit_t logits[N_OUT],
    const weight_t W_out[N_OUT][N_H],
    const bias_t b_out[N_OUT]
) {
#pragma HLS INLINE off

    logit_t z[N_OUT];
#pragma HLS ARRAY_PARTITION variable=z complete

#if READOUT_VARIANT == 0
    ROW: for (int i = 0; i < N_OUT; i++) {
        accum_t acc = b_out[i];
        MAC: for (int j = 0; j < N_H; j++) {
#pragma HLS PIPELINE II=1
            accum_t p = W_out[i][j] * x_final[j];
            acc += p;
        }
        z[i] = acc;
    }

#elif READOUT_VARIANT == 1
    constexpr int U = 8;  // keep equal to the pragma factors below
#pragma HLS ARRAY_PARTITION variable=x_final cyclic factor=8
#pragma HLS ARRAY_PARTITION variable=W_out cyclic factor=8 dim=2
    ROW: for (int i = 0; i < N_OUT; i++) {
        accum_t acc = b_out[i];
        MAC: for (int jj = 0; jj < N_H; jj += U) {
#pragma HLS PIPELINE II=1
            accum_t part = 0;
            LANE: for (int k = 0; k < U; k++) {
#pragma HLS UNROLL
                accum_t p = W_out[i][jj + k] * x_final[jj + k];
                part += p;
            }
            acc += part;
        }
        z[i] = acc;
    }

#elif READOUT_VARIANT == 2
#pragma HLS ARRAY_PARTITION variable=x_final complete
#pragma HLS ARRAY_PARTITION variable=W_out complete dim=2
    ROW: for (int i = 0; i < N_OUT; i++) {
#pragma HLS PIPELINE II=1
        accum_t acc = b_out[i];
        MAC: for (int j = 0; j < N_H; j++) {
#pragma HLS UNROLL
            accum_t p = W_out[i][j] * x_final[j];
            acc += p;
        }
        z[i] = acc;
    }

#else
#error "READOUT_VARIANT must be 0, 1 or 2"
#endif

    OUT: for (int i = 0; i < N_OUT; i++) {
#pragma HLS UNROLL
        logits[i] = z[i];
    }
    return class_t(argmax<logit_t, N_OUT>(z));
}
