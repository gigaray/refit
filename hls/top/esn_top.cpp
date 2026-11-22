// ReFIT HLS Top-Level Accelerator Implementation

#include "esn_top.h"
#include "../common/weights.h"

// ============================================================================
// Stub implementations of component kernels
// ============================================================================
// These are placeholders until Abhijit and Ronnie complete their kernels.
// Replace these with actual implementations from hls/reservoir/ and hls/readout/

void reservoir_kernel(
    const input_t u[N_IN],
    state_t x_prev[N_H],
    const weight_t W_in[N_H][N_IN],
    const weight_t W_res[N_H][N_H],
    const bias_t b_res[N_H]
) {
    #pragma HLS INLINE off
    #pragma HLS ARRAY_PARTITION variable=u complete
    #pragma HLS ARRAY_PARTITION variable=x_prev complete dim=1

    // Placeholder: ESN state update
    // x[t] = tanh(W_res·x[t-1] + W_in·u[t] + b_res)

    state_t x_new[N_H];
    #pragma HLS ARRAY_PARTITION variable=x_new complete

    NEURON_LOOP: for (int i = 0; i < N_H; i++) {
        #pragma HLS PIPELINE II=1

        accum_t acc = b_res[i];

        // Recurrent contribution
        RES_MAC: for (int j = 0; j < N_H; j++) {
            acc += W_res[i][j] * x_prev[j];
        }

        // Input contribution
        IN_MAC: for (int j = 0; j < N_IN; j++) {
            acc += W_in[i][j] * u[j];
        }

        // Activation
        x_new[i] = tanh_lut(acc);
    }

    // Update state
    UPDATE_LOOP: for (int i = 0; i < N_H; i++) {
        x_prev[i] = x_new[i];
    }
}

class_t readout_kernel(
    const state_t x_final[N_H],
    logit_t logits[N_OUT],
    const weight_t W_out[N_OUT][N_H],
    const bias_t b_out[N_OUT]
) {
    #pragma HLS INLINE off
    #pragma HLS ARRAY_PARTITION variable=x_final complete
    #pragma HLS ARRAY_PARTITION variable=logits complete
    #pragma HLS ARRAY_PARTITION variable=b_out complete

    // Placeholder: Readout computation
    // z = W_out·x[T] + b_out

    READOUT_LOOP: for (int i = 0; i < N_OUT; i++) {
        #pragma HLS PIPELINE II=1

        accum_t acc = b_out[i];

        MAC_LOOP: for (int j = 0; j < N_H; j++) {
            acc += W_out[i][j] * x_final[j];
        }

        logits[i] = logit_t(acc);
    }

    // Argmax
    return class_t(argmax<logit_t, N_OUT>(logits));
}

// ============================================================================
// Top-level accelerator
// ============================================================================

void esn_accelerator(
    input_t input_window[T * N_IN],
    class_t* predicted_class,
    logit_t logits[N_OUT],
    volatile ap_uint<32>* control,
    volatile ap_uint<32>* status
) {
    // AXI interface pragmas
    #pragma HLS INTERFACE mode=m_axi port=input_window depth=768 bundle=gmem0
    #pragma HLS INTERFACE mode=m_axi port=logits depth=6 bundle=gmem1
    #pragma HLS INTERFACE mode=ap_none port=predicted_class
    #pragma HLS INTERFACE mode=ap_none port=control
    #pragma HLS INTERFACE mode=ap_none port=status
    #pragma HLS INTERFACE mode=ap_ctrl_none port=return

    // Internal state and weight storage
    static state_t x[N_H];
    #pragma HLS ARRAY_PARTITION variable=x complete

    // Weights stored in BRAM (loaded once at startup)
    // In actual implementation, these would be loaded from DDR or programmed at bitstream time
    #ifdef USE_PLACEHOLDER_WEIGHTS
        static const weight_t W_in_local[N_H][N_IN] = {0};
        static const weight_t W_res_local[N_H][N_H] = {0};
        static const bias_t b_res_local[N_H] = {0};
        static const weight_t W_out_local[N_OUT][N_H] = {0};
        static const bias_t b_out_local[N_OUT] = {0};
    #else
        // Load from generated weights.h
        #include "../common/weights.h"
        static weight_t W_in_local[N_H][N_IN];
        static weight_t W_res_local[N_H][N_H];
        static bias_t b_res_local[N_H];
        static weight_t W_out_local[N_OUT][N_H];
        static bias_t b_out_local[N_OUT];

        // Weight initialization (first call only)
        static bool weights_loaded = false;
        if (!weights_loaded) {
            // Copy from generated constants to local BRAM
            // (Implementation details depend on how weights.h is generated)
            weights_loaded = true;
        }
    #endif

    // Check control signals
    ap_uint<32> ctrl = *control;
    if (ctrl & CTRL_RESET) {
        // Reset state
        for (int i = 0; i < N_H; i++) {
            #pragma HLS UNROLL
            x[i] = state_t(0);
        }
        *status = STATUS_IDLE;
        return;
    }

    if (!(ctrl & CTRL_START)) {
        *status = STATUS_IDLE;
        return;
    }

    // Mark busy
    *status = 0;

    // Initialize state (spec: x[0] = 0)
    INIT_LOOP: for (int i = 0; i < N_H; i++) {
        #pragma HLS UNROLL
        x[i] = state_t(0);
    }

    // Process T time steps
    TIME_LOOP: for (int t = 0; t < T; t++) {
        #pragma HLS LOOP_TRIPCOUNT min=128 max=128

        // Load current input u[t]
        input_t u[N_IN];
        #pragma HLS ARRAY_PARTITION variable=u complete

        LOAD_INPUT: for (int i = 0; i < N_IN; i++) {
            #pragma HLS UNROLL
            u[i] = input_window[t * N_IN + i];
        }

        // Update reservoir state
        reservoir_kernel(u, x, W_in_local, W_res_local, b_res_local);
    }

    // Compute readout from final state
    class_t pred_class = readout_kernel(x, logits, W_out_local, b_out_local);

    // Write outputs
    *predicted_class = pred_class;

    // Mark done
    *status = STATUS_DONE;
}
