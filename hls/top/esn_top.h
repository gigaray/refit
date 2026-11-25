// ReFIT HLS Top-Level Accelerator
// Integrates reservoir state-update and readout kernels into single IP
// Conforms to spec/model_spec.md

#ifndef ESN_TOP_H
#define ESN_TOP_H

#include "../common/refit_common.h"

// ============================================================================
// Top-level accelerator interface
// ============================================================================
// This is the single IP block that will be exported to Vivado.
// It calls the reservoir kernel (Abhijit) and readout kernel (Ronnie).

// Control/status registers
#define CTRL_START  0x01
#define CTRL_RESET  0x02
#define STATUS_DONE 0x01
#define STATUS_IDLE 0x02

// Top-level function: process one window and return predicted class
// Uses s_axilite control bundle with ap_ctrl_hs protocol
// Host writes input_window/logits addresses, then starts; reads predicted_class when done
void esn_accelerator(
    // Inputs: normalized window [T][N_IN] in DDR
    input_t input_window[T * N_IN],

    // Outputs: logits array in DDR, predicted class in register
    logit_t logits[N_OUT],
    class_t* predicted_class
);

// ============================================================================
// Component kernels (implemented by other team members)
// ============================================================================

// Reservoir state update kernel (Abhijit's responsibility)
// x[t] = tanh(W_res·x[t-1] + W_in·u[t] + b_res)
void reservoir_kernel(
    const input_t u[N_IN],        // Current input
    state_t x_prev[N_H],          // Previous state (read/write)
    const weight_t W_in[N_H][N_IN],
    const weight_t W_res[N_H][N_H],
    const bias_t b_res[N_H]
);

// Readout and activation kernel (Ronnie's responsibility)
// z = W_out·x[T] + b_out, return argmax(z)
class_t readout_kernel(
    const state_t x_final[N_H],   // Final reservoir state
    logit_t logits[N_OUT],        // Output logits
    const readout_weight_t W_out[N_OUT][N_H],
    const readout_bias_t b_out[N_OUT]
);

#endif // ESN_TOP_H
