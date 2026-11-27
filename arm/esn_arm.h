// ReFIT RC-ARM: Echo State Network inference for ARM cores
// Pure C/C++ implementation for deployment comparison (RC-ARM vs RC-FPGA)
// Conforms to spec/model_spec.md sections 1-3

#ifndef ESN_ARM_H
#define ESN_ARM_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Model dimensions (spec section 2)
// ============================================================================

#define N_IN 6
#define N_H 64
#define N_OUT 6
#define T 128

// ============================================================================
// Data structures
// ============================================================================

// ESN model weights (loaded from artifacts/<model>/weights.bin, e.g. artifacts/esn/a1-64/weights.bin)
typedef struct {
    float W_in[N_H][N_IN];      // Input weights [64][6]
    float W_res[N_H][N_H];      // Reservoir weights [64][64]
    float b_res[N_H];           // Reservoir bias [64]
    float W_out[N_OUT][N_H];    // Readout weights [6][64]
    float b_out[N_OUT];         // Readout bias [6]
    float leak;                 // Leak rate a (spec section 2). 1 = non-leaky (RNN). Not in weights.bin:
                                // load_weights_binary sets 1, load_leak_from_manifest reads the model's value
} esn_weights_t;

// ESN state (per-window, reset before each inference)
typedef struct {
    float x[N_H];               // Reservoir state [64]
} esn_state_t;

// Normalization parameters (from artifacts/norm.json)
typedef struct {
    float mean[N_IN];           // Per-channel mean
    float std[N_IN];            // Per-channel std
} norm_params_t;

// ============================================================================
// Core inference functions
// ============================================================================

// Initialize ESN state to zeros
void esn_init_state(esn_state_t* state);

// Single time step update: y = tanh(W_res·x[t-1] + W_in·u[t] + b_res), x[t] = (1 - a)·x[t-1] + a·y
// with a = weights->leak (a = 1: x[t] = y). Input u[t] must already be normalized
void esn_step(esn_state_t* state, const float u[N_IN], const esn_weights_t* weights);

// Readout from final state: z = W_out·x[T] + b_out, return argmax(z)
int esn_readout(const esn_state_t* state, const esn_weights_t* weights, float logits[N_OUT]);

// Full window inference: process T steps and return predicted class
// Input X[T][N_IN] must already be normalized
int esn_infer_window(const float X[T][N_IN], const esn_weights_t* weights,
                     esn_state_t* state, float logits[N_OUT]);

// ============================================================================
// Data preprocessing
// ============================================================================

// Normalize a single window: u = (raw - mean[c]) / std[c]
void normalize_window(float X_norm[T][N_IN], const float X_raw[T][N_IN],
                     const norm_params_t* norm);

// Normalize a single input vector (for single-step inference)
void normalize_input(float u_norm[N_IN], const float u_raw[N_IN],
                    const norm_params_t* norm);

// ============================================================================
// Weight loading
// ============================================================================

// Load weights from binary file (artifacts/<model>/weights.bin). Sets weights->leak = 1
int load_weights_binary(esn_weights_t* weights, const char* path);

// Set weights->leak from the "leak" field of a golden manifest (artifacts/<model>/golden/manifest.json,
// spec section 4). A manifest without "leak" means 1. Returns -1 if the file can't be read
int load_leak_from_manifest(esn_weights_t* weights, const char* manifest_path);

// Load weights from generated C header (artifacts/<model>/weights.h; not implemented yet)
int load_weights_header(esn_weights_t* weights);

// Load normalization parameters from JSON
int load_norm_params(norm_params_t* norm, const char* path);

// ============================================================================
// Utility functions
// ============================================================================

// Argmax: return index of maximum element
int argmax(const float* arr, int n);

// Tanh activation (standard math library)
float tanh_activation(float x);

// Matrix-vector multiply: y = A·x + b (y[m], A[m][n], x[n], b[m])
void matvec_add(float* y, const float* A, const float* x, const float* b,
                int m, int n);

#ifdef __cplusplus
}
#endif

#endif // ESN_ARM_H
