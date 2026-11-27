// ReFIT RC-ARM: Echo State Network inference implementation
// See esn_arm.h for API documentation

#include "esn_arm.h"
#include <math.h>
#include <string.h>
#include <stdio.h>

// ============================================================================
// Core inference functions
// ============================================================================

void esn_init_state(esn_state_t* state) {
    memset(state->x, 0, sizeof(state->x));
}

void esn_step(esn_state_t* state, const float u[N_IN], const esn_weights_t* weights) {
    float x_new[N_H];

    // x_new = W_res·x + W_in·u + b_res
    for (int i = 0; i < N_H; i++) {
        float acc = weights->b_res[i];

        // W_res·x contribution
        for (int j = 0; j < N_H; j++) {
            acc += weights->W_res[i][j] * state->x[j];
        }

        // W_in·u contribution
        for (int j = 0; j < N_IN; j++) {
            acc += weights->W_in[i][j] * u[j];
        }

        // Apply tanh activation, then the leak blend (spec section 2): x = x + a·(y - x).
        // a = 1 (RNN, non-leaky ESN) keeps the plain update x = y exactly.
        float y = tanhf(acc);
        float a = weights->leak;
        x_new[i] = (a == 1.0f) ? y : state->x[i] + a * (y - state->x[i]);
    }

    // Update state
    memcpy(state->x, x_new, sizeof(x_new));
}

int esn_readout(const esn_state_t* state, const esn_weights_t* weights, float logits[N_OUT]) {
    // z = W_out·x[T] + b_out
    for (int i = 0; i < N_OUT; i++) {
        float acc = weights->b_out[i];
        for (int j = 0; j < N_H; j++) {
            acc += weights->W_out[i][j] * state->x[j];
        }
        logits[i] = acc;
    }

    // Return argmax(z)
    return argmax(logits, N_OUT);
}

int esn_infer_window(const float X[T][N_IN], const esn_weights_t* weights,
                     esn_state_t* state, float logits[N_OUT]) {
    // Reset state at window start (spec section 1)
    esn_init_state(state);

    // Process all T time steps
    for (int t = 0; t < T; t++) {
        esn_step(state, X[t], weights);
    }

    // Readout from final state
    return esn_readout(state, weights, logits);
}

// ============================================================================
// Data preprocessing
// ============================================================================

void normalize_window(float X_norm[T][N_IN], const float X_raw[T][N_IN],
                     const norm_params_t* norm) {
    for (int t = 0; t < T; t++) {
        for (int c = 0; c < N_IN; c++) {
            X_norm[t][c] = (X_raw[t][c] - norm->mean[c]) / norm->std[c];
        }
    }
}

void normalize_input(float u_norm[N_IN], const float u_raw[N_IN],
                    const norm_params_t* norm) {
    for (int c = 0; c < N_IN; c++) {
        u_norm[c] = (u_raw[c] - norm->mean[c]) / norm->std[c];
    }
}

// ============================================================================
// Weight loading
// ============================================================================

int load_weights_binary(esn_weights_t* weights, const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open weights file: %s\n", path);
        return -1;
    }

    // Read weights in order: W_in, W_res, b_res, W_out, b_out
    size_t n = 0;
    n += fread(weights->W_in, sizeof(float), N_H * N_IN, f);
    n += fread(weights->W_res, sizeof(float), N_H * N_H, f);
    n += fread(weights->b_res, sizeof(float), N_H, f);
    n += fread(weights->W_out, sizeof(float), N_OUT * N_H, f);
    n += fread(weights->b_out, sizeof(float), N_OUT, f);

    fclose(f);

    size_t expected = N_H * N_IN + N_H * N_H + N_H + N_OUT * N_H + N_OUT;
    if (n != expected) {
        fprintf(stderr, "Weight file size mismatch: read %zu, expected %zu\n", n, expected);
        return -1;
    }

    // weights.bin holds only the five arrays (spec section 4); the leak comes from the manifest
    weights->leak = 1.0f;
    return 0;
}

int load_leak_from_manifest(esn_weights_t* weights, const char* manifest_path) {
    FILE* f = fopen(manifest_path, "r");
    if (!f) {
        fprintf(stderr, "Failed to open manifest: %s\n", manifest_path);
        return -1;
    }

    // Look for the top-level line  "leak": <value>,  (absent means non-leaky)
    float leak = 1.0f;
    char line[1024];
    while (fgets(line, sizeof(line), f)) {
        const char* p = strstr(line, "\"leak\":");
        if (p && sscanf(p + 7, " %f", &leak) == 1) {
            break;
        }
    }
    fclose(f);

    if (!(leak > 0.0f && leak <= 1.0f)) {
        fprintf(stderr, "Invalid leak %g in %s\n", leak, manifest_path);
        return -1;
    }
    weights->leak = leak;
    return 0;
}

int load_weights_header(esn_weights_t* weights) {
    // When weights.h is generated, it will define the weight arrays
    // For now, return error since weights don't exist yet
    fprintf(stderr, "load_weights_header: weights.h not generated yet\n");
    return -1;

    // Future implementation will look like:
    // extern const float W_in_data[N_H][N_IN];
    // extern const float W_res_data[N_H][N_H];
    // ... etc
    // memcpy(weights->W_in, W_in_data, sizeof(weights->W_in));
    // return 0;
}

int load_norm_params(norm_params_t* norm, const char* path) {
    FILE* f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "Failed to open norm file: %s\n", path);
        return -1;
    }

    // Simple JSON parsing: look for "mean": [...] and "std": [...]
    char line[1024];
    int in_mean = 0, in_std = 0;
    int mean_idx = 0, std_idx = 0;

    while (fgets(line, sizeof(line), f)) {
        if (strstr(line, "\"mean\"")) {
            in_mean = 1;
            continue;
        }
        if (strstr(line, "\"std\"")) {
            in_std = 1;
            in_mean = 0;
            continue;
        }

        if (in_mean && mean_idx < N_IN) {
            if (sscanf(line, " %f,", &norm->mean[mean_idx]) == 1 ||
                sscanf(line, " %f", &norm->mean[mean_idx]) == 1) {
                mean_idx++;
            }
        }

        if (in_std && std_idx < N_IN) {
            if (sscanf(line, " %f,", &norm->std[std_idx]) == 1 ||
                sscanf(line, " %f", &norm->std[std_idx]) == 1) {
                std_idx++;
            }
        }

        if (strstr(line, "]") && in_std) {
            in_std = 0;
        }
    }

    fclose(f);

    if (mean_idx != N_IN || std_idx != N_IN) {
        fprintf(stderr, "Incomplete norm params: mean %d, std %d (expected %d each)\n",
                mean_idx, std_idx, N_IN);
        return -1;
    }

    return 0;
}

// ============================================================================
// Utility functions
// ============================================================================

int argmax(const float* arr, int n) {
    int max_idx = 0;
    float max_val = arr[0];
    for (int i = 1; i < n; i++) {
        if (arr[i] > max_val) {
            max_val = arr[i];
            max_idx = i;
        }
    }
    return max_idx;
}

float tanh_activation(float x) {
    return tanhf(x);
}

void matvec_add(float* y, const float* A, const float* x, const float* b,
                int m, int n) {
    for (int i = 0; i < m; i++) {
        float acc = b ? b[i] : 0.0f;
        for (int j = 0; j < n; j++) {
            acc += A[i * n + j] * x[j];
        }
        y[i] = acc;
    }
}
