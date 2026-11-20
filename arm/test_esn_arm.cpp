// Test program for RC-ARM implementation
// Tests against golden vectors when available

#include "esn_arm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Class names for pretty printing
const char* class_names[] = {
    "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
    "SITTING", "STANDING", "LAYING"
};

// Test with placeholder data (until golden vectors are available)
int test_placeholder() {
    printf("=== RC-ARM Placeholder Test ===\n");

    esn_weights_t weights;
    esn_state_t state;
    norm_params_t norm;

    // Initialize placeholder weights (zeros for now)
    memset(&weights, 0, sizeof(weights));
    memset(&norm, 0, sizeof(norm));

    // Set norm to identity (mean=0, std=1)
    for (int i = 0; i < N_IN; i++) {
        norm.std[i] = 1.0f;
    }

    // Create test input (simple pattern)
    float X[T][N_IN];
    for (int t = 0; t < T; t++) {
        for (int c = 0; c < N_IN; c++) {
            X[t][c] = 0.1f * t + 0.01f * c;
        }
    }

    // Run inference
    float logits[N_OUT];
    int predicted_class = esn_infer_window(X, &weights, &state, logits);

    printf("Predicted class: %d (%s)\n", predicted_class, class_names[predicted_class]);
    printf("Logits: [");
    for (int i = 0; i < N_OUT; i++) {
        printf("%.6f%s", logits[i], i < N_OUT - 1 ? ", " : "");
    }
    printf("]\n");

    printf("Final state (first 8): [");
    for (int i = 0; i < 8; i++) {
        printf("%.6f%s", state.x[i], i < 7 ? ", " : "");
    }
    printf("...]\n\n");

    return 0;
}

// Test against golden vectors (when available)
int test_golden(const char* golden_dir) {
    printf("=== RC-ARM Golden Vector Test ===\n");
    printf("Golden directory: %s\n", golden_dir);

    // Load normalization parameters
    char norm_path[512];
    snprintf(norm_path, sizeof(norm_path), "%s/../norm.json", golden_dir);

    norm_params_t norm;
    if (load_norm_params(&norm, norm_path) != 0) {
        fprintf(stderr, "Warning: Could not load norm params from %s\n", norm_path);
        fprintf(stderr, "Using identity normalization\n");
        memset(&norm, 0, sizeof(norm));
        for (int i = 0; i < N_IN; i++) {
            norm.std[i] = 1.0f;
        }
    } else {
        printf("Loaded normalization params\n");
        printf("  mean: [%.6f, %.6f, %.6f, %.6f, %.6f, %.6f]\n",
               norm.mean[0], norm.mean[1], norm.mean[2],
               norm.mean[3], norm.mean[4], norm.mean[5]);
        printf("  std:  [%.6f, %.6f, %.6f, %.6f, %.6f, %.6f]\n",
               norm.std[0], norm.std[1], norm.std[2],
               norm.std[3], norm.std[4], norm.std[5]);
    }

    // TODO: Load weights from artifacts/esn/weights.bin
    printf("\nError: Weight loading not yet implemented\n");
    printf("Waiting for trained ESN model to be exported\n");

    // TODO: Load golden test vectors
    printf("Golden vector comparison not yet implemented\n");
    printf("Waiting for artifacts/esn/golden/ to be generated\n");

    return -1;
}

// Benchmark inference performance
void benchmark(esn_weights_t* weights, int n_iterations) {
    printf("=== RC-ARM Performance Benchmark ===\n");
    printf("Iterations: %d\n", n_iterations);

    esn_state_t state;
    norm_params_t norm;

    // Setup (identity normalization, zero weights for now)
    memset(&norm, 0, sizeof(norm));
    for (int i = 0; i < N_IN; i++) {
        norm.std[i] = 1.0f;
    }

    // Create test input
    float X[T][N_IN];
    for (int t = 0; t < T; t++) {
        for (int c = 0; c < N_IN; c++) {
            X[t][c] = 0.1f * t + 0.01f * c;
        }
    }

    // Warm-up
    float logits[N_OUT];
    esn_infer_window(X, weights, &state, logits);

    // Benchmark
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);

    for (int i = 0; i < n_iterations; i++) {
        esn_infer_window(X, weights, &state, logits);
    }

    clock_gettime(CLOCK_MONOTONIC, &end);

    double elapsed_s = (end.tv_sec - start.tv_sec) +
                       (end.tv_nsec - start.tv_nsec) / 1e9;
    double per_window_ms = (elapsed_s * 1000.0) / n_iterations;
    double throughput = n_iterations / elapsed_s;

    printf("Total time: %.3f s\n", elapsed_s);
    printf("Per-window latency: %.3f ms\n", per_window_ms);
    printf("Throughput: %.1f windows/s\n", throughput);

    // Compute estimated MACs
    int macs_per_step = N_H * N_H + N_H * N_IN;  // Recurrent + input
    int macs_readout = N_OUT * N_H;
    int total_macs = macs_per_step * T + macs_readout;

    printf("MACs per window: %d (%.3f MMAC)\n", total_macs, total_macs / 1e6);
    printf("Estimated MMAC/s: %.1f\n", (total_macs * throughput) / 1e6);
    printf("\n");
}

int main(int argc, char** argv) {
    printf("ReFIT RC-ARM Test Program\n");
    printf("Model: ESN (N_in=%d, N_h=%d, N_out=%d, T=%d)\n\n", N_IN, N_H, N_OUT, T);

    if (argc > 1 && strcmp(argv[1], "golden") == 0) {
        const char* golden_dir = argc > 2 ? argv[2] : "../../artifacts/esn/golden";
        return test_golden(golden_dir);
    }

    if (argc > 1 && strcmp(argv[1], "benchmark") == 0) {
        int n_iter = argc > 2 ? atoi(argv[2]) : 1000;
        esn_weights_t weights;
        memset(&weights, 0, sizeof(weights));
        benchmark(&weights, n_iter);
        return 0;
    }

    // Default: placeholder test
    return test_placeholder();
}
