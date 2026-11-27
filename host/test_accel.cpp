// Test program for ESN FPGA accelerator host driver

#include "esn_accel.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Class names
const char* class_names[] = {
    "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
    "SITTING", "STANDING", "LAYING"
};

// Test with synthetic data
int test_synthetic(esn_accel_t* accel) {
    printf("=== Synthetic Data Test ===\n");

    // Create test input
    float input[128][6];
    for (int t = 0; t < 128; t++) {
        for (int c = 0; c < 6; c++) {
            input[t][c] = 0.1f * t + 0.01f * c;
        }
    }

    // Run inference
    float logits[6];
    int predicted_class = esn_accel_infer(accel, input, logits);

    if (predicted_class < 0) {
        fprintf(stderr, "Inference failed\n");
        return -1;
    }

    printf("Predicted class: %d (%s)\n", predicted_class, class_names[predicted_class]);
    printf("Logits: [");
    for (int i = 0; i < 6; i++) {
        printf("%.6f%s", logits[i], i < 5 ? ", " : "");
    }
    printf("]\n\n");

    return 0;
}

// Benchmark performance
int benchmark(esn_accel_t* accel, int n_iterations) {
    printf("=== Performance Benchmark ===\n");
    printf("Iterations: %d\n", n_iterations);

    // Create test input
    float input[128][6];
    for (int t = 0; t < 128; t++) {
        for (int c = 0; c < 6; c++) {
            input[t][c] = 0.1f * t + 0.01f * c;
        }
    }

    // Warm-up
    float logits[6];
    esn_accel_infer(accel, input, logits);

    // Benchmark with detailed timing
    double total_transfer_in = 0, total_kernel = 0, total_transfer_out = 0;
    double total_time = 0;

    for (int i = 0; i < n_iterations; i++) {
        esn_perf_t perf;
        int result = esn_accel_infer_timed(accel, input, logits, &perf);

        if (result < 0) {
            fprintf(stderr, "Iteration %d failed\n", i);
            return -1;
        }

        total_transfer_in += perf.transfer_in_ms;
        total_kernel += perf.kernel_ms;
        total_transfer_out += perf.transfer_out_ms;
        total_time += perf.total_ms;
    }

    printf("\nResults (average over %d iterations):\n", n_iterations);
    printf("  Transfer in:  %.3f ms\n", total_transfer_in / n_iterations);
    printf("  Kernel exec:  %.3f ms\n", total_kernel / n_iterations);
    printf("  Transfer out: %.3f ms\n", total_transfer_out / n_iterations);
    printf("  Total:        %.3f ms\n", total_time / n_iterations);
    printf("  Throughput:   %.1f windows/s\n", 1000.0 * n_iterations / total_time);

    // Compute MACs
    int macs_per_window = 128 * (64 * 64 + 64 * 6) + 6 * 64;
    printf("  MACs/window:  %d (%.3f MMAC)\n", macs_per_window, macs_per_window / 1e6);
    printf("  Estimated MMAC/s: %.1f\n\n",
           (macs_per_window * 1000.0 * n_iterations / total_time) / 1e6);

    return 0;
}

// Test against golden vectors
int test_golden(esn_accel_t* accel, const char* golden_dir) {
    printf("=== Golden Vector Test ===\n");
    printf("Golden directory: %s\n", golden_dir);

    printf("TODO: Load golden vectors and compare results\n");
    printf("Until then: board/board_golden.py runs this check on the board (see board/README.md)\n\n");

    return -1;
}

int main(int argc, char** argv) {
    printf("ReFIT ESN FPGA Accelerator Test\n");
    printf("Platform: AMD Kria KR260\n\n");

    // Parse base address from command line or use default
    // TODO: Get actual address from Vivado address editor
    uint32_t base_addr = 0xA0000000;  // Placeholder address
    size_t reg_size = 0x10000;        // 64KB register region

    if (argc > 1) {
        base_addr = strtoul(argv[1], NULL, 0);
    }

    // Initialize accelerator
    esn_accel_t accel;
    printf("Initializing accelerator at 0x%08X...\n", base_addr);

    if (esn_accel_init(&accel, base_addr, reg_size) != 0) {
        fprintf(stderr, "Failed to initialize accelerator\n");
        fprintf(stderr, "Make sure:\n");
        fprintf(stderr, "  1. Bitstream is loaded\n");
        fprintf(stderr, "  2. Running with sudo or proper permissions\n");
        fprintf(stderr, "  3. Base address is correct (from Vivado)\n");
        return 1;
    }

    printf("Accelerator initialized successfully\n\n");

    int result = 0;

    // Run tests based on command-line arguments
    if (argc > 2 && strcmp(argv[2], "benchmark") == 0) {
        int n_iter = argc > 3 ? atoi(argv[3]) : 1000;
        result = benchmark(&accel, n_iter);
    } else if (argc > 2 && strcmp(argv[2], "golden") == 0) {
        const char* golden_dir = argc > 3 ? argv[3] : "../artifacts/esn/a1-64/golden";
        result = test_golden(&accel, golden_dir);
    } else {
        result = test_synthetic(&accel);
    }

    // Cleanup
    esn_accel_cleanup(&accel);

    if (result == 0) {
        printf("=== TEST PASSED ===\n");
    } else {
        printf("=== TEST FAILED ===\n");
    }

    return result;
}
