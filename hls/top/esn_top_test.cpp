// Test bench for ESN top-level accelerator
// Tests against golden vectors when available

#include "esn_top.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Test with simple pattern (no golden vectors)
int test_simple() {
    printf("=== ESN Top-Level Simple Test ===\n");

    // Allocate input window
    input_t input_window[T * N_IN];
    for (int t = 0; t < T; t++) {
        for (int c = 0; c < N_IN; c++) {
            input_window[t * N_IN + c] = input_t(0.1f * t + 0.01f * c);
        }
    }

    // Outputs
    class_t predicted_class;
    logit_t logits[N_OUT];

    // Control/status
    ap_uint<32> control = CTRL_START;
    ap_uint<32> status = 0;

    // Run accelerator
    esn_accelerator(input_window, &predicted_class, logits, &control, &status);

    // Check status
    if (status & STATUS_DONE) {
        printf("Accelerator completed successfully\n");
    } else {
        printf("ERROR: Accelerator did not complete\n");
        return -1;
    }

    printf("Predicted class: %d\n", predicted_class.to_int());
    printf("Logits: [");
    for (int i = 0; i < N_OUT; i++) {
        printf("%.6f%s", logits[i].to_float(), i < N_OUT - 1 ? ", " : "");
    }
    printf("]\n");

    // Test reset
    control = CTRL_RESET;
    esn_accelerator(input_window, &predicted_class, logits, &control, &status);

    if (status & STATUS_IDLE) {
        printf("Reset successful\n");
    }

    printf("Test PASSED\n\n");
    return 0;
}

// Test against golden vectors (when available)
int test_golden() {
    printf("=== ESN Top-Level Golden Vector Test ===\n");

    printf("Golden vectors not yet available\n");
    printf("Waiting for artifacts/esn/golden/ to be generated\n");
    printf("This test will validate:\n");
    printf("  - State after step 1 matches golden\n");
    printf("  - Final state matches golden\n");
    printf("  - Logits match golden (within tolerance)\n");
    printf("  - Predicted class matches golden\n");

    return -1;
}

int main(int argc, char** argv) {
    printf("ReFIT HLS Top-Level Testbench\n");
    printf("Model: ESN (N_in=%d, N_h=%d, N_out=%d, T=%d)\n\n", N_IN, N_H, N_OUT, T);

    int result = 0;

    // Simple test (always runs)
    result |= test_simple();

    // Golden vector test (when --golden flag is passed)
    if (argc > 1 && strcmp(argv[1], "--golden") == 0) {
        result |= test_golden();
    } else {
        printf("Skipping golden vector test (pass --golden to enable)\n");
        printf("Run: ./esn_top_test --golden\n\n");
    }

    if (result == 0) {
        printf("=== ALL TESTS PASSED ===\n");
    } else {
        printf("=== TESTS FAILED ===\n");
    }

    return result;
}
