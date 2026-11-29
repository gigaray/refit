// Test program for RC-ARM implementation
// golden <model_dir> [classes_out]: check against <model_dir>/golden/ (artifacts/<model> = 64 windows,
//   build/testset/<model> = all 2,947 test windows, python/export_testset.py); classes_out = int32 predicted classes
// benchmark <model_dir> [n]: per-window latency

#include "esn_arm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <stdint.h>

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

// ============================================================================
// Model loading helpers
// ============================================================================

// Read a whole binary file into buf (malloc'd). Returns the size in bytes, or -1.
static long read_file(const char* path, void** buf) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open %s\n", path);
        return -1;
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    *buf = malloc(n > 0 ? n : 1);
    if (!*buf || fread(*buf, 1, n, f) != (size_t)n) {
        fclose(f);
        free(*buf);
        *buf = NULL;
        fprintf(stderr, "Failed to read %s\n", path);
        return -1;
    }
    fclose(f);
    return n;
}

// Load a model dir (artifacts/<model>/): weights.bin + the leak rate from golden/manifest.json
static int load_model(esn_weights_t* weights, const char* model_dir) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/weights.bin", model_dir);
    if (load_weights_binary(weights, path) != 0) return -1;
    snprintf(path, sizeof(path), "%s/golden/manifest.json", model_dir);
    if (load_leak_from_manifest(weights, path) != 0) return -1;
    return 0;
}

// Golden windows of a model dir: inputs [N][T][N_IN] (already normalized, spec section 4)
typedef struct {
    int n;
    float* inputs;
    float* logits;       // [N][N_OUT]
    int32_t* classes;    // [N]
    float* final_state;  // [N][N_H]
} golden_t;

static void free_golden(golden_t* g) {
    free(g->inputs); free(g->logits); free(g->classes); free(g->final_state);
    memset(g, 0, sizeof(*g));
}

static int load_golden(golden_t* g, const char* model_dir) {
    memset(g, 0, sizeof(*g));
    char path[1024];
    long sizes[4];
    void** bufs[4] = {(void**)&g->inputs, (void**)&g->logits, (void**)&g->classes, (void**)&g->final_state};
    const char* names[4] = {"inputs.bin", "logits.bin", "classes.bin", "final_state.bin"};
    for (int k = 0; k < 4; k++) {
        snprintf(path, sizeof(path), "%s/golden/%s", model_dir, names[k]);
        sizes[k] = read_file(path, bufs[k]);
        if (sizes[k] < 0) { free_golden(g); return -1; }
    }
    g->n = (int)(sizes[2] / sizeof(int32_t));
    if (g->n <= 0 || sizes[0] != (long)(g->n * T * N_IN * sizeof(float)) ||
        sizes[1] != (long)(g->n * N_OUT * sizeof(float)) || sizes[3] != (long)(g->n * N_H * sizeof(float))) {
        fprintf(stderr, "Golden file sizes don't match (%d windows)\n", g->n);
        free_golden(g);
        return -1;
    }
    return 0;
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

static int cmp_double(const void* a, const void* b) {
    double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

// ============================================================================
// Golden vector test: model_dir = artifacts/<model>, e.g. ../artifacts/esn/a1-64 or ../artifacts/rnn
// ============================================================================

// Float32 here vs. the float64 Python reference (golden/logits.bin): same check as the RNN's
// NumPy-vs-PyTorch parity on the golden windows. Every class must match and max |dz| <= 1e-4 on the
// first 64 windows (the golden set); on more windows the max |dz| is only reported (parity rule, spec section 6).
#define GOLDEN_MAX_DZ 1e-4
#define GOLDEN_N 64

int test_golden(const char* model_dir, const char* classes_out) {
    printf("=== RC-ARM Golden Vector Test ===\n");
    printf("Model directory: %s\n", model_dir);

    esn_weights_t weights;
    golden_t g;
    if (load_model(&weights, model_dir) != 0 || load_golden(&g, model_dir) != 0) {
        return -1;
    }
    printf("Leak rate a = %g%s\n", weights.leak, weights.leak == 1.0f ? " (non-leaky)" : "");

    // Optional true classes (build/testset/<model>/golden/labels.bin) -> accuracy
    char path[1024];
    snprintf(path, sizeof(path), "%s/golden/labels.bin", model_dir);
    int32_t* labels = NULL;
    FILE* lf = fopen(path, "rb");
    if (lf) {
        fclose(lf);
        void* buf = NULL;
        if (read_file(path, &buf) != (long)(g.n * sizeof(int32_t))) {
            fprintf(stderr, "%s does not have %d labels\n", path, g.n);
            free(buf); free_golden(&g);
            return -1;
        }
        labels = (int32_t*)buf;
    }
    int32_t* pred = (int32_t*)malloc(sizeof(int32_t) * g.n);
    if (!pred) { free(labels); free_golden(&g); return -1; }

    int agree = 0, correct = 0;
    double max_dz = 0.0, max_dz_golden = 0.0, max_dx = 0.0;
    for (int n = 0; n < g.n; n++) {
        esn_state_t state;
        float logits[N_OUT];
        const float (*X)[N_IN] = (const float (*)[N_IN])(g.inputs + (size_t)n * T * N_IN);
        int c = esn_infer_window(X, &weights, &state, logits);
        pred[n] = c;
        agree += (c == g.classes[n]);
        if (labels) correct += (c == labels[n]);
        for (int k = 0; k < N_OUT; k++) {
            double d = fabs((double)logits[k] - g.logits[n * N_OUT + k]);
            if (d > max_dz) max_dz = d;
            if (n < GOLDEN_N && d > max_dz_golden) max_dz_golden = d;
        }
        for (int h = 0; h < N_H; h++) {
            double d = fabs((double)state.x[h] - g.final_state[n * N_H + h]);
            if (d > max_dx) max_dx = d;
        }
    }
    int n_windows = g.n;
    free_golden(&g);

    int pass = (agree == n_windows) && (max_dz_golden <= GOLDEN_MAX_DZ);
    printf("Windows: %d\n", n_windows);
    printf("Class agreement: %d / %d\n", agree, n_windows);
    if (n_windows > GOLDEN_N) {
        printf("Max |z - z_ref|, first %d windows: %.3e (limit %.0e)\n", GOLDEN_N, max_dz_golden, GOLDEN_MAX_DZ);
        printf("Max |z - z_ref|, all %d windows: %.3e (reported only)\n", n_windows, max_dz);
    } else {
        printf("Max |z - z_ref|: %.3e (limit %.0e)\n", max_dz, GOLDEN_MAX_DZ);
    }
    printf("Max |x[T] - x_ref[T]|: %.3e\n", max_dx);
    if (labels) {
        printf("Accuracy vs labels.bin: %d / %d = %.4f\n", correct, n_windows, (double)correct / n_windows);
    }
    free(labels);
    if (classes_out) {
        FILE* f = fopen(classes_out, "wb");
        if (!f || fwrite(pred, sizeof(int32_t), n_windows, f) != (size_t)n_windows) {
            fprintf(stderr, "Failed to write %s\n", classes_out);
            if (f) fclose(f);
            free(pred);
            return -1;
        }
        fclose(f);
        printf("Predicted classes (int32) written to %s\n", classes_out);
    }
    free(pred);
    printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

// ============================================================================
// Benchmark: per-window latency on a real model, cycling through its golden windows
// ============================================================================

int benchmark(const char* model_dir, int n_iterations) {
    printf("=== RC-ARM Performance Benchmark ===\n");
    printf("Model directory: %s\n", model_dir);

    esn_weights_t weights;
    golden_t g;
    if (load_model(&weights, model_dir) != 0 || load_golden(&g, model_dir) != 0) {
        return -1;
    }
    printf("Leak rate a = %g; %d windows, %d timed runs (1 thread, batch 1)\n", weights.leak, g.n, n_iterations);

    esn_state_t state;
    float logits[N_OUT];
    volatile int sink = 0;

    // Warm-up: one pass over the golden windows
    for (int n = 0; n < g.n; n++) {
        sink += esn_infer_window((const float (*)[N_IN])(g.inputs + (size_t)n * T * N_IN), &weights, &state, logits);
    }

    // Time each window separately; report median and spread
    double* t_us = (double*)malloc(sizeof(double) * (n_iterations > 0 ? n_iterations : 1));
    if (!t_us) { free_golden(&g); return -1; }
    double t_start = now_us();
    for (int i = 0; i < n_iterations; i++) {
        const float (*X)[N_IN] = (const float (*)[N_IN])(g.inputs + (size_t)(i % g.n) * T * N_IN);
        double t0 = now_us();
        sink += esn_infer_window(X, &weights, &state, logits);
        t_us[i] = now_us() - t0;
    }
    double elapsed_s = (now_us() - t_start) * 1e-6;
    free_golden(&g);
    (void)sink;

    qsort(t_us, n_iterations, sizeof(double), cmp_double);
    #define Q(p) t_us[(int)((p) * (n_iterations - 1))]
    printf("Per-window latency: median %.1f us (p25 %.1f, p75 %.1f, p5 %.1f, p95 %.1f)\n",
           Q(0.5), Q(0.25), Q(0.75), Q(0.05), Q(0.95));
    #undef Q
    printf("Throughput: %.1f windows/s\n", n_iterations / elapsed_s);
    free(t_us);

    // MACs per window (spec section 2; the leak blend adds 64 multiply-adds per step for a < 1)
    int macs_per_step = N_H * N_H + N_H * N_IN;
    int total_macs = macs_per_step * T + N_OUT * N_H;
    printf("MACs per window: %d (%.3f MMAC)\n\n", total_macs, total_macs / 1e6);
    return 0;
}

int main(int argc, char** argv) {
    printf("ReFIT RC-ARM Test Program\n");
    printf("Model: ESN (N_in=%d, N_h=%d, N_out=%d, T=%d)\n\n", N_IN, N_H, N_OUT, T);

    // Usage: golden [model_dir] [classes_out]  |  benchmark [model_dir] [n_runs]
    // model_dir = artifacts/<model> (weights.bin + golden/), default the headline ESN
    const char* default_model = "../artifacts/esn/a1-64";

    if (argc > 1 && strcmp(argv[1], "golden") == 0) {
        const char* model_dir = argc > 2 ? argv[2] : default_model;
        const char* classes_out = argc > 3 ? argv[3] : NULL;
        return test_golden(model_dir, classes_out);
    }

    if (argc > 1 && strcmp(argv[1], "benchmark") == 0) {
        const char* model_dir = argc > 2 ? argv[2] : default_model;
        int n_iter = argc > 3 ? atoi(argv[3]) : 1000;
        return benchmark(model_dir, n_iter) == 0 ? 0 : 1;
    }

    // Default: placeholder test
    return test_placeholder();
}
