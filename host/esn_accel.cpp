// ReFIT Host Driver Implementation

#include "esn_accel.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <errno.h>
#include <math.h>

// ============================================================================
// Helper functions
// ============================================================================

static double get_time_ms() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1000.0 + tv.tv_usec / 1000.0;
}

// Convert float32 to 16-bit fixed-point (ap_fixed<16,5> for inputs)
// Spec section 5: float -> fixed conversions round to nearest and saturate.
// lrintf uses the default round-half-to-even mode, i.e. ap_fixed<16,5,AP_RND_CONV,AP_SAT>,
// which is what python/fixedpoint.py models. A plain C cast truncates toward zero and
// wraps on overflow, which nearly doubles the mean state error.
static uint16_t float_to_fixed16_5(float value) {
    // ap_fixed<16,5>: 1 sign + 4 integer + 11 fractional bits
    long q = lrintf(value * (float)(1 << 11));  // exact scaling by a power of two
    if (q > 32767) q = 32767;
    if (q < -32768) q = -32768;
    return (uint16_t)(int16_t)q;
}

// Convert 16-bit fixed-point (ap_fixed<32,10>) to float32 for logits
static float fixed32_10_to_float(uint32_t value) {
    // ap_fixed<32,10>: 1 sign + 9 integer + 22 fractional bits
    int32_t fixed = (int32_t)value;
    return (float)fixed / (float)(1 << 22);
}

// ============================================================================
// Initialization and cleanup
// ============================================================================

int esn_accel_init(esn_accel_t* accel, uint32_t base_addr, size_t reg_size) {
    if (!accel) return -1;

    memset(accel, 0, sizeof(*accel));
    accel->reg_size = reg_size;

    // Open /dev/mem for direct memory access
    accel->fd_mem = open("/dev/mem", O_RDWR | O_SYNC);
    if (accel->fd_mem < 0) {
        perror("Failed to open /dev/mem");
        fprintf(stderr, "Try running with sudo or configuring UIO\n");
        return -1;
    }

    // Map accelerator registers
    accel->reg_base = mmap(NULL, reg_size, PROT_READ | PROT_WRITE,
                           MAP_SHARED, accel->fd_mem, base_addr);
    if (accel->reg_base == MAP_FAILED) {
        perror("Failed to mmap registers");
        close(accel->fd_mem);
        return -1;
    }

    printf("Mapped accelerator registers at 0x%08X\n", base_addr);

    // Allocate physically contiguous buffers for DMA
    // Option 1: Use CMA (Contiguous Memory Allocator) via reserved memory
    // Option 2: Use fixed addresses from device tree
    // For now, allocate normal memory and assume cache-coherent AXI

    accel->input_buf = malloc(INPUT_SIZE * sizeof(uint16_t));
    accel->output_buf = malloc(OUTPUT_SIZE * sizeof(uint32_t));

    if (!accel->input_buf || !accel->output_buf) {
        fprintf(stderr, "Failed to allocate buffers\n");
        esn_accel_cleanup(accel);
        return -1;
    }

    // In production, these would be physical addresses from CMA or reserved memory
    // For now, placeholder (will need proper DMA buffer management)
    accel->input_phys = 0;   // TODO: Get physical address
    accel->output_phys = 0;  // TODO: Get physical address

    // Reset accelerator
    esn_accel_write_reg(accel, ESN_REG_CONTROL, CTRL_RESET);
    usleep(1000);

    return 0;
}

void esn_accel_cleanup(esn_accel_t* accel) {
    if (!accel) return;

    if (accel->input_buf) {
        free(accel->input_buf);
        accel->input_buf = NULL;
    }

    if (accel->output_buf) {
        free(accel->output_buf);
        accel->output_buf = NULL;
    }

    if (accel->reg_base && accel->reg_base != MAP_FAILED) {
        munmap(accel->reg_base, accel->reg_size);
        accel->reg_base = NULL;
    }

    if (accel->fd_mem >= 0) {
        close(accel->fd_mem);
        accel->fd_mem = -1;
    }

    if (accel->fd_uio >= 0) {
        close(accel->fd_uio);
        accel->fd_uio = -1;
    }
}

// ============================================================================
// Low-level register access
// ============================================================================

void esn_accel_write_reg(esn_accel_t* accel, uint32_t offset, uint32_t value) {
    if (!accel || !accel->reg_base) return;
    volatile uint32_t* reg = (volatile uint32_t*)((char*)accel->reg_base + offset);
    *reg = value;
}

uint32_t esn_accel_read_reg(esn_accel_t* accel, uint32_t offset) {
    if (!accel || !accel->reg_base) return 0;
    volatile uint32_t* reg = (volatile uint32_t*)((char*)accel->reg_base + offset);
    return *reg;
}

int esn_accel_wait_done(esn_accel_t* accel, uint32_t timeout_us) {
    uint32_t elapsed = 0;
    const uint32_t poll_interval = 10;  // us

    while (elapsed < timeout_us) {
        uint32_t ctrl = esn_accel_read_reg(accel, ESN_REG_AP_CTRL);
        if (ctrl & AP_CTRL_DONE) {
            return 0;  // Success
        }
        usleep(poll_interval);
        elapsed += poll_interval;
    }

    fprintf(stderr, "Timeout waiting for accelerator\n");
    return -1;
}

// ============================================================================
// Inference operations
// ============================================================================

int esn_accel_reset(esn_accel_t* accel) {
    // With ap_ctrl_hs, there's no explicit reset register
    // Reset is handled by power-on or reprogramming the bitstream
    // Just check if accelerator is idle/ready
    uint32_t ctrl = esn_accel_read_reg(accel, ESN_REG_AP_CTRL);
    if (ctrl & (AP_CTRL_IDLE | AP_CTRL_READY)) {
        return 0;
    }
    return -1;
}

int esn_accel_infer(esn_accel_t* accel, const float input[128][6], float logits[6]) {
    if (!accel || !input || !logits) return -1;

    // Convert float32 inputs to fixed-point
    uint16_t* input_fixed = (uint16_t*)accel->input_buf;
    for (int t = 0; t < 128; t++) {
        for (int c = 0; c < 6; c++) {
            input_fixed[t * 6 + c] = float_to_fixed16_5(input[t][c]);
        }
    }

    // Configure input/output buffer addresses (64-bit addresses)
    // Write lower 32 bits, then upper 32 bits
    if (accel->input_phys) {
        esn_accel_write_reg(accel, ESN_REG_INPUT_WINDOW, accel->input_phys & 0xFFFFFFFF);
        esn_accel_write_reg(accel, ESN_REG_INPUT_WINDOW + 4, (accel->input_phys >> 32) & 0xFFFFFFFF);
    }
    if (accel->output_phys) {
        esn_accel_write_reg(accel, ESN_REG_LOGITS, accel->output_phys & 0xFFFFFFFF);
        esn_accel_write_reg(accel, ESN_REG_LOGITS + 4, (accel->output_phys >> 32) & 0xFFFFFFFF);
    }

    // Start accelerator (write 1 to bit 0 of AP_CTRL)
    esn_accel_write_reg(accel, ESN_REG_AP_CTRL, AP_CTRL_START);

    // Wait for completion (10 second timeout)
    if (esn_accel_wait_done(accel, 10000000) != 0) {
        fprintf(stderr, "Accelerator timeout\n");
        return -1;
    }

    // Read predicted class
    int predicted_class = (int)esn_accel_read_reg(accel, ESN_REG_PREDICTED_CLASS);

    // Read logits (convert from fixed-point)
    uint32_t* output_fixed = (uint32_t*)accel->output_buf;
    for (int i = 0; i < 6; i++) {
        logits[i] = fixed32_10_to_float(output_fixed[i]);
    }

    // Clear done bit by writing 1 to it (auto-clear)
    uint32_t ctrl = esn_accel_read_reg(accel, ESN_REG_AP_CTRL);
    esn_accel_write_reg(accel, ESN_REG_AP_CTRL, ctrl & ~AP_CTRL_DONE);

    return predicted_class;
}
    for (int i = 0; i < 6; i++) {
        logits[i] = fixed32_10_to_float(output_fixed[i]);
    }

    return predicted_class;
}

int esn_accel_infer_timed(esn_accel_t* accel, const float input[128][6],
                          float logits[6], esn_perf_t* perf) {
    if (!perf) return esn_accel_infer(accel, input, logits);

    memset(perf, 0, sizeof(*perf));

    double t_start = get_time_ms();

    // Transfer input
    double t_xfer_in_start = get_time_ms();
    uint16_t* input_fixed = (uint16_t*)accel->input_buf;
    for (int t = 0; t < 128; t++) {
        for (int c = 0; c < 6; c++) {
            input_fixed[t * 6 + c] = float_to_fixed16_5(input[t][c]);
        }
    }
    perf->transfer_in_ms = get_time_ms() - t_xfer_in_start;

    // Configure and start
    if (accel->input_phys) {
        esn_accel_write_reg(accel, ESN_REG_INPUT_ADDR, accel->input_phys);
    }
    if (accel->output_phys) {
        esn_accel_write_reg(accel, ESN_REG_OUTPUT_ADDR, accel->output_phys);
    }

    double t_kernel_start = get_time_ms();
    esn_accel_write_reg(accel, ESN_REG_CONTROL, CTRL_START);

    // Wait for completion
    if (esn_accel_wait_done(accel, 10000000) != 0) {
        return -1;
    }
    perf->kernel_ms = get_time_ms() - t_kernel_start;

    // Transfer output
    double t_xfer_out_start = get_time_ms();
    int predicted_class = (int)esn_accel_read_reg(accel, ESN_REG_CLASS);
    uint32_t* output_fixed = (uint32_t*)accel->output_buf;
    for (int i = 0; i < 6; i++) {
        logits[i] = fixed32_10_to_float(output_fixed[i]);
    }
    perf->transfer_out_ms = get_time_ms() - t_xfer_out_start;

    perf->total_ms = get_time_ms() - t_start;
    perf->predicted_class = predicted_class;

    return predicted_class;
}
