// ReFIT Host Driver for ESN FPGA Accelerator
// PS-PL communication interface for KR260

#ifndef ESN_ACCEL_H
#define ESN_ACCEL_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Hardware interface definitions
// ============================================================================

// Accelerator register offsets (from HLS-generated xesn_accelerator_hw.h)
// s_axilite control bundle with ap_ctrl_hs protocol
#define ESN_REG_AP_CTRL           0x00  // Control register (bit 0: start, bit 1: done, bit 2: idle, bit 3: ready)
#define ESN_REG_GIE               0x04  // Global interrupt enable
#define ESN_REG_IER               0x08  // Interrupt enable register
#define ESN_REG_ISR               0x0C  // Interrupt status register
#define ESN_REG_INPUT_WINDOW      0x10  // input_window base address (64-bit, so 0x10-0x17)
#define ESN_REG_LOGITS            0x1C  // logits base address (64-bit, so 0x1C-0x23)
#define ESN_REG_PREDICTED_CLASS   0x28  // predicted_class output (read after done)

// Control bits for AP_CTRL register
#define AP_CTRL_START  0x01
#define AP_CTRL_DONE   0x02
#define AP_CTRL_IDLE   0x04
#define AP_CTRL_READY  0x08

// Memory sizes
#define INPUT_SIZE  (128 * 6)   // T × N_IN
#define OUTPUT_SIZE 6           // N_OUT

// ============================================================================
// Accelerator handle
// ============================================================================

typedef struct {
    void* reg_base;        // Memory-mapped register base address
    void* input_buf;       // DMA input buffer (or direct memory)
    void* output_buf;      // DMA output buffer
    uint32_t input_phys;   // Physical address of input buffer
    uint32_t output_phys;  // Physical address of output buffer
    int fd_mem;            // /dev/mem file descriptor
    int fd_uio;            // UIO device file descriptor (if using UIO)
    size_t reg_size;       // Size of register region
} esn_accel_t;

// ============================================================================
// Initialization and cleanup
// ============================================================================

// Initialize accelerator: map registers and allocate DMA buffers
// base_addr: Physical address of accelerator (from Vivado address editor)
// Returns 0 on success, -1 on error
int esn_accel_init(esn_accel_t* accel, uint32_t base_addr, size_t reg_size);

// Clean up and unmap resources
void esn_accel_cleanup(esn_accel_t* accel);

// ============================================================================
// Inference operations
// ============================================================================

// Run inference on one window
// input: Normalized window data [T][N_IN] in float32
// Returns predicted class (0-5), or -1 on error
int esn_accel_infer(esn_accel_t* accel, const float input[128][6],
                    float logits[6]);

// Reset accelerator state
int esn_accel_reset(esn_accel_t* accel);

// ============================================================================
// Low-level register access
// ============================================================================

// Write 32-bit register
void esn_accel_write_reg(esn_accel_t* accel, uint32_t offset, uint32_t value);

// Read 32-bit register
uint32_t esn_accel_read_reg(esn_accel_t* accel, uint32_t offset);

// Wait for accelerator to complete (poll STATUS_DONE)
int esn_accel_wait_done(esn_accel_t* accel, uint32_t timeout_us);

// ============================================================================
// Benchmarking
// ============================================================================

typedef struct {
    double transfer_in_ms;   // Input transfer time
    double kernel_ms;        // Accelerator execution time
    double transfer_out_ms;  // Output transfer time
    double total_ms;         // End-to-end time
    int predicted_class;     // Result
} esn_perf_t;

// Run inference with detailed timing
int esn_accel_infer_timed(esn_accel_t* accel, const float input[128][6],
                          float logits[6], esn_perf_t* perf);

#ifdef __cplusplus
}
#endif

#endif // ESN_ACCEL_H
