// ReFIT readout kernel (spec/model_spec.md section 3).
// z = W_out . x[T] + b_out, class = argmax(z), lower index wins ties.
// Signature matches the declaration in hls/top/esn_top.h.

#ifndef REFIT_READOUT_KERNEL_H
#define REFIT_READOUT_KERNEL_H

#include "../common/refit_common.h"

// Pragma variant, chosen at compile time (see README.md and
// results/reports/readout/summary.md):
//   0: MAC loop pipelined II=1, one multiply per cycle, no partitioning
//   1: MAC loop unrolled x8, x_final / W_out cyclic-partitioned by 8
//   2: row loop pipelined II=1, MAC loop fully unrolled, full partitioning
#ifndef READOUT_VARIANT
#define READOUT_VARIANT 1
#endif

class_t readout_kernel(
    const state_t x_final[N_H],
    logit_t logits[N_OUT],
    const readout_weight_t W_out[N_OUT][N_H],
    const readout_bias_t b_out[N_OUT]
);

#endif // REFIT_READOUT_KERNEL_H
