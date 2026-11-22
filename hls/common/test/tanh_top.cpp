// Synthesis wrappers for the tanh check (plan task 3.1): one tanh instance, accum_t in, state_t out.
//   tanh_top      - tanh_lut() from refit_common.h (the design)
//   tanh_hls_top  - hls::tanh (CORDIC) for a resource comparison; Vitis only (-DWITH_HLS_TANH)

#include "../refit_common.h"

state_t tanh_top(accum_t x) {
    #pragma HLS INTERFACE mode=ap_ctrl_hs port=return
    #pragma HLS PIPELINE II=1
    return tanh_lut(x);
}

#ifdef WITH_HLS_TANH
#include <hls_math.h>
state_t tanh_hls_top(accum_t x) {
    #pragma HLS INTERFACE mode=ap_ctrl_hs port=return
    #pragma HLS PIPELINE II=1
    return state_t(hls::tanh(x));
}
#endif
