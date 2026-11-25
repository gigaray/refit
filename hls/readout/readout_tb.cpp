// Testbench for readout_kernel against artifacts/<model>/golden/.
//
// Usage: readout_tb [model_dir]   (default ../../artifacts/rnn)
// Reads golden/final_state.bin, golden/logits.bin, golden/classes.bin and
// W_out / b_out from weights.bin (spec section 4 layout).
//
// Float -> fixed conversions round to nearest and saturate (spec section 5:
// AP_RND, AP_SAT), the same rule python/fixedpoint.py and the export use.
//
// Pass criteria:
//   1. predicted class == golden class on every window;
//   2. kernel logits match a double-precision reference computed from the
//      same quantized inputs within N_H * 2^-22 (one accum_t LSB of
//      truncation per product). This checks the kernel, not quantization;
//   3. max |z_hw - z_ref| vs. the float golden logits <= 2e-2 (spec section 6
//      golden-set threshold for logits).
// Reported only: the smallest top-1/top-2 logit margin.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "readout_kernel.h"

static bool read_f32(const std::string &path, std::vector<float> &out, size_t n) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) { std::printf("ERROR: cannot open %s\n", path.c_str()); return false; }
    out.resize(n);
    size_t got = std::fread(out.data(), sizeof(float), n, f);
    std::fclose(f);
    if (got != n) { std::printf("ERROR: %s: read %zu of %zu values\n", path.c_str(), got, n); return false; }
    return true;
}

int main(int argc, char **argv) {
    std::string dir = (argc > 1) ? argv[1] : "../../artifacts/rnn";
    const int N = 64;  // golden windows (spec section 4)
    // weights.bin order: input [N_H][N_IN], recurrent [N_H][N_H], state bias [N_H],
    // readout [N_OUT][N_H], readout bias [N_OUT].
    const size_t off_wout = size_t(N_H) * N_IN + size_t(N_H) * N_H + N_H;
    const size_t n_weights = off_wout + size_t(N_OUT) * N_H + N_OUT;

    std::vector<float> xs, zs, wts, cls_f;
    if (!read_f32(dir + "/golden/final_state.bin", xs, size_t(N) * N_H)) return 1;
    if (!read_f32(dir + "/golden/logits.bin", zs, size_t(N) * N_OUT)) return 1;
    if (!read_f32(dir + "/weights.bin", wts, n_weights)) return 1;
    // classes.bin is int32; same size as float32, reinterpret below.
    if (!read_f32(dir + "/golden/classes.bin", cls_f, N)) return 1;
    std::vector<int> cls(N);
    for (int n = 0; n < N; n++) std::memcpy(&cls[n], &cls_f[n], sizeof(int));

    // Quantize weights per spec section 5 (round to nearest, saturate), after
    // checking the range fits (saturation would hide a type that is too narrow).
    typedef ap_fixed<readout_weight_t::width, readout_weight_t::iwidth, AP_RND, AP_SAT> weight_cvt_t;
    typedef ap_fixed<readout_bias_t::width, readout_bias_t::iwidth, AP_RND, AP_SAT> bias_cvt_t;
    typedef ap_fixed<state_t::width, state_t::iwidth, AP_RND, AP_SAT> state_cvt_t;
    static readout_weight_t W_out[N_OUT][N_H];
    static readout_bias_t b_out[N_OUT];
    const double w_lim = std::ldexp(1.0, readout_weight_t::iwidth - 1);  // exclusive range limit
    const double b_lim = std::ldexp(1.0, readout_bias_t::iwidth - 1);
    float w_absmax = 0.0f, b_absmax = 0.0f;
    for (int i = 0; i < N_OUT; i++) {
        for (int j = 0; j < N_H; j++) {
            float w = wts[off_wout + size_t(i) * N_H + j];
            w_absmax = std::fmax(w_absmax, std::fabs(w));
            W_out[i][j] = weight_cvt_t(w);
        }
        float b = wts[off_wout + size_t(N_OUT) * N_H + i];
        b_absmax = std::fmax(b_absmax, std::fabs(b));
        b_out[i] = bias_cvt_t(b);
    }
    if (w_absmax >= w_lim || b_absmax >= b_lim) {
        std::printf("ERROR: max |W_out| = %g, |b_out| = %g do not fit ap_fixed<%d,%d> / ap_fixed<%d,%d>\n",
                    w_absmax, b_absmax, readout_weight_t::width, readout_weight_t::iwidth,
                    readout_bias_t::width, readout_bias_t::iwidth);
        return 1;
    }

    const double tol_kernel = N_H * std::ldexp(1.0, -22);
    const double tol_float = 2e-2;  // spec section 6, golden-set logits
    int class_match = 0, class_match_ref = 0;
    double err_kernel = 0.0, err_float = 0.0, min_margin = 1e30;

    for (int n = 0; n < N; n++) {
        state_t x[N_H];
        for (int j = 0; j < N_H; j++) x[j] = state_cvt_t(xs[size_t(n) * N_H + j]);

        logit_t z_hw[N_OUT];
        class_t c_hw = readout_kernel(x, z_hw, W_out, b_out);

        double z_fx[N_OUT];  // double reference on quantized inputs
        for (int i = 0; i < N_OUT; i++) {
            double acc = b_out[i].to_double();
            for (int j = 0; j < N_H; j++) acc += W_out[i][j].to_double() * x[j].to_double();
            z_fx[i] = acc;
        }

        int c_ref = 0;
        double top1 = -1e30, top2 = -1e30;
        for (int i = 0; i < N_OUT; i++) {
            double hw = z_hw[i].to_double();
            double gold = zs[size_t(n) * N_OUT + i];
            err_kernel = std::fmax(err_kernel, std::fabs(hw - z_fx[i]));
            err_float = std::fmax(err_float, std::fabs(hw - gold));
            if (gold > zs[size_t(n) * N_OUT + c_ref]) c_ref = i;
            if (hw > top1) { top2 = top1; top1 = hw; } else if (hw > top2) { top2 = hw; }
        }
        min_margin = std::fmin(min_margin, top1 - top2);
        if (int(c_hw) == cls[n]) class_match++;
        if (c_ref == cls[n]) class_match_ref++;
        if (int(c_hw) != cls[n])
            std::printf("MISMATCH window %d: hw class %d, golden class %d\n", n, int(c_hw), cls[n]);
    }

    std::printf("model dir            : %s\n", dir.c_str());
    std::printf("READOUT_VARIANT      : %d\n", READOUT_VARIANT);
    std::printf("class agreement      : %d / %d\n", class_match, N);
    std::printf("golden argmax check  : %d / %d (classes.bin vs argmax(logits.bin))\n", class_match_ref, N);
    std::printf("max |z_hw - z_fxref| : %.3e (limit %.3e, kernel vs. double on quantized inputs)\n",
                err_kernel, tol_kernel);
    std::printf("max |z_hw - z_ref|   : %.3e (limit %.0e, vs. float golden logits, spec section 6)\n",
                err_float, tol_float);
    std::printf("min top1-top2 margin : %.4f (hw logits)\n", min_margin);

    bool pass = (class_match == N) && (err_kernel <= tol_kernel) && (err_float <= tol_float);
    std::printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
