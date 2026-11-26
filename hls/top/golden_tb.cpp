// End-to-end golden testbench for the top IP (plan task 3.6; spec sections 4-6).
//
// Usage: golden_tb <model_dir> [n_windows]   e.g. E:/Projects/refit/artifacts/rnn (all 64 windows by default)
// The design must be compiled with -I<model_dir> so esn_top.cpp picks up that model's weights_fixed.h.
//
// Reads <model_dir>/golden/ (float reference, python/metrics.py) and <model_dir>/golden/fixed/
// (bit-accurate reference, python/fixedpoint.py HW_CONFIG, int32 LSB counts) and checks, on every
// golden window:
//   0. weights_fixed.h == weights.bin rounded with AP_RND/AP_SAT (header belongs to this model dir)
//   1. host input conversion (lrintf = AP_RND_CONV, saturate) == inputs_q            bit-exact
//   2. reservoir_kernel, one step from x = 0 == state_step1_q                        bit-exact
//   3. reservoir_kernel, T steps == final_state_q                                     bit-exact
//   4. esn_accelerator (full IP: T steps + readout_kernel) logits == logits_q,
//      class == classes_q (start/done is the ap_ctrl_hs handshake, checked by C/RTL co-sim)  bit-exact
//   5. spec section 6 vs. float golden: max |dx[T]| <= 1e-2, max |dz| <= 2e-2,
//      class agreement >= 99%
// RNN weights work here because the RNN update is the dense ESN update (same equation).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "esn_top.h"
#include "weights_fixed.h"  // the same ROM contents the IP is compiled with

template <typename V>
static bool read_raw(const std::string &path, std::vector<V> &out, size_t n) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) { std::printf("ERROR: cannot open %s\n", path.c_str()); return false; }
    out.resize(n);
    size_t got = std::fread(out.data(), sizeof(V), n, f);
    std::fclose(f);
    if (got != n) { std::printf("ERROR: %s: read %zu of %zu values\n", path.c_str(), got, n); return false; }
    return true;
}

// True if the ap_fixed value v equals q * 2^-F (F = its fraction bits). Exact: |q| < 2^32 fits a double.
template <typename F>
static bool same(const F &v, int32_t q) {
    return v.to_double() == std::ldexp(double(q), -(F::width - F::iwidth));
}

struct Count {
    const char *name;
    long bad = 0, total = 0;
    explicit Count(const char *n) : name(n) {}
    void add(bool ok) { total++; if (!ok) bad++; }
    void print() const { std::printf("  %-40s %s (%ld / %ld differ)\n", name, bad ? "FAIL" : "ok  ", bad, total); }
};

int main(int argc, char **argv) {
    if (argc < 2) { std::printf("usage: golden_tb <model_dir> [n_windows]\n"); return 2; }
    const std::string dir = argv[1], gd = dir + "/golden/", fd = dir + "/golden/fixed/";
    // Golden files hold 64 windows (spec section 4); an optional 2nd arg checks only the first n
    // (C/RTL co-sim costs ~28k simulated cycles per window).
    int N = 64;
    if (argc > 2 && std::atoi(argv[2]) > 0 && std::atoi(argv[2]) < 64) N = std::atoi(argv[2]);

    std::vector<float> u_f, x1_f, xT_f, z_f, wts;
    std::vector<int32_t> cls, u_q, x1_q, xT_q, z_q, cls_q;
    const size_t nw = size_t(N_H) * N_IN + size_t(N_H) * N_H + N_H + size_t(N_OUT) * N_H + N_OUT;
    bool ok = read_raw(gd + "inputs.bin", u_f, size_t(N) * T * N_IN) &&
              read_raw(gd + "state_step1.bin", x1_f, size_t(N) * N_H) &&
              read_raw(gd + "final_state.bin", xT_f, size_t(N) * N_H) &&
              read_raw(gd + "logits.bin", z_f, size_t(N) * N_OUT) &&
              read_raw(gd + "classes.bin", cls, N) &&
              read_raw(fd + "inputs_q.bin", u_q, size_t(N) * T * N_IN) &&
              read_raw(fd + "state_step1_q.bin", x1_q, size_t(N) * N_H) &&
              read_raw(fd + "final_state_q.bin", xT_q, size_t(N) * N_H) &&
              read_raw(fd + "logits_q.bin", z_q, size_t(N) * N_OUT) &&
              read_raw(fd + "classes_q.bin", cls_q, N) &&
              read_raw(dir + "/weights.bin", wts, nw);
    if (!ok) return 1;

    // 0. The compiled-in header must be this model's weights, rounded per spec section 5.
    typedef ap_fixed<weight_t::width, weight_t::iwidth, AP_RND, AP_SAT> weight_cvt_t;
    typedef ap_fixed<bias_t::width, bias_t::iwidth, AP_RND, AP_SAT> bias_cvt_t;
    typedef ap_fixed<readout_weight_t::width, readout_weight_t::iwidth, AP_RND, AP_SAT> readout_weight_cvt_t;
    typedef ap_fixed<readout_bias_t::width, readout_bias_t::iwidth, AP_RND, AP_SAT> readout_bias_cvt_t;
    Count c_w("0. weights_fixed.h vs weights.bin");
    {
        size_t k = 0;
        for (int i = 0; i < N_H; i++) for (int j = 0; j < N_IN; j++) c_w.add(refit_W_in[i][j] == weight_t(weight_cvt_t(wts[k++])));
        for (int i = 0; i < N_H; i++) for (int j = 0; j < N_H; j++) c_w.add(refit_W_res[i][j] == weight_t(weight_cvt_t(wts[k++])));
        for (int i = 0; i < N_H; i++) c_w.add(refit_b_res[i] == bias_t(bias_cvt_t(wts[k++])));
        for (int i = 0; i < N_OUT; i++) for (int j = 0; j < N_H; j++) c_w.add(refit_W_out[i][j] == readout_weight_t(readout_weight_cvt_t(wts[k++])));
        for (int i = 0; i < N_OUT; i++) c_w.add(refit_b_out[i] == readout_bias_t(readout_bias_cvt_t(wts[k++])));
    }

    typedef ap_fixed<input_t::width, input_t::iwidth, AP_RND_CONV, AP_SAT> input_cvt_t;  // host lrintf + clamp
    Count c_u("1. input conversion vs inputs_q"), c_x1("2. reservoir step 1 vs state_step1_q"),
          c_xT("3. reservoir T steps vs final_state_q"), c_z("4. IP logits vs logits_q"),
          c_c("4. IP class vs classes_q");
    double dx1 = 0, dxT = 0, dz = 0;
    int agree = 0;

    for (int n = 0; n < N; n++) {
        static input_t win[T * N_IN];
        for (int k = 0; k < T * N_IN; k++) {
            win[k] = input_cvt_t(u_f[size_t(n) * T * N_IN + k]);
            c_u.add(same(win[k], u_q[size_t(n) * T * N_IN + k]));
        }

        // 2-3. The reservoir kernel alone, step by step.
        state_t x[N_H];
        for (int j = 0; j < N_H; j++) x[j] = 0;
        for (int t = 0; t < T; t++) {
            input_t u[N_IN];
            for (int c = 0; c < N_IN; c++) u[c] = win[t * N_IN + c];
            reservoir_kernel(u, x, refit_W_in, refit_W_res, refit_b_res);
            if (t == 0) {
                for (int j = 0; j < N_H; j++) {
                    c_x1.add(same(x[j], x1_q[size_t(n) * N_H + j]));
                    dx1 = std::fmax(dx1, std::fabs(x[j].to_double() - x1_f[size_t(n) * N_H + j]));
                }
            }
        }
        for (int j = 0; j < N_H; j++) {
            c_xT.add(same(x[j], xT_q[size_t(n) * N_H + j]));
            dxT = std::fmax(dxT, std::fabs(x[j].to_double() - xT_f[size_t(n) * N_H + j]));
        }

        // 4. The whole IP, the way the host drives it.
        class_t c_hw = 0;
        logit_t z[N_OUT];
        esn_accelerator(win, z, &c_hw);
        for (int i = 0; i < N_OUT; i++) {
            c_z.add(same(z[i], z_q[size_t(n) * N_OUT + i]));
            dz = std::fmax(dz, std::fabs(z[i].to_double() - z_f[size_t(n) * N_OUT + i]));
        }
        c_c.add(int(c_hw) == cls_q[n]);
        if (int(c_hw) == cls[n]) agree++;
    }

    std::printf("model dir: %s (%d golden windows)\n", dir.c_str(), N);
#ifdef REFIT_LEAK_SHIFT
    std::printf("leak rate: 2^-%d (from weights_fixed.h)%s\n", REFIT_LEAK_SHIFT,
                REFIT_LEAK_SHIFT ? "; reservoir_kernel must apply x += AP_RND((y - x) >> shift)" : ", non-leaky");
#endif
    std::printf("bit-exact vs python/fixedpoint.py (golden/fixed/):\n");
    for (const Count *c : {&c_w, &c_u, &c_x1, &c_xT, &c_z, &c_c}) c->print();
    const double lim_x = 1e-2, lim_z = 2e-2;
    const bool ok_x = dxT <= lim_x, ok_z = dz <= lim_z, ok_c = agree >= 0.99 * N;
    std::printf("spec section 6 vs. float golden:\n");
    std::printf("  max |dx| after step 1            %.3e (reported)\n", dx1);
    std::printf("  max |dx| after T steps           %.3e (limit %.0e) %s\n", dxT, lim_x, ok_x ? "ok" : "FAIL");
    std::printf("  max |dz|                         %.3e (limit %.0e) %s\n", dz, lim_z, ok_z ? "ok" : "FAIL");
    std::printf("  class agreement                  %d / %d (>= 99%%) %s\n", agree, N, ok_c ? "ok" : "FAIL");

    bool pass = ok_x && ok_z && ok_c;
    for (const Count *c : {&c_w, &c_u, &c_x1, &c_xT, &c_z, &c_c}) pass = pass && c->bad == 0;
    std::printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
