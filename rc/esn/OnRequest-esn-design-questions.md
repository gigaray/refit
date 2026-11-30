# ESN design questions: recommendations and decisions

64-neuron ESN for ReFIT. One question is asked at a time, and no code is written until all are answered.
Started 2026-11-23. Status: Q1–Q6 decided. Next: check whether Ronnie or Tamjid expect other decisions from the user.

## Already fixed (not open)

- **Spec (`spec/model_spec.md`, PR #2 accepted):**
  - 6 channels (`total_acc_xyz` + `body_gyro_xyz`). Fit / val / test = 6056 / 1296 / 2947 (val subjects 3, 5, 6, 15). Shared `artifacts/norm.json`, loaded with `data.load_splits()`.
  - Equation: `x[t] = tanh(W_res·x[t-1] + W_in·u[t] + b_res)`, with x[0] = 0, non-leaky. W_in, W_res and b_res are fixed.
  - Readout: `z = W_out·x[T] + b_out`, on the final state only, then argmax (ties go to the lower index).
  - Shapes: N_in 6, N_h 64, N_out 6, T 128. 390 trainable and 4,934 total parameters; 4,480 MACs per step.
  - Export: `export.export_model("esn", ...)` with `W_in, W_res, b_res, W_out, b_out`.
  - Fixed point: 16-bit types, `ap_fixed<16,2>` weights, `tanh_lut`. Tolerance as in spec §6.
- **Earlier chat:**
  - Readout trained by ridge regression on one-hot targets, with λ chosen on val.
  - The reservoir is generated once from a fixed seed and saved as an artifact.
  - The ridge solve stays on the host.
  - Results use the RNN's run-table format and are reported across machines.
  - The code goes in `rc/esn/esn.py`.

## Q1. Reservoir topology: DECIDED

- **Decision:** (a) dense random 64×64 for v1.0.
- **Why:** it fits the spec's [64][64] `W_res` export and the existing HLS/Arm path unchanged. It also has the RNN's 4,096 recurrent MACs per step, so the comparison isolates the training method.
- **Recorded for later (v1.1 candidates):**
  - (b) Sparse random. It needs a sparse kernel and a spec change to save MACs; stored dense, it saves nothing.
  - (c) Simple cycle reservoir (a ring with one shared weight). It is very cheap in hardware, but it needs a new kernel and a spec change. Try it first as a Python experiment.

## Q2. Spectral radius ρ and input scaling σ_in: DECIDED

- **Decision:** choose both on validation with a small grid.
  - ρ ∈ {0.5, 0.7, 0.9, 1.0, 1.1} × σ_in ∈ {0.1, 0.3, 0.5, 1.0}, which gives 20 reservoirs from one seed.
  - For each reservoir, λ is chosen on val over a log grid.
  - The winner is chosen by val accuracy.
- **Context:** the leak is fixed at 1 by the spec. Only x[T] feeds the readout, so ρ largely sets how far back the final state remembers. The trained RNNs have ρ ≈ 2.2–2.3; ESNs usually use ρ ≤ 1.
- The λ grid and tie-break were settled in Q5c.

## Q3. Weight distributions, seeding, reservoir artifact format: DECIDED

- **Decision (recommendation accepted, with σ_b = 0.1 fixed):**
  - W_res: uniform[-1, 1], dense, rescaled to the target ρ by its largest |eigenvalue|.
  - W_in: uniform[-1, 1] × σ_in.
  - b_res: uniform[-1, 1] × σ_b, with **σ_b = 0.1 fixed** (not a grid axis). Rejected: σ_b = 0, and σ_b as a grid axis (60 reservoirs).
  - One seed (`numpy.random.default_rng`). Draw the base matrices once and only rescale them across the grid, so the grid compares scales rather than random draws.
  - Generate in float64 and cast to float32 once.
  - Save the chosen reservoir with its metadata (seed, ρ, σ_in, σ_b, generator) next to the export's W_in / W_res / b_res.
- The seed value (0) was settled in Q5c.
- **Fixed-point note:** for a 64×64 uniform matrix scaled to ρ, the entries are about |w| ≤ 0.22·ρ, and W_in's are |w| ≤ σ_in ≤ 1. Both fit `ap_fixed<16,2>`.

## Q4. Fixed point and activation: DECIDED

- **Decision:**
  - Report max |W_out| in tune and final. A ridge `W_out` with max |·| ≥ 2 saturates `ap_fixed<16,2>`.
  - If that happens, **divide W_out and b_out by the same power of two 2^k** so that they fit. argmax is unchanged by a positive scale, so the classes stay identical, with no kernel, type or spec change. The exported arrays and golden logits are the scaled ones.
  - The cost is fewer significant bits in the logits. If `fixedpoint.py` shows that this matters, fall back to a wider W_out type.
  - Rejected: a wider W_out type as the first choice (a spec/HLS change for Ronnie), and restricting λ to values that fit (may cost val accuracy).
  - Run `python python/fixedpoint.py --model esn` once the ESN weights exist (the user runs it).
  - The activation stays `tanh_lut`.

## Q5. Script structure in `rc/esn/`: DECIDED

- **Structure (recommendation, accepted with Q5a–c):**
  - `esn.py` with `tune` and `final` stages, following `python/rnn.py`.
  - Outputs go outside the repo (`C:\Users\arao\source\refit-runs\esn-*`); golden data via `export_model(..., out_root=...)` for scratch runs.
- **Q5a, DECIDED:** `final` refits the ridge readout on the **fit split only** (6056 windows) with the chosen ρ, σ_in and λ, then scores val and test. Rejected: fit + val (no held-out val left, less like-for-like with the RNN).
- **Q5b, DECIDED:** the parity check compares the NumPy float32 forward pass with a float64 reference, using the rule proposed to Ronnie:
  - fail on any class change over the whole test set;
  - apply the 1e-4 max-diff limit to the 64 golden windows only;
  - report the whole-split max without failing.

  Rejected: rnn.py's current whole-test-set 1e-4 limit, and waiting for Ronnie. If Ronnie answers differently, it's a one-line change.
- **Q5c, DECIDED:** tune defaults accepted.
  - Seed 0 for the reservoir draw.
  - λ ∈ {1e-6, 1e-5, …, 1e2}, one value per decade: 9 values × 20 reservoirs = 180 ridge solves.
  - Ties in val accuracy (steps of 1/1296) are broken by higher val macro-F1, then larger λ (smaller W_out), then smaller ρ, then smaller σ_in.

## Q6. Diagnostics to carry over: DECIDED

- **Decided (user chose all four offered, plus two of their own):**
  - Timing: `metrics.time_per_window`, in the RNN's run-table format.
  - MAC accounting: assert and report 4,480 MACs per step and 4,934 / 390 parameters.
  - State plots: x[t] traces for a few windows, and a histogram of x[T].
  - Linear probes: ridge readouts on x[t] at earlier steps (e.g. t = 32, 64, 96).
  - Added by the user: "Weight & Gradient Diagnostics (Training Dynamics)".
  - Added by the user: "Echo State Property & Spectral Radius (ρ)".
- **Weight & gradient diagnostics, DECIDED:** the ESN's readout is a closed-form ridge solve, so there are no training gradients. This item contains:
  - weight stats: histograms and max |·| of W_in, W_res, b_res and W_out;
  - the ridge system's condition number, and the W_out norm against λ;
  - in place of gradients, ‖∂x[T]/∂x[t]‖ over t: the ESN analogue of the RNN's ‖dL/dh₁‖ BPTT diagnostic.
- **Echo state property & ρ, DECIDED (full set):**
  1. The achieved ρ and ‖W_res‖₂. ‖W_res‖₂ < 1 is a sufficient condition for the ESP with tanh.
  2. An eigenvalue plot of W_res with the unit circle.
  3. An empirical ESP test: run the same windows from x[0] = 0 and from random x[0], and plot ‖x_a[t] − x_b[t]‖ against t. It should decay well before T = 128.
  4. Val-accuracy heatmaps over ρ × σ_in from tune.

## After Q1–Q6: what Ronnie and Tamjid expect (repo search, 2026-11-23)

- **T1. Where `esn.py` lives, DECIDED.** The team expects `python/esn.py` (`README.md:65`, `arm/README.md:125`), and `arm/test_esn_arm.cpp:88` loads `artifacts/esn/weights.bin`.
  - Decision: write `rc/esn/esn.py` now, with scratch exports to `refit-runs/`, and tell Ronnie/Tamjid where it lives.
  - Later, and with the user's OK since it is outside `rc/**`: export to `artifacts/esn/`, or move the script to `python/`.
- **T2. Q4 differs from the spec, DECIDED.** `spec/model_spec.md:177` plans a separate readout weight type if max |W_out| ≥ 2; Q4 chose a power-of-2 rescale instead.
  - Decision: tell Ronnie now, in one team note with T1. Claude drafts it and the user sends it.
- **T3. Reservoir HLS kernel, DECIDED.** `hls/reservoir/reservoir_kernel.cpp` (owner Abhijit) blocks Tamjid's top level (`hls/top/README.md:228`). The stub in `hls/top/esn_top.cpp` already computes the dense tanh update.
  - Decision: the team note says the kernel comes after `esn.py` and the first ESN export, and that the dense 64×64 choice keeps the stub's datapath valid until then.
  - The kernel work itself is a separate task, later, with the user's OK for `hls/`.
- **T4. RC-x86 timing row, NOTED.** `arm/README.md:160` is still TBD; the Q6 timing diagnostic fills it.
- Not for the user: `hls/common/README.md:84` says rounding/overflow is "TBD", but spec §5 already fixes `AP_RND`/`AP_SAT`, so the line looks stale.
- Then write `rc/esn/esn.py` for the user to run.

## Q8. After tune run A: fixing the walking classes: PARTLY DECIDED

- **Run A** (ρ 1.0, σ_in 1.0, λ 1e2): val accuracy 0.637, F1 0.609.
  - Still postures are fine: LAYING F1 0.98, SITTING 0.79, STANDING 0.71.
  - The three walking classes are near chance among themselves: F1 0.36–0.42, 44% right within the group.
  - Hypothesis: a non-leaky reservoir read only at x[T] remembers too little of the window to see the stride pattern (about 50 steps).
- **Decision: run all four experiments**, on fit/val only, each into its own `--out` (no test evaluation):
  1. a leaky reservoir, `x[t] = (1−a)·x[t−1] + a·tanh(…)`, with a ∈ {1, ½, ¼, ⅛, 1/16, 1/32} (powers of two, so a shift in HLS; a = 1 is run A's model);
  2. a mean-state readout, (1/T)·Σ x[t];
  3. a wider grid: ρ up to 2.0, σ_in {0.5, 1.0, 1.5, 1.9}, λ up to 1e4;
  4. a val-only `diag` stage.
- **User guidance:** a spec section being AGREED is not a reason against a change, as long as the reasons are talked through.
- **Note:** `export.py` and `fixedpoint.py` implement only the non-leaky x[T] model, so a leaky or mean-state model can't be exported or golden-checked without changes in `python/`, which is outside `rc/**`.
- **Q8a, DECIDED: one variable at a time.** Separate runs, each changing one thing from run A: (1) leak only, (2) mean-state readout only, (3) wider grid only. Rejected: a full cross-product (144 reservoirs × 2 readouts), and a staged search.
- **Q8b, DECIDED: re-tune on run A's grid.** The leak run and the mean-readout run each re-tune ρ × σ_in × λ on run A's grid (5 × 4 × 9). The leak run repeats this for each leak value. Only the variable under test changes. Rejected: freezing run A's pick, and reporting both.
- **Q8c, DECIDED: each run reports its own best, and the user chooses.**
  - Each run writes `grid.csv` and a summary: the best overall, plus the best per leak value in the leak run.
  - Leak ties go to the larger a, which is closer to run A's model.
  - Nothing feeds `final` automatically: the user compares the runs against run A and decides which model, if any, goes on to `final`.
- **Q8d, DECIDED:** `diag --out DIR` analyses the model that DIR's `tune.json` selected. The user runs it once per run. Rejected: also the best per leak value, and naming any configuration by flags.
- **Implementation choices (Claude, for review):**
  - `tune --experiment {A, leak, mean, wide}`; A is the default and should reproduce run A exactly.
  - The wider λ grid is 1e-6 … 1e4, one value per decade (11 values).
  - The leak tie-break comes last in the key: val acc → F1 → larger λ → smaller ρ → smaller σ_in → larger a.
  - The leaky update in float32 is `(1−a)·x + a·tanh(…)`.
  - The mean readout averages x[1..T].
  - The linear probes stay on x[t] for every variant.
  - `final` refuses any model other than leak 1 with the x[T] readout. (Out of date since 53a62ad: export, metrics and fixedpoint support `leak=`, so `final` needs only `esn.py` changes for leak. Noted by Ronnie, 2026-11-26.)

## Q8 results: the four val-only runs (2026-11-25)

All runs were on the user's laptop (Intel Meteor Lake, Windows). Logs are `refit-runs\esn-{A,leak,mean,wide}-{tune,diag}.log`. The test set was not used.

**Table 1.** Q8 val-only runs: the four ESN variants against the RNN and the logistic baseline.

| Run | What changed vs. run A | Leak a | Readout | Best val acc | Val macro-F1 | Val F1 WALK / UP / DOWN | Val F1 SIT / STAND / LAY | Grid time |
|---|---|---|---|---|---|---|---|---|
| ESN A | nothing (spec as written) | 1 | x[128] | 0.637 | 0.609 | 0.42 / 0.39 / 0.36 | 0.79 / 0.71 / 0.98 | 14 s |
| ESN wide | ρ up to 2, σ_in up to 1.9, λ up to 1e4 | 1 | x[128] | 0.646 | 0.618 | 0.46 / 0.43 / 0.34 | 0.77 / 0.73 / 0.98 | 13 s |
| ESN leak | a ∈ {1, ½, ¼, ⅛, 1/16, 1/32} | 1/32 | x[128] | 0.852 | 0.848 | 0.79 / 0.79 / 0.83 | 0.85 / 0.83 / 1.00 | 88 s |
| ESN mean | readout on the average state | 1 | mean x[1..128] | **0.887** | **0.884** | 0.89 / 0.88 / 0.84 | 0.84 / 0.85 / 1.00 | 10 s |
| RNN, user's laptop (`refit-runs\ronnie-rnn-A`) | all weights trained (`python/rnn.py`) | n/a | h[128] | 0.947 | 0.946 | 0.96 / 0.97 / 0.95 | 0.90 / 0.89 / 1.00 | 1,640 s (test 0.871 / 0.868) |
| RNN, Ronnie's machine (AMD Zen 5) | same | n/a | h[128] | 0.935 | | | | (test 0.857 / 0.855) |
| Ronnie's logistic baseline | | | | 0.881 | | | | |

Selected settings:
- A: ρ 1, σ_in 1, λ 1e2, max |W_out| 0.19.
- wide: ρ 1.3, σ_in 1, λ 1e2, max |W_out| 0.16.
- leak: a 1/32, ρ 1, σ_in 0.5, λ 1, max |W_out| 2.17.
- mean: ρ 1, σ_in 1, λ 10, max |W_out| 1.32. This is the same reservoir as A; only the readout differs.

Best val accuracy per leak rate: a = 1: 0.637, ½: 0.674, ¼: 0.719, ⅛: 0.760, 1/16: 0.816, 1/32: 0.852.

### Diagnostics

**Table 2.** Diagnostics for each reservoir (mean shares A's reservoir).

| | A (and mean, same reservoir) | wide (ρ 1.3) | leak (a 1/32) |
|---|---|---|---|
| ρ achieved, ‖W_res‖₂ | 1.000, 1.990 | 1.300, 2.588 | 1.000, 1.990 |
| Linear probe val acc at t = 32 / 64 / 96 / 128 | 0.642 / 0.637 / 0.668 / 0.637 | 0.644 / 0.644 / 0.668 / 0.646 | 0.757 / 0.823 / 0.828 / 0.852 |
| ‖∂x[T]/∂x[t]‖ median at t = 0 / 32 / 64 / 96 / 127 | 7.5e-19 / 5.3e-14 / 3.2e-09 / 1.3e-04 / 1.7 | 2.8e-07 / 2.6e-05 / 1.7e-03 / 7.5e-02 / 2.1 | 1.3 / 1.3 / 1.2 / 1.2 / 1.0 |
| ESP: max ‖x_a[T] − x_b[T]‖ from two random x[0] | 4.1e-10 (below 1e-6 from t = 86) | 6.4e-02 (never) | 2.1 (never) |

### What the numbers say

1. **Run A has a short memory, which confirms the hypothesis.**
   - The Jacobian shrinks about 0.74× per step (0.74³¹ ≈ 1e-4, matching t = 96), so x[128] depends on only the last 10–15 samples (about 0.25 s at 50 Hz), well short of a walking stride (about 50 samples).
   - Every probe scores about 0.64: no single snapshot holds more than that.
   - Posture classes survive because gravity's direction in total_acc shows in any snapshot. The three walking classes need the stride shape, so they collapse to about 0.4 F1.
2. **wide: tuning ρ and σ_in can't fix it.**
   - Larger ρ lengthens memory a little (t = 96 Jacobian 7.5e-2 against 1.3e-4), but the echo state property already fails at ρ 1.3, and accuracy doesn't improve.
   - At ρ 2, accuracy drops to 0.52–0.64.
3. **leak: the user's hypothesis holds.**
   - Every halving of a helps. At a = 1/32 the time constant is about 32 steps, and a sample 50 steps back still has about 20% weight, so x[128] spans a few strides.
   - Probes rise with t (evidence accumulates).
   - The Jacobian is about 1 at every t: nothing fades within the window. The echo state property isn't reached in 128 steps, which is harmless for accuracy because x[0] = 0 always, but rounding errors won't fade either.
   - a = 1/32 is at the grid edge.
   - W_out grows as a shrinks, because the states vary less. The worst cell goes 12.5 → 22.5 → 34 → 50 → 85 → 123.
4. **mean: the biggest gain, from the readout alone.**
   - The same reservoir as A goes from 0.637 to 0.887.
   - Each state still remembers about 15 steps, but the average over 128 steps summarizes which short patterns occurred across the whole window, whatever the stride phase.
   - σ_in = 1 is at the grid edge.
   - The mean run's diag is identical to A's, because the probes and Jacobian look at x[t]/x[T] of the same reservoir, not at the mean.
5. **Against the RNN:**
   - The best ESN (mean, 0.887) matches Ronnie's logistic (0.881) and is about 6 pp below the RNN on the same laptop (0.947).
   - The gap is mostly in the walking classes (0.84–0.89 against 0.95–0.97) and in sitting/standing.
   - Grid search took 10 s for the ESN against 27 min for the RNN.
   - Validation is only 4 subjects. The RNN (laptop retrain) dropped from 0.947 on val to 0.871 on test (the committed RNN: 0.935 → 0.857), and the ESN may drop too.

### Hardware cost of the two winners

**Table 3.** Hardware cost of the two winners: leak a = 1/32 vs. the mean readout.

| | Leak a = 1/32 | Mean readout |
|---|---|---|
| Extra work per step | x += (h̃ − x) >> 5 per neuron: subtract, shift, add | add the state to a 64-wide running sum |
| Python / export | `export_model(leak=)` and `fixedpoint.py` support it (main 53a62ad) | not supported yet, as far as known (Ronnie's code not read) |
| Spec | §2 (AGREED) | §3 (PROPOSED) |
| Fixed point | the state moves slowly and never fades, so check for rounding drift | the sum reaches ±128, so it needs ≥ 8 integer bits, then shift right by 7 |
| W_out range | 2.17, fits the new `ap_fixed<20,6>` (±32) | 1.32 |
| `esn.py final` today | refuses (guarded to leak 1 + x[T]) | refuses (same guard) |

### Open: next step (the user decides)

- (a) Another val-only round: leak × mean together, smaller a (1/64, 1/128) and larger σ_in (1.5, 1.9). Needs a small `esn.py` change.
- (b) Pick a model now and extend `final` and export for it.
- (c) Discuss with Ronnie first, since either winner changes the spec and his export code.

### Q9. Test-set ablation of A, wide, leak and mean: PARTLY DECIDED (2026-11-25)

- **Decided:** test is run on all four as an ablation report. The final model is fixed on val first: **mean** (val 0.887). It does not change after test, whatever the test numbers show. All four test results are reported.
- **Why:** the spec evaluates test once per final model. Choosing among the four on test would make the reported test accuracy optimistic, and val (4 subjects) vs. test (9 subjects) gaps are large (the RNN went from 0.947 on val to 0.871 on test).
- **Needs:** a test-only evaluation in `esn.py` for leak and mean, since `final` refuses both (`esn.py:419`).
- **Open:** how the test-only evaluation is structured. Asked one question at a time.
  - Q9a options, re-asked after the user asked what the staging buys: (1) a new `test` stage for all four (metrics only), with the full `final` (export, parity, golden vectors, timing) for the chosen model once export supports it; or (2) the full `final` for A, wide and leak (the leak guard at `esn.py:419` is out of date since 53a62ad added `leak=`), plus a test-only evaluation for mean. Mean is blocked because `export.py` / `metrics.py` have no mean readout as far as known, and those files are in `python/`, outside `rc/**`.
- **Decided (2026-11-26):** (1) one more val-only round, with leak and the mean readout together (Q10), before the final pick is fixed; (2) Q9a: the full `final` (export, parity, golden vectors, timing) rather than a metrics-only stage. Clarifications follow, one at a time.
- **Q10a, revised 2026-11-26: mean is cancelled; an extended leak-only round instead.** Mean would change the FPGA design (64 wider accumulators plus a shift at the end of the window) and the shared tooling (`python/export.py`, `metrics.py`), while leak is already supported end to end since Ronnie's 53a62ad. Its cost is about 3.5 points of val acc (0.852 vs. 0.887, one seed). The new experiment, `leakx`, uses the x[T] readout ("last") with a ∈ {1, ½, ¼, ⅛, 1/16, 1/32, 1/64, 1/128}, ρ from A's grid {0.5, 0.7, 0.9, 1.0, 1.1}, σ_in ∈ {0.1, 0.3, 0.5, 1.0, 1.5, 1.9} (below 2 so W_in fits `ap_fixed<16,2>`) and λ 1e-6 … 1e4: 240 reservoirs × 11 λ. Leak's best sat on the a = 1/32 edge. Ronnie's throwaway runs leveled off at about 0.82–0.84 below 1/32. (Superseded: the `leakmean` grid with the mean readout.)
- **Q10b decided:** test waits. The order is: tune `leakx`, compare on val, write down the final pick, then run `final` on all runs except mean (cancelled). No test number is seen before the pick.
- **Q10c:** no longer needed (it was the mean readout's export path).
- **Q10d decided: seed spread is part of the `leakx` round.**
- **Q10e decided: best per leak × 10 seeds.** After the seed-0 grid, each leak rate's best ρ / σ_in / λ is rerun with seeds 1–9 (72 more reservoirs). The report gives mean ± std and min / max val acc per a. The pick and the exported reservoir stay on seed 0.
- **Q10f: export location decided later.** `final` exports to the run dir outside the repo for now. Ronnie's request to put the export in `artifacts/esn/` in the repo (outside `rc/**`) gets settled after the first full round.
- **Q10d checked (user OK'd reading `python/export.py`, `python/metrics.py`, `fixedpoint.leak_shift`):**
  - `export.export_model(model, arrays, U_test, out_root=..., leak=a)` stores `leak` in weights.npz (only when a ≠ 1), writes REFIT_LEAK / REFIT_LEAK_SHIFT to the headers and passes the leak to both golden sets (float and fixed). It calls `fixedpoint.leak_shift` first, so a rate that isn't 2^−k is refused before anything is written.
  - `metrics.forward_batch(..., U, leak=a)` and `forward_window(..., u, leak=a)` compute `(1 − a)·x + a·tanh(x W_recᵀ + u W_inᵀ + b)`. That is the same expression, in the same order, as `esn.py`'s `run_states`, and for a = 2^−k, 1 − a is exact in float32. So tune's val states and `final`'s refit should match bit for bit, and the exact val-accuracy check in `final` can stay.
  - `fixedpoint.leak_shift` accepts 2^−k for 0 ≤ k ≤ 14 (14 = state_t fraction bits), so 1/64 (k = 6) and 1/128 (k = 7) are allowed.
  - **Fixed-point caution for small a:** the hardware update is `x += round((y − x) >> k)` on a state with 14 fraction bits. When |y − x| is below about 2^(k−15), the rounded step is zero and the state does not move: about 0.001 at k = 5, 0.002 at k = 6, 0.004 at k = 7. Float val accuracy at 1/64 or 1/128 may therefore not carry over to fixed point as well as at 1/32. Ronnie's fixed-point check after export will show this.
  - `readout_scale` uses `export.quantize_weights`, so with the ±32 readout type it returns k = 0 for max |W_out| 2.17 (Ronnie's point 3 holds).

## Q10 results and the final pick (2026-11-26, val only, test not used)

Logs: `refit-runs\esn-leakx-{tune,diag,fxval}.log`, `refit-runs\esn-leak-fxval.log`.

**Table 12.** `leakx`: val accuracy per leak rate, best grid setting on seed 0, then 10 seeds.

| a | Best ρ / σ_in / λ (seed 0) | Seed 0 | Mean ± std, 10 seeds | Min – max |
|---|---|---|---|---|
| 1 | 1.1 / 1.5 / 1e2 | 0.646 | 0.633 ± 0.008 | 0.622 – 0.646 |
| ½ | 1.1 / 0.5 / 1 | 0.674 | 0.668 ± 0.018 | 0.639 – 0.706 |
| ¼ | 1.0 / 0.5 / 10 | 0.719 | 0.697 ± 0.024 | 0.667 – 0.734 |
| ⅛ | 1.0 / 0.5 / 10 | 0.760 | 0.747 ± 0.031 | 0.701 – 0.797 |
| 1/16 | 0.5 / 0.5 / 1e-3 | 0.816 | 0.791 ± 0.023 | 0.755 – 0.816 |
| 1/32 | 1.0 / 0.5 / 1 | 0.852 | 0.841 ± 0.017 | 0.811 – 0.868 |
| 1/64 | 1.1 / 1.5 / 1e2 | 0.859 | 0.841 ± 0.019 | 0.803 – 0.863 |
| 1/128 | 1.0 / 1.9 / 10 | 0.852 | 0.834 ± 0.023 | 0.795 – 0.871 |

- A plateau for a ≤ 1/32. 1/32, 1/64 and 1/128 are tied within seed noise (means differ by ≤ 0.007, std about 0.02). The step from 1/16 to 1/32 (+0.05) is real.
- Seed 0 is optimistic, since each setting was chosen on it: expect about 0.84, not 0.86, before the val → test drop.
- The 1/32 row reproduces the earlier leak run exactly, and a = 1 lands on wide's 0.646.
- Diag at 1/64: probes 0.77 → 0.86 (t = 32 → 128), Jacobian ‖∂x[T]/∂x[t]‖ ≈ 1 at every t, ESP not reached within 128 steps (harmless with x[0] = 0, but early fixed-point errors are carried to T, not forgotten).

**Table 13.** Fixed-point check on val (`esn.py fxval`, `fixedpoint.run_fixed` with HW_CONFIG, AP_RND blend), seed 0.

| | a = 1/32 (`esn-leak`) | a = 1/64 (`esn-leakx`) |
|---|---|---|
| Val acc, float64 → fixed | 0.8519 → 0.8526 | 0.8588 → 0.8588 |
| Windows that change class | 1 of 1,296 | 0 |
| Macro-F1, fixed | 0.8488 | 0.8516 |
| State error at x[T], max / mean | 5.5e-4 / 8.4e-5 | 5.6e-4 / 9.0e-5 |
| Logit error, max | 1.7e-3 | 4.0e-4 |
| Overflows, clipped inputs / weights | none | none |

- The deadband concern in Q10d did not materialize: both states stay within about 1.5 LSB on average.
- The smaller readout weights at 1/64 (max |W_out| 0.33 vs. 2.17) give a 4× smaller logit error.

**Final pick (decided by the user, 2026-11-26): a = 1/64, ρ 1.1, σ_in 1.5, λ 1e2, seed 0, x[T] readout, from `refit-runs\esn-leakx`.** It is the pre-declared selection rule's pick. The tie with 1/32 was weighed; the fixed-point check removed the main argument for 1/32. Matching Ronnie's spec draft (1/32) costs only the shift constant, which the export writes as REFIT_LEAK_SHIFT = 6. This pick does not change after test. Next: `final` on A, wide, leak (1/32) and leakx (1/64) as the Q9 ablation.

## Test-set results: the Q9 ablation (2026-11-26)

Each of the four settings was fixed on val before test, and `final` evaluated test once per run. Logs: `refit-runs\esn-{leakx,leak,A,wide}-final.log`. Exports: `refit-runs\<run>\artifacts\esn\`.

**Table 14.** Val vs. test accuracy, seed 0, x[T] readout.

| Run | Model | Val acc | Test acc | Test macro-F1 | Val → test |
|---|---|---|---|---|---|
| `esn-leakx` | a = 1/64, ρ 1.1, σ_in 1.5, λ 1e2 | 0.8588 | **0.7910** | 0.7722 | −6.8 pts |
| `esn-leak` | a = 1/32, ρ 1.0, σ_in 0.5, λ 1 | 0.8519 | **0.8154** | 0.8116 | −3.7 pts |
| `esn-A` (spec as written) | a = 1, ρ 1.0, σ_in 1.0, λ 1e2 | 0.6366 | 0.6396 | 0.6173 | +0.3 pts |
| `esn-wide` | a = 1, ρ 1.3, σ_in 1.0, λ 1e2 | 0.6458 | 0.6403 | 0.6180 | −0.5 pts |
| **RNN (reference, committed; the one on the FPGA)** | spec RNN, tuned (lr 1e-3, wd 0, clip 1); Ronnie, commit 4e3d2b4, 2026-11-16, his AMD PC | 0.9352 | **0.8571** | 0.8553 | −7.8 pts |
| RNN, laptop retrain (reproduction run) | the same settings (`ronnie-rnn-A`, this laptop, 2026-11-23); different weights | 0.9468 | 0.8707 | 0.8680 | −7.6 pts |

A's and wide's val numbers are the t = 128 linear probe from diag. For leakx and leak, that probe equals the val accuracy in tune.json.

The RNN baseline is the committed model (Ronnie's review notes, 2026-11-27): it is the one exported to `artifacts/rnn` and run on the FPGA. The laptop retrain uses Ronnie's `rnn.py` and settings, but a different machine (Intel Core Ultra 5 135H vs. Ronnie's AMD Ryzen 7 9800X3D) and Python version, so it trained different weights. It stays in RUNS.md as a reproduction run, and its timings are kept where the ESN and the RNN are compared on the same laptop (Tables 19 and 20).

**Table 15.** Hardware-path checks from `final`.

| Check | leakx (1/64) | leak (1/32) | A | wide |
|---|---|---|---|---|
| Float32 vs. float64, test class changes | 0 | 0 | 0 | 0 |
| Parity, test max logit difference | 4.3e-7 | 2.5e-6 | 3.3e-7 | 4.5e-6 |
| Golden max logit difference (limit 1e-4) | 3.7e-7 | 1.1e-6 | 3.3e-7 | 7.2e-7 |
| Readout rescale k (max \|W_out\|) | 0 (0.33) | 0 (2.17) | 0 (0.19) | 0 (0.16) |
| CPU timing, median per window | 503 µs | 501 µs | 331 µs | 338 µs |

- **The leak carries over to test:** +15 to +18 points over the spec's a = 1 (0.64 → 0.79–0.82).
- **The leaky models drop from val to test, and so does the RNN (committed model 0.935 → 0.857, −7.8 pts; the laptop retrain −7.6); the a = 1 models don't.** These are explanations, not proof:
  - Since the RNN drops by as much, much of the drop is likely a difference between the 4 val subjects and the 9 test subjects. It affects any model that is selected on val and fits it well.
  - Selection bias may add to it for the ESN: the leakx grid was the largest, so it had the most chances to fit the 4 val subjects by luck;
  - seed 0 was about 1.8 points above the 1/64 seed mean (0.859 vs. 0.841, Table 12);
  - the 1/64 setting sits at the ρ grid edge with a large σ_in.
- The 1/32 vs. 1/64 test gap (2.4 points) is one reservoir draw on one test set. On val, the two tie across 10 seeds.
- The leaky CPU time (about +50%) is NumPy overhead from the extra blend step. In hardware the blend is one subtract, shift and add per neuron per step (Background §6).

**Reporting (decided by the user, 2026-11-26):** report the test results for both 1/32 and 1/64, each with its own parameters. Both go to the FPGA, and the comparison is val acc and test acc, float vs. FPGA. Both settings were fixed on val before test, so each test number is unbiased for its own model. Only picking the better of the two after test would be biased. This supersedes "this pick does not change after test" above: there is no single pick now.

**Proposed, not decided: selection for the next tuning round.** The "next round" is the tuning pass after this first full round (val → test → export → FPGA), e.g. the Table 11 ideas. Nothing mandates it.
- Rank settings by the 10-seed mean val acc instead of seed 0's, to reduce the selection bias above. The deployed model still uses one fixed reservoir (seed 0), so this changes how a setting is chosen, not which seed runs.
- Optional, the user's call: evaluate test on the 10 seeds of the two fixed settings, to see how much of the 2.4-point gap is reservoir luck. That uses test more than once per setting, but it chooses nothing.
- **Set for v1.1 (decided by the user, 2026-11-27):** both items are rows 10–11 of Table 23. The test seed study changes nothing on the path to the FPGA.

## Compute, memory and run-time measurements: ESN vs. vanilla RNN (2026-11-26)

Both models have the same shapes (spec §2: N_in 6, N_h 64, N_out 6, T 128, readout on the final state only) and the same fixed-point types (spec §5). Both recurrent matrices are dense 64 × 64: the RNN's is trained, and the ESN's is drawn uniform[−1, 1] for every entry (`reservoir_base`) and then frozen. The leak adds no arrays, only the scalar a, so the shapes don't change. The differences are the leak blend (ESN, a < 1) and which weights are trained.

Spec §2 now defines the ESN as **leaky**, x = (1 − a)·x + a·tanh(…) with a = 2^−k: APPROVED 2026-11-26, per Abhijit based on agreement amongst the team members (it was non-leaky before). The models carried forward are a = 1/32 and a = 1/64.

**Table 16.** Operations per window (inference).

| Part | ESN per step | RNN per step | Per window |
|---|---|---|---|
| Recurrent: W_res · x[t−1] / W_rec · h[t−1] | 4,096 MACs | 4,096 MACs | 524,288 MACs |
| Input: W_in · u[t] / W_x · u[t] | 384 MACs | 384 MACs | 49,152 MACs |
| State bias b_res / b | 64 adds | 64 adds | 8,192 adds |
| tanh (`tanh_lut`: lookup plus 1 interpolation multiply) | 64 | 64 | 8,192 |
| Additional for leaky, float (CPU): x + a·(y − x) | 64 × (subtract, multiply-add) if a < 1 | none | 8,192 MACs + 8,192 subtracts (ESN, a < 1 only) |
| Additional for leaky, fixed point (FPGA PL): x += (y − x) >> k | 64 × (subtract, shift, add) if a < 1 | none | 8,192 of each, no multiplies (ESN, a < 1 only) |
| Readout W_out · x[T] + b_out | — | — | 384 MACs + 6 adds, once |
| **Total MACs, fixed point** | **4,480** | **4,480** | **573,824 ≈ 0.57 M (both)** |

- **Additional for leaky: 1.4%.**
  - In float, the blend (1 − a)·x + a·y is 2 multiplies and 1 add per neuron. Written as x + a·(y − x), it is 1 subtract and 1 multiply-add: 64 MACs more per step.
  - In fixed point, a = 2^−k makes that multiply a shift by a constant, which is only wiring. The leak then adds no multipliers.
  - a = 1/32 and a = 1/64 cost the same; only the constant differs.
- "Fixed point" here means the Vitis HLS datapath in the KR260's programmable logic (PL), with the spec §5 types. A fixed-point C version on the KR260's Arm cores would also use the shift. A float version, on the laptop or on Arm, keeps the multiply.
- Each step needs all of the previous state, so the 128 steps of one window run in sequence in both models.
- Training differs completely. The ESN does one forward pass over the fit split, then a ridge solve on a 65 × 65 system for each λ. The RNN uses backpropagation through time over all 128 steps for many epochs.

**Table 17.** Memory per model (fixed-point types from spec §5 / `HW_CONFIG`).

| Item | ESN name | RNN name | Values | Bits each | Bytes |
|---|---|---|---|---|---|
| Recurrent weights | W_res | W_rec | 4,096 | 16 | 8,192 |
| Input weights | W_in | W_x | 384 | 16 | 768 |
| State bias | b_res | b | 64 | 16 | 128 |
| Readout weights | W_out | W_out | 384 | 20 | 960 |
| Readout bias | b_out | b_out | 6 | 20 | 15 |
| tanh table (shared code, [0, 8), step 2⁻⁶) | — | — | 513 | 17 | ≈ 1,090 |
| Leak shift | REFIT_LEAK_SHIFT | — | 1 constant | — | 0 (compile-time) |
| **Constants total** | | | | | **≈ 11.2 KB (both)** |
| State, double buffered | x | h | 2 × 64 | 16 | 256 |
| Accumulators (if all 64 neurons run in parallel) | | | 64 | 32 | 256 |
| Input window (if buffered rather than streamed) | u | u | 128 × 6 | 16 | 1,536 |
| Trainable / total parameters | 390 / 4,934 | 4,934 / 4,934 | | | |

- In float32 on the CPU, the parameters take about 20 KB for either model.
- Data per window, host → PL: 1,536 B of input. PL → host: 24 B of logits (6 × 32 bits), or 1 byte if only the class is returned.

**Table 18.** Run-time measurements: known values and what to measure. "Board report" = Ronnie's `results/reports/board/summary.md` (758e394), checked by Ronnie against the raw logs; sections 5–6 (hardware test-set accuracy, A53 C/C++ power) added 2026-11-28/29 (4092936, 4813b8a).

| Measurement | ESN a = 1/64 | ESN a = 1/32 | Vanilla RNN | Source |
|---|---|---|---|---|
| Test acc / macro-F1, float | 0.791 / 0.772 | 0.815 / 0.812 | 0.857 / 0.855 (committed; laptop retrain 0.871 / 0.868) | `final` logs; `results/mc/summary.csv` |
| Float parity (second implementation vs. NumPy reference), test max logit difference | 4.3e-7 (float32 vs. float64) | 2.5e-6 (float32 vs. float64) | 1.5e-5 (PyTorch vs. NumPy, committed; laptop retrain 1.4e-3), same accuracy | `final` logs; `results/rnn/final.json` |
| Fixed vs. float class agreement | val: 0 of 1,296 changed; test: 2 of 2,947 (99.93%), 0.00 pp | val: 1 of 1,296 changed; test: 1 of 2,947 (99.97%), 0.00 pp | 100% on val and test, 0.00 pp (spec §5, simulated) | `fxval`; `fixedpoint.py` (RUNS.md rows 17–18; `results/numerics/`) |
| Test acc / macro-F1 measured on the hardware, all 2,947 test windows: FPGA (fixed point) and C/C++ RC-ARM (float32) | FPGA 0.7910 / 0.7722; C/C++ the same | FPGA 0.8154 / 0.8116; C/C++ the same | FPGA 0.8571 / 0.8553; C/C++ the same | **board measurement**, 2026-11-28; board report §5, `results/reports/board/testset/` (4092936) |
| Hardware vs. float, same class on test | FPGA 2,945 / 2,947 (windows 259, 2536; correct count unchanged); C/C++ 2,947 / 2,947 | FPGA 2,946 / 2,947 (window 1182, wrong in both); C/C++ 2,947 / 2,947 | FPGA and C/C++ 2,947 / 2,947 | board report §5; FPGA logits bit-exact vs. the fixed-point emulation on all 2,947 windows (0 LSB) |
| CPU latency per window, median, like for like (Ronnie's PC: AMD Ryzen 7 9800X3D, float32 NumPy, batch 1, 1 BLAS thread) | 458.5 µs | 456.1 µs | 298.6 µs | `results/mc/summary.csv` |
| CPU latency per window, median, this laptop (Intel Core Ultra 5 135H) | 503 µs | 501 µs | not measured | `metrics` timing in `final` |
| CPU p95 latency (Ronnie's PC) | 600.7 µs | 497.0 µs | 328.0 µs | `results/mc/summary.csv` |
| CPU batch throughput, peak memory | v1.1 (Table 23 row 12) | same | same | `metrics` / tracemalloc |
| Arm Cortex-A53 on the KR260, NumPy, per window | 14,569 µs | 14,646 µs | 7,911 µs | board report §4 |
| Arm Cortex-A53 on the KR260, C/C++ RC-ARM (`arm/`), per window, median of 1,000 runs (1 thread, batch 1) | 3,218.9 µs (p5–p95 3,149.6–3,264.8) | 3,087.2 µs (3,016.6–3,247.8) | 3,190.7 µs (3,178.6–3,213.8) | `arm/arm-tests.md` (Tamjid, 360cc10, feec289), "Performance Benchmark Tests" (64 golden windows cycled); aarch64, g++ 13.3.0 `-std=c++11 -Wall -Wextra -O3`; golden 64 / 64 for all three models on the board |
| Arm Cortex-A53, C/C++ RC-ARM: power, whole module (idle 3.175 W, starter kit); energy per window | 3.34 W; 10.8 mJ, 531 µJ above idle | 3.34 W; 10.3 mJ, 510 µJ above idle | 3.33 W; 10.6 mJ, 494 µJ above idle | **board measurement**, 2026-11-29; board report §6 (4813b8a), INA260, 60 s medians. Team board (`arm/arm-tests.md`, feec289): 10.6 / 10.2 / 10.5 mJ, 483 / 463 / 480 µJ above idle, the same within the sensor's resolution |
| FPGA latency per window | 27,862 cycles (co-sim, bit-exact); 278.83 µs kernel on the board | same | 27,862 cycles; 278.97 µs kernel | `results/reports/top/summary.md`; board report §1 |
| FPGA initiation interval | one window at a time: interval = latency (28,109 cycles, csynth) | same | same | `results/reports/top/summary.md`; board report §1 |
| FPGA clock, timing slack | 100 MHz; est. Fmax 137 MHz (csynth); post-implementation WNS +3.348 ns, WHS +0.010 ns, 0 critical warnings | 100 MHz; 137 MHz; WNS +2.652 ns, WHS +0.011 ns, 0 critical warnings | 100 MHz; 137 MHz; WNS +3.683 ns, WHS +0.011 ns, 0 critical warnings | `results/reports/top/summary.md`; board report §2 |
| FPGA LUT / FF / DSP / BRAM18, post-implementation | 7,131 / 9,359 / 79 / 2 | 6,923 / 9,378 / 79 / 2 | 6,915 / 8,436 / 79 / 2 | Vivado; board report §2 |
| Power, whole module (idle 3.30 W); energy per window | 3.43 W; 956 µJ, 36 µJ above idle | 3.42 W; 954 µJ, 33 µJ above idle | 3.42 W; 954 µJ, 33 µJ above idle | board report §3 (INA260, 10 mW resolution ≈ ±3 µJ) |
| Kernel vs. end-to-end latency | 278.83 µs kernel; 283.47 µs end to end | 278.83 µs; 283.65 µs | 278.97 µs; 283.56 µs | board report §1 (medians of 2,000 runs) |
| Per `tanh_lut` instance (shared) | II 1, 4 cycles, 318 LUT, 230 FF, 1 DSP, 1 BRAM18 at 100 MHz | same | same | spec §5 (csynth estimate) |

### Training and tuning: ESN (leaky) vs. vanilla RNN

Q1 decided a dense 64 × 64 reservoir for v1.0, so the hidden network has the RNN's shape and cost and the comparison isolates the training method. A sparse reservoir is in Table 11. The RNN column is from `python/rnn.py` and the laptop retrain's log (`refit-runs\ronnie-rnn-A-tune.log`), so the ESN and the RNN are compared on the same laptop. The committed RNN (the baseline, on the FPGA) is quoted where marked.

**Table 19.** How each model gets its weights.

| | ESN (leaky) | Vanilla RNN |
|---|---|---|
| Recurrent weights | W_res: drawn once (seed 0, uniform[−1, 1], dense), scaled to ρ, **frozen** | W_rec: **trained** |
| Input weights, state bias | W_in (× σ_in), b_res (× 0.1): drawn once, frozen | W_x, b: trained |
| Trained | W_out, b_out: 390 values | all 4,934 values |
| Method | ridge regression on one-hot targets, closed form: one 65 × 65 solve per λ, in float64 | backpropagation through time, cross-entropy, Adam, batch 64, PyTorch on CPU |
| Stopping | none needed: one solve | early stopping on val acc (patience 40, max 300 epochs), best epoch restored |
| Passes over the fit data (6,056 windows) | one forward pass per reservoir; every λ reuses it | forward + backward every epoch; selected config: best epoch 89 of about 129 run (laptop retrain); best epoch 86 (committed) |
| Tuned on val | a, ρ, σ_in, λ (seed 0 fixed) | lr {1e-3, 3e-3} × weight decay {0, 1e-4} × gradient clip {1, none} (seed 0 fixed) |
| Grid size and time on the laptop | `leakx`: 8 × 5 × 6 = 240 reservoirs × 11 λ = 2,640 readouts in 193 s (≈ 0.8 s per reservoir) | laptop retrain: 8 configs, 150–272 s each, ≈ 1,640 s in total (≈ 205 s per config). The committed model's selected config took 76 s on Ronnie's AMD PC (a different machine; not comparable) |
| Selected | a = 1/64 (or 1/32), ρ, σ_in, λ: val 0.859 / 0.852 | lr 1e-3, wd 0, clip 1: val 0.935, F1 0.934 (committed); val 0.947, F1 0.946 (laptop retrain) |
| Gradient problems over 128 steps | none: nothing is backpropagated | seen in the laptop retrain's log: the 4 unclipped configs end at val 0.85–0.89 against 0.93–0.95 clipped, and val acc collapses at times during training (e.g. 0.38 at epoch 40, lr 3e-3, no clip) |
| Run-to-run variation | the reservoir draw: about ±0.02 val acc across 10 seeds (Table 12) | across seeds: not measured. Within a run (laptop retrain), val acc swings by up to 0.2 between epochs (e.g. 0.947 at epoch 89, 0.738 at epoch 100) |
| What changes on the FPGA when retrained | only W_out, b_out (390 values); W_res, W_in, b_res stay | every weight |
| Inference datapath | the same as the RNN, plus the leak blend (Table 16) | — |

**Table 20.** ESN (leaky) vs. vanilla RNN, v1.0: what is measured (on this laptop, on Ronnie's PC, on the KR260 board), what is pending, and what holds only in principle. Updated 2026-11-27 with Ronnie's numbers; board numbers from the board report (`results/reports/board/summary.md`, 758e394). Hardware test-set accuracy and A53 C/C++ energy added 2026-11-29 (board report §5–6, 4092936 and 4813b8a).

RNN = the committed model (test 0.857, on the FPGA), except the training rows, which use the laptop retrain so that both models are timed on the same laptop. Machines: **laptop** = this laptop, Intel Core Ultra 5 135H; **Ronnie's PC** = AMD Ryzen 7 9800X3D; **board** = KR260 (FPGA at 100 MHz, Arm Cortex-A53).

| Status | Aspect | ESN (a = 1/32, 1/64) | Vanilla RNN | Better | Measured on; source |
|---|---|---|---|---|---|
| **Measured** | Test acc / macro-F1 (float) | 0.815 / 0.812, 0.791 / 0.772 | 0.857 / 0.855 | **RNN** (+4.2 pts over 1/32, +6.6 over 1/64) | laptop (ESN), Ronnie's PC (RNN); Table 14, `results/mc/summary.csv` |
| **Measured** | Val → test drop | −3.7, −6.8 pts | −7.8 pts | similar; ESN not worse | Table 14 |
| **Measured** | Grid size and time | 240 reservoirs × 11 λ in 193 s | laptop retrain: 8 configs in ≈ 1,640 s | **ESN**: 30× the settings in about 1/8 of the time | laptop; Table 19 |
| **Measured** | Time per trained model | ≈ 0.8 s per reservoir (all 11 λ) | laptop retrain: ≈ 205 s per config | **ESN**: ≈ 250× less | laptop; Table 19 |
| **Measured** | Training stability | closed form, no gradients; same result for the same seed | laptop retrain: without clipping, val 0.85–0.89 against 0.93–0.95; val acc swings during training | **ESN** | laptop; Table 19 |
| **Measured** | Values trained | 390 | 4,934 | **ESN** | Table 17 |
| **Measured** | Fixed point vs. float (simulated) | val: 1 and 0 of 1,296 windows change class; test: 1 and 2 of 2,947 (99.97%, 99.93%), accuracy unchanged, no overflow | 100% agreement on val and test | equal (both pass spec §6) | laptop and Ronnie's PC (identical); RUNS.md rows 17–18, `results/numerics/` |
| **Measured** | Test acc / macro-F1 on the hardware, all 2,947 test windows (FPGA fixed point; C/C++ float32 on the A53) | FPGA = C/C++ = float: 0.8154 / 0.8116, 0.7910 / 0.7722 | FPGA = C/C++ = float: 0.8571 / 0.8553 | **RNN** (the same gap as in float) | board, 2026-11-28; board report §5 |
| **Measured** | Hardware vs. float, same class on test | FPGA 2,946 and 2,945 of 2,947 (bit-exact vs. the fixed-point emulation on every window; correct count unchanged); C/C++ 2,947 of 2,947 | FPGA and C/C++ 2,947 of 2,947 | equal (accuracy unchanged on both platforms) | board; board report §5 |
| **Measured** | CPU latency per window, like for like (float32 NumPy, batch 1, 1 BLAS thread, one harness) | 456 / 459 µs | 299 µs | **RNN** (≈ 1.5× faster: NumPy overhead of the blend step) | Ronnie's PC; `results/mc/summary.csv` |
| **Measured** | CPU latency per window, `esn.py final` timing | 501 / 503 µs | not measured in the same harness | — | laptop; Table 15 |
| **Measured** | Arm Cortex-A53, NumPy, per window | 14,646 / 14,569 µs | 7,911 µs | **RNN** (≈ 1.9×) | board; board report §4 |
| **Measured** | FPGA latency per window | 278.83 µs kernel (27,862 cycles in co-sim, bit-exact); 283.65 / 283.47 µs end to end | 278.97 µs kernel (27,862 cycles); 283.56 µs end to end | equal (the leak costs no cycles) | board; `results/reports/top/summary.md`, board report §1 |
| **Measured** | FPGA initiation interval | one window at a time: interval = latency (28,109 cycles, csynth) | the same | equal | csynth; `results/reports/top/summary.md`, board report §1 |
| **Measured** | FPGA resources, post-implementation (LUT / FF / DSP / BRAM18) | 6,923 / 9,378 / 79 / 2; 7,131 / 9,359 / 79 / 2 | 6,915 / 8,436 / 79 / 2 | about equal (ESN +0.1–3% LUT, +11% FF; same DSP and BRAM) | Vivado; board report §2 |
| **Measured** | FPGA timing at 100 MHz, post-implementation (WNS / WHS) | +2.652 / +0.011 ns; +3.348 / +0.010 ns; 0 critical warnings | +3.683 / +0.011 ns; 0 critical warnings | all meet timing (≥ 2.65 ns setup slack) | Vivado; board report §2 |
| **Measured** | Power (whole module, idle 3.30 W); energy per window | 3.42 / 3.43 W; 954 / 956 µJ, 33 / 36 µJ above idle | 3.42 W; 954 µJ, 33 µJ above idle | equal (within the sensor's ±3 µJ) | board; board report §3 |
| **Measured** | Weights as compile-time constants | yes: `weights_fixed.h` | yes: `weights_fixed.h` | equal in practice: the same latency, about the same resources | board, Vivado; board report §1–2 |
| Computed | Inference MACs, memory | identical at density 1, + 1.4% additional for leaky | — | equal | Tables 16–17 |
| Moved to v1.1 (Table 23 row 12) | CPU batch throughput, peak memory | not measured | not measured | — | Table 18 |
| **Measured** | Arm Cortex-A53, C/C++ RC-ARM (`arm/`), per window | 3,087 / 3,219 µs | 3,191 µs | equal (within 4%; same MACs) | board; `arm/arm-tests.md` (360cc10; g++ 13.3.0 `-O3`) |
| **Measured** | Arm Cortex-A53, C/C++ RC-ARM: power (whole module, idle 3.175 W); energy per window | 3.34 / 3.34 W; 10.3 / 10.8 mJ, 510 / 531 µJ above idle | 3.33 W; 10.6 mJ, 494 µJ above idle | about equal (within 7%) | board, 2026-11-29; board report §6 |
| **Measured** | Platform, same model: FPGA vs. C/C++ on the A53, energy per window (whole module / above idle) | FPGA 10.8× / 15.4× less (1/32); 11.3× / 14.8× less (1/64) | FPGA 11.1× / 15.0× less | — (a platform comparison: it does not separate ESN from RNN; plan §9) | board; board report §3, §6 (FPGA measured 2026-11-26 with an overlay, idle 3.30 W; A53 on 2026-11-29 with the starter kit) |
| In principle (set for v1.1 testing, not tested in current v1.0) | Sparse reservoir (density d; Table 23 row 1) | possible, because W_res is frozen | not applicable (W_rec is trained dense) | ESN, in principle | — |
| In principle (set for v1.1 testing, not tested in current v1.0) | Constant-coefficient W_res (Table 23 row 3): an ESN-only saving would need this or a sparse design; with both models' weights as constants today, they come out equal | possible | not applicable to a retrainable design | ESN, in principle | — |
| In principle (set for v1.1 testing, not tested in current v1.0) | Readout-only retraining on the device, e.g. per user (Table 23 row 4) | 390 values; datapath unchanged | every weight | ESN, in principle | — |

- **Measured ESN advantages (v1.0):** training time, training stability and the number of values trained (laptop).
- **Measured RNN advantages:** accuracy (+4.2 pts on test over 1/32, +6.6 over 1/64; the same on the FPGA and the A53), and CPU latency in NumPy (≈ 1.5× on Ronnie's PC, ≈ 1.9× on the A53). In C/C++ on the A53 the latency is equal, so the NumPy gap is Python overhead, not arithmetic.
- **Measured equal:** fixed-point agreement, hardware vs. float accuracy (unchanged on the FPGA and the A53, all 2,947 test windows), FPGA latency (278.8–279.0 µs) and interval, A53 C/C++ latency (3,087–3,219 µs), timing at 100 MHz, DSP and BRAM, energy per window (FPGA, and A53 C/C++ within 7%). LUT and FF differ by 0.1–11%.
- **C/C++ RC-ARM on the A53 (plan 4.2), measured 2026-11-28/29** (`arm/arm-tests.md`, board report §5–6): the FPGA kernel is ≈ 11.1–11.5× faster than C/C++ on the A53 (and 28–53× faster than NumPy there), and uses ≈ 11× less energy per window for the whole module, ≈ 15× less above idle. CPU batch throughput and peak memory moved to v1.1 (Table 23 row 12).
- **In principle only:** the ESN's possible hardware advantages (sparse or constant-coefficient W_res, readout-only retraining) are set for v1.1 testing (Table 23).
- The board numbers (A53 NumPy, kernel and end-to-end latency, post-implementation resources and timing, power and energy) are from Ronnie's board report, `results/reports/board/summary.md` (758e394). The A53 C/C++ latency is from Tamjid's `arm/arm-tests.md` (360cc10, feec289). The hardware test-set accuracy (§5) and the A53 C/C++ power and energy (§6) are board measurements on Ronnie's KR260, 2026-11-28 and 2026-11-29 (4092936, 4813b8a); Tamjid's power run on the team board agrees within the sensor's resolution. Ronnie checked Table 20 against the raw logs (PR #11 review).

## From the laptop to the FPGA: what the steps are (2026-11-26)

### Why the FPGA needs extra steps

On the laptop the ESN computes in **floating point** (float32/float64). Each number carries its own exponent, so it is precise over a huge range.

On the FPGA, floating point is expensive: many logic blocks and slow operations. So the team chose **fixed point** (spec §5). Every number is a 16-bit integer with an agreed binary point, e.g. `ap_fixed<16,2>`: 2 integer bits and 14 fraction bits. Fixed point is cheap and fast in hardware, but it **rounds every value** to a fixed grid. A weight of 0.123456789 becomes the nearest multiple of 2⁻¹⁴.

So for the FPGA the question is: **after all that rounding, does the model still give the same answers?** And then: does the real chip compute exactly what we predicted?

### The path

```
 LAPTOP (Python)                                   FPGA side (HLS, KR260 board)
 ─────────────────────────────────────────         ──────────────────────────────────────
 1 Train in float  ──▶ 2 Simulate the FPGA's  ──▶ 3 Export  ──▶ 4 HLS C++ ──▶ 5 Synthesize ──▶ 6 Run on
   (test acc)          fixed-point arithmetic      weights +     code must     to a circuit     the board,
                       in Python, bit for bit      expected      match the     (latency,        compare,
                       ("will it still work?")     outputs       expected      resources)       measure
                                                   (golden)      outputs
                                                                 exactly
```

**Table 21.** Each step, what it answers, and its status for the leaky ESN (a = 1/32 and 1/64).

| Step | What happens | Question it answers | Status (2026-11-26) |
|---|---|---|---|
| 1. Float model | `esn.py tune` / `final`: train, then test once | How accurate is the model? | **Done**: test 0.815 (1/32), 0.791 (1/64); Table 14 |
| 2. Fixed-point simulation | `python/fixedpoint.py` repeats the FPGA's exact integer arithmetic in Python: rounding, the tanh table, the leak shift | Does rounding change the answers? (spec §6: ≥ 99% the same class, ≤ 1 pt accuracy lost) | **Done**: val (`esn.py fxval`, Table 13) and test (`fixedpoint.py` sweep, config `rec` = the spec §5 types): 1/64 99.93%, 1/32 99.97% the same class, 0.00 pts lost. Committed by Ronnie as `results/numerics/quant_esn_a1-32.md` and `quant_esn_a1-64.md` (identical to our laptop run) |
| 3. Export | `final` writes `artifacts/esn/a1-32/` and `a1-64/`: `weights_fixed.h` (weights already rounded, plus `REFIT_LEAK_SHIFT`) and the golden vectors (64 test windows with the exact expected outputs) | What exactly must the FPGA load, and what must it output? | **Done**: merged in PR #10 |
| 4. HLS C++ | the FPGA design written in C++ with `ap_fixed` types; C simulation on the golden windows | Does the design compute bit for bit what step 2 predicts? | **Done** (Ronnie, 2026-11-26, top-level IP `esn_accelerator`): C simulation bit-exact against `golden/fixed/` on all 6 stages for both ESNs; 64 / 64 classes. `results/reports/top/summary.md` |
| 5. Synthesis | Vitis HLS turns the C++ into a circuit; RTL co-simulation | How many clock cycles? How many LUTs, DSPs, BRAMs? Does the RTL still match? | **Done** (Ronnie, HLS estimates, not post-implementation): C/RTL co-simulation PASS, bit-exact, for both ESNs. Table 22 |
| 6. On the board | KR260: the Arm core normalizes the input and sends it to the FPGA, then reads back the class | Same answers as the golden vectors? Latency, power, energy per window? | **Done** (Ronnie, board report `results/reports/board/summary.md`, 758e394): golden 64 / 64 bit-exact for both ESNs. Kernel 278.83 µs per window (RNN 278.97), 283.47–283.65 µs end to end; timing met at 100 MHz; power and energy in Tables 18 and 20 |

**Table 22.** Top-level IP (`esn_accelerator`), Vitis HLS 2026.1, xck26, 100 MHz target, 64 golden windows. From Ronnie's `results/reports/top/summary.md` (HLS estimates and co-simulation; not post-implementation, not on the board).

| | RNN | ESN a = 1/32 | ESN a = 1/64 |
|---|---|---|---|
| Model dir; leak shift k | `artifacts/rnn`; 0 | `artifacts/esn/a1-32`; 5 | `artifacts/esn/a1-64`; 6 |
| C sim and C/RTL co-sim, bit-exact vs. `golden/fixed/` | 6/6, PASS | 6/6, PASS | 6/6, PASS |
| Same class, 64 windows | 64 / 64 | 64 / 64 | 64 / 64 |
| max \|dz\| vs. float golden (limit 2e-2) | 2.9e-3 | 1.8e-3 | 3.5e-4 |
| Co-sim latency per window | 27,862 cycles = 278.6 µs | 27,862 = 278.6 µs | 27,862 = 278.6 µs |
| Estimated Fmax | 137 MHz | 137 MHz | 137 MHz |
| DSP / FF / LUT / BRAM_18K | 79 / 8,824 / 7,622 / 9 | 79 / 9,710 / 8,371 / 9 | 79 / 9,540 / 8,222 / 15 |

- **The leak costs no clock cycles:** all three models have the same latency. Only the compiled-in weight ROMs differ, which is why FF, LUT and BRAM move a little between models.
- All three use under 7% of any K26 resource (1,248 DSP, 234,240 FF, 117,120 LUT, 288 BRAM_18K).
- Per window: 278.8 µs measured on the board (kernel) vs. about 500 µs in NumPy on the laptop (Table 15), 456–459 µs on Ronnie's PC, about 14.6 ms in NumPy and 3.1–3.2 ms in C/C++ on the board's Arm A53 (Table 20).
- Post-implementation resources (Vivado, Table 20) are lower than these HLS estimates: 2 BRAM18 and about 7,000 LUT for every model.

### What the laptop checks were for

- `esn.py fxval` and the `fixedpoint.py` sweep are step 2: a rehearsal of the FPGA's arithmetic on the laptop. They showed the fixed-point version keeps the float accuracy, so the model is worth building in hardware.
- The **golden vectors** from step 3 are the answer key. In step 4 the FPGA design must reproduce them **exactly**, bit for bit (spec §6). If it doesn't, the bug is in the HLS code, not in the model, because step 2 already showed what correct looks like.
- At the end, three accuracies are compared: **float on the laptop, the fixed-point simulation, and the board**. The board's timing and resources are compared against the RNN's.

## v1.1 candidates: everything set for after the first round (2026-11-27)

The first round (v1.0) is: val pick → test → export → FPGA, for the leaky ESN at a = 1/32 and 1/64 on seed 0. None of the items below is part of it. Each will either be considered for v1.1 or called out in the report as future work. This list collects the items recorded elsewhere in this document (Q1, Table 11, Table 20, Q10a) and in Ronnie's review notes (2026-11-27); it was sent to Ronnie and Tamjid in the reply to those notes.

**Table 23.** v1.1 candidates.

| # | Item | What it would change | Where it came from |
|---|---|---|---|
| 1 | Sparse reservoir with a density parameter d (d = 1 dense, 0.5 half, …) | Fewer MACs, but only if the kernel skips the zeros; spec §2/§4 change | Q1 (b), Table 11 |
| 2 | Simple cycle reservoir (a ring with one shared weight) | New kernel and spec change; Python experiment first | Q1 (c) |
| 3 | Constant-coefficient W_res hard-wired at synthesis | A possible ESN-only hardware saving. Today both models are equal: both weight sets are compile-time constants (`weights_fixed.h`), with equal FPGA latency and resources (Ronnie, note 4) | Table 20 |
| 4 | Readout-only retraining on the device (e.g. per user) | 390 values to retrain; datapath unchanged | Table 20 |
| 5 | Refit the readout on fit + val (21 subjects, not 17) | None in hardware; reopens Q5a | Table 11 |
| 6 | Two time scales (half the neurons at a = 1/8, half at 1/64) | One shift constant per group | Table 11 |
| 7 | Separate input scaling for the acc and gyro channels | None in hardware (W_in values only) | Table 11 |
| 8 | Mean-of-states readout (val 0.887 at a = 1, vs. 0.859 for the leaky x[T] pick) | Wider accumulators and a shift at window end; spec §3 | Q10a (cancelled for v1.0) |
| 9 | Reservoir kernel speed-up (adder tree with double buffering ~95 µs; 4 neurons per cycle ~35 µs; rough estimates, not synthesized) | HLS kernel only; must stay bit-exact against `golden/fixed/` (`hls/top/golden_tb.cpp`) | Ronnie, note 7 |
| 10 | Seed study on test: seeds 0–9 per leak rate, val-picked settings, test mean ± sd, no re-picking, no exports | None in hardware (the FPGA stays on seed 0); needs `esn.py final --seed` | Ronnie, note 3; "Proposed, not decided" under the Q9 test results |
| 11 | Select settings by the 10-seed mean val acc, not seed 0's | None in hardware; changes how a setting is picked | "Proposed, not decided" under the Q9 test results |
| 12 | CPU batch throughput and peak memory, all three models (`metrics` / tracemalloc) | None in hardware; fills the "to measure" row of Table 18 | Tables 18 and 20 (moved from v1.0 to v1.1 by the user, 2026-11-28) |

- **Why the seed study (row 10) waits (decided by the user, 2026-11-27):** it changes nothing on the path to the FPGA. Steps 1–5 are done, and step 6 (the board) uses only the seed-0 exports, which exist. It would only add a spread (mean ± sd) to the reported test accuracy. Until then, the report says the ESN test numbers are from one reservoir draw (seed 0), and that the 10-seed spread on val is about ±0.02 (Table 12).
- Table 11 keeps the detail for rows 1 and 5–7 (density d, mask drawing, memory).

## Later: low-cost improvements, after the first full round (2026-11-26)

Untested ideas, kept for the round after the first full pass (val pick → test → export → FPGA). Ranked by expected payoff for the cost. Seed spread was moved into the `leakx` round.

**Table 11.** Low-cost improvements to look at after the first full round.

| Idea | Hardware change | Effort | Why it might help |
|---|---|---|---|
| Refit the readout on fit + val for the final model (21 subjects instead of 17) | none (same weights, more data) | small | More subjects usually help subject-disjoint test accuracy. Reopens Q5a (fit only). |
| Two time scales: half the neurons at a = 1/8, half at 1/64 | one shift constant per group | small | A standard reservoir trick: fast neurons follow the gait cycle, slow ones follow posture, which is where SIT/STAND get confused. |
| Separate input scaling for the acc and gyro channels | none (only W_in values change) | adds one grid dimension | The two sensors carry different information; one shared σ_in may over-drive one of them. |
| **Sparse reservoir, driven by a density parameter d** (Q1 option (b); added 2026-11-26) | Saves MACs only if the kernel skips the zeros. W_res is frozen, so the zero pattern is known at synthesis and can be hard-wired, or stored as a per-row index list. Spec §2/§4 change. | small in Python (one mask from the seed); medium in HLS | Recurrent MACs scale with d: 4,096 · d per step (d = 0.5 → 2,048; d = 0.1 → 410). Sparse reservoirs are standard in the ESN literature; whether accuracy holds here must be tested on val. |

- **Density d, defined:** the fraction of W_res entries that are nonzero.
  - d = 1 is today's dense reservoir.
  - d = 0.5 keeps a random half of the entries (drawn from the seed) and sets the rest to 0, then rescales to ρ as now.
  - Two ways to draw the mask:
    - Fixed fan-in: every neuron reads from exactly round(d · 64) others. Rows stay balanced, which suits a per-neuron hardware loop.
    - Independent: each entry is kept with probability d.
  - The density could become a grid axis, e.g. d ∈ {1, 0.5, 0.25, 0.1}.
  - The memory saving depends on how the zeros are stored: hard-wired at synthesis, about d × 8 KB of weights and nothing else; as index lists, d × 8 KB plus the indices.
- **Done:** the readout value `"final"` was renamed to `"last"` in `esn.py`, so it is not confused with the `final` stage. Older tune.json files that say `"final"` are read as `"last"`.

## Is the spec too restrictive for an ESN? (2026-11-25)

The user asked whether Ronnie's spec is restrictive at this early research stage, given that it fixes the non-leaky update. Claude's view: it is restrictive about the **model** but sensible about the **comparison**, and those two parts are worth treating differently.

**Table 10.** Which parts of the spec constrain what.

| Spec item | What kind of constraint | View |
|---|---|---|
| 6 channels, subject splits, shared norm, T = 128, test used once | fairness and the experimental protocol | Keep it. It is well done: the channel change was backed by Ronnie's ablation, and it is what makes ESN vs. RNN numbers comparable. |
| Export format, golden vectors, fixed-point types, tolerance | the hardware interface | Keep it. It is how the HLS team gets something checkable. It can grow (it already gained `leak=` and the ±32 readout type). |
| Non-leaky update (§2) | a model choice | Too narrow for an ESN on this data. |
| Readout on x[T] only (§3, PROPOSED) | a model choice | Too narrow, for the same reason. |
| Dense uniform reservoir, ρ around 1, N_h = 64 | a model choice / matched to the RNN size | A reasonable default. Fixing N_h at 64 is a deliberate match to the RNN. |

**Why non-leaky and x[T]-only are too narrow here:**
- In ESN practice the leak rate is one of the main settings to tune, along with ρ and input scaling. Lukoševičius, "A Practical Guide to Applying Echo State Networks" (2012), lists it among the most important.
- With a = 1, on a 50 Hz signal where one gait cycle is about 50 steps, the reservoir remembers only about 10–15 steps (run A's Jacobian, Table 2).
- The results show the cost: 0.637 at a = 1, 0.852 at a = 1/32 and 0.887 with the mean readout (Table 1). Run A measured the restriction.

**Why it may not be a misunderstanding:**
- A non-leaky ESN with an x[T] readout is exactly the RNN with its recurrent weights frozen: the same equation and the same HLS kernel, so the only difference is what gets trained.
- That is a clean design if the question is "what does training the recurrence buy?", and a poor one if the question is "how good can an ESN be on the FPGA?". The spec answers the first question. Which question the project is asking is still open.
- Ronnie added leak support within a day of seeing the evidence (53a62ad), and §3 is PROPOSED, so the spec is not closed.

**Fairness if the ESN gets leak and the mean readout:**
- The RNN should get the same options, or the write-up should say it didn't. A mean-pooled readout works on an RNN too, and a leaky RNN is a step toward GRU-style gating.
- Otherwise "ESN 0.887 vs. RNN 0.947" compares a tuned architecture against a fixed one in one direction only.

**Suggestion for the talk with Ronnie and Tamjid:** split the spec into a **protocol and interface** part that stays fixed (data, splits, test once, export, fixed-point types) and a **model** part whose settings are defaults that can change with evidence on val. That is how it has worked in practice; this makes it explicit. The Q8 results (Table 1) are the evidence.

The decision to reopen §2 and §3 is the user's and the team's.

## Background: the ESN structure, illustrated (2026-11-24)

The drawn version is a private artifact page: https://claude.ai/artifact/B3gAmyHoKGz8Ht1aWBvwXx. Others can't open it until it's shared from its Share menu. The figures below are text copies of the same three pictures.

**Short answer:** the ESN is one hidden layer of 64 tanh neurons, fully connected to itself. Nothing is stacked; its only depth is time. The wiring is the same as the spec's vanilla RNN. The difference is that W_in, W_res and b_res are random (seed 0) and never trained, and only W_out and b_out are fit.

### Figure 1: one time step, drawn as a network

```
 u[t]: 6 inputs              reservoir: 64 tanh neurons                 readout (trained)
                             (dense; 8 of 64 drawn)

 total_acc_x  o--.              .---- o ---- o ----.                    .--> o WALKING
 total_acc_y  o--+             /    / | \  / | \    \                   +--> o UPSTAIRS
 total_acc_z  o--+   W_in     o ---+--+--X---+--+--- o     W_out        +--> o DOWNSTAIRS
 body_gyro_x  o--+==========> |    every pair linked |  =============> +--> o SITTING
 body_gyro_y  o--+  (64x6)    o ---+--+--X---+--+--- o    (6x64)        +--> o STANDING
 body_gyro_z  o--'             \    \ | /  \ | /    /     reads x[128]  '--> o LAYING
                                '---- o ---- o ----'      only
                            each line = 2 weights (i->j, j->i)
                            each neuron also feeds itself (diagonal)
                            W_res (64x64): each neuron hears all 64
```

- Every input reaches every neuron, and every neuron reaches every neuron, itself included.
- At each step, neuron i computes `x_i[t] = tanh( Σ_j W_res[i,j]·x_j[t−1] + Σ_k W_in[i,k]·u_k[t] + b_res[i] )`, which is 64 + 6 products.

### Figure 2: the same step as matrix shapes

```
 x[t]  =  tanh(   W_res     ·  x[t-1]  +  W_in  ·  u[t]  +  b_res  )
 [64]           [64 x 64]      [64]      [64 x 6]   [6]      [64]
                 dense,                   dense
                 ρ-scaled

 cost per step:   W_res·x[t-1]   4,096 MACs
                  W_in·u[t]        384 MACs
                  b_res, tanh       64 each
                  total          4,480 MACs   (×128 = 573,440 per window)
 readout, once:   W_out·x[128]     384 MACs
```

- W_res is uniform[−1, 1], rescaled to spectral radius ρ.
- W_in is uniform[−1, 1] × σ_in, and b_res is uniform[−1, 1] × 0.1 (Q3).

### Figure 3: unrolled in time (where the "layers" are)

```
 ESN    x[0]=0 --> [x[1]] --W_res--> [x[2]] --W_res--> [x[3]] --> ... --> [x[128]] ==W_out==> z(6) --argmax--> class
                     ^                 ^                 ^                   ^
                   W_in              W_in              W_in                W_in
                   u[1]              u[2]              u[3]                u[128]
        fixed: W_in, W_res, b_res (---)      trained: W_out, b_out (===), one ridge solve

 RNN    h[0]=0 ==> [h[1]] ==W_rec==> [h[2]] ==W_rec==> [h[3]] ==> ... ==> [h[128]] ==W_out==> z(6) --argmax--> class
                     ^                 ^                 ^                   ^
                    W_x               W_x               W_x                 W_x
                   u[1]              u[2]              u[3]                u[128]
        trained: every weight (===), by backprop through time
```

- Each box is the **same** 64-neuron layer at a later step, not a new layer. Every W_res arrow is the same matrix.
- Unrolled, it looks like a 128-layer network whose layers all share their weights.
- The ESN and the RNN have the same wiring. The only difference is which arrows are learned.

### The pieces

**Table 4.** The ESN's pieces: shape, values, and how each is set.

| Piece | Shape | Values | Set by |
|---|---|---|---|
| u[t] | 6 | total_acc_xyz + body_gyro_xyz, normalized with the shared norm.json | data |
| W_in | 64×6 | uniform[−1, 1] × σ_in | fixed, seed 0 |
| W_res | 64×64 | uniform[−1, 1], rescaled to spectral radius ρ | fixed, seed 0 |
| b_res | 64 | uniform[−1, 1] × 0.1 | fixed, seed 0 |
| x[t] | 64 | tanh output in (−1, 1), from x[0] = 0 | computed each step |
| W_out, b_out | 6×64, 6 | ridge on one-hot targets, λ chosen on val | **trained (390 values)** |

4,544 fixed + 390 trained = 4,934 parameters, the same total as the RNN. Run A selected ρ 1.0, σ_in 1.0 and λ 1e2, with val accuracy 0.637.

### What the pending experiments change in these pictures

- **Leak (a < 1):** the wiring is unchanged. Inside each box, `x[t] = (1−a)·x[t−1] + a·tanh(…)` adds a direct carry from x[t−1] that skips tanh. Per neuron per step it costs one extra multiply-add, or a shift when a = 2^−k.
- **Mean-state readout:** W_out reads (1/128)·Σ x[t] instead of x[128], so in Figure 3 every box feeds the readout, not just the last one. It adds a 64-wide running sum.
- **Wider grid:** no change to the pictures; ρ, σ_in and λ just take more values.

### One neuron's arrows, labeled (from the user's sketch, 2026-11-24)

**Question:** there are 64 neurons and each one gets the 6 inputs. Is this what one time step looks like: In1t…In6t into N1, N2 … N64, with recurrent arrows into N1 from itself, N2 and N64?

**Answer:** yes, with two additions.

- **What's right:**
  - In1t…In6t are the 6 channels at time t (total_acc x/y/z, body_gyro x/y/z), so one sample is 6 numbers.
  - Every neuron gets all 6. That's W_in: 64 × 6 = 384 weights.
  - N1 gets its own value, N2's and N64's. In the full network it also gets N3…N63.
- **Addition 1:** every neuron gets recurrent arrows, not just N1. Each one gets 64 arrows (one from each neuron, itself included), so 64 × 64 = 4,096 recurrent weights (W_res).
- **Addition 2:** the recurrent arrows carry the *previous* step's values. The inputs are from time t, but the arrows between neurons deliver x[t−1].

For neuron 1 (W_in[i,k] = weight from input k to neuron i; W_res[i,j] = weight from neuron j to neuron i):

```
x1[t] = tanh( W_in[1,1]·In1[t] + … + W_in[1,6]·In6[t]                    6 input terms
            + W_res[1,1]·x1[t−1] + W_res[1,2]·x2[t−1] + … + W_res[1,64]·x64[t−1]   64 recurrent terms
            + b_res[1] )                                                  1 bias
```

Labeled version of the sketch (`-->` is a value from time t, `- ->` is a value from t−1):

```
                                 W_res[1,1]·x1[t-1]
                                    .- - -.
                                    |     v
 In1[t] --W_in[1,1]-->  +------>  [ N1 ] <- - - W_res[1,2]·x2[t-1]  - - - [ N2 ]
 In2[t] --W_in[1,2]-->  |           ^     <- - - W_res[1,64]·x64[t-1] - - [ N64 ]
 In3[t] --W_in[1,3]-->  |           |     <- - - (N3…N63 the same way)
 In4[t] --W_in[1,4]-->  +        b_res[1]
 In5[t] --W_in[1,5]-->  |
 In6[t] --W_in[1,6]-->  +
                         N2 … N64: same pattern, each with its own row of weights
```

The sketch shows one step. A window has 128 samples, so this step runs 128 times (t = 1…128) with the same weights, starting from x[0] = 0. Only after the last step does W_out turn x1[128]…x64[128] into the 6 class scores. Every arrow in the sketch is a fixed random weight; the only trained arrows are the readout's (64 neurons → 6 classes).

### The next sample: two steps unrolled (from the user's second sketch, 2026-11-24)

**Question:** is this how the second set of 6 channels comes in? The sketch has a second copy of the network, with inputs In1t1…In6t1 and arrows from N1 at t to N1 and N2 at t1.

**Answer:** yes. Sample t+1 enters the same way, through the **same W_in**, into the **same** 64 neurons.

- **The two copies are one network at two moments.** They're not two networks, so their weights are identical.
- **Drawn unrolled, the loops inside each copy go away.** The recurrence *is* the arrows between the copies. Keeping both the loops and the cross arrows would count W_res twice.
- **The arrows between copies are all-to-all.** Every neuron at t feeds every neuron at t+1 through W_res (64 × 64), not only N1 → N1 and N1 → N2.

```
   step t                                             step t+1
 In1[t] --.                                                       .-- In1[t+1]
 In2[t] --+  W_in         W_res (every neuron at t     same W_in  +-- In2[t+1]
   ...    +---->  [ N1  ] - - W_res[1,1] - - - - - - > [ N1  ] <--+      ...
 In6[t] --'       [ N2  ] - - W_res[1,2] - - - - - - ^ [ N2  ]    '-- In6[t+1]
                    ...      (to every neuron at t+1)     ...
                  [ N64 ] - - W_res[1,64]- - - - - - ^ [ N64 ]

          x[t+1] = tanh( W_res·x[t] + W_in·u[t+1] + b_res )    same W_res, W_in, b_res every step
```

The same pattern continues to t+2 … t = 128, and the readout uses only the last column. The rolled sketch and the unrolled one are the same network: each loop in the rolled sketch is a dashed arrow in the unrolled one. The illustration page has both drawn with every arrow labeled.

### How the weights are set, and how that ties into the ridge readout (2026-11-24)

**Question:** how are the weights initialized? Do they start at 0? How does that tie into the output layer, ridge or logistic?

**Answer:** nothing starts at 0 except the state x[0]. The weights get one of two treatments: the reservoir weights are random and never change, and the readout weights are computed in one step.

**1. Reservoir weights (W_in, W_res, b_res): random once, then frozen.** `reservoir_base` / `make_reservoir` in `esn.py` (Q3):

```
rng   = numpy.random.default_rng(0)        # seed 0
W_res = rng.uniform(-1, 1, (64, 64))   ->  divided by its spectral radius, then × ρ
W_in  = rng.uniform(-1, 1, (64, 6))    ->  × σ_in
b_res = rng.uniform(-1, 1, 64)         ->  × 0.1
```

- These are the final values; no training step ever touches them.
- They can't be 0. With all-zero weights every neuron would compute tanh(0) = 0 at every step, so the state would carry nothing.
- The random values are what make each neuron react differently to the input history.
- Only x[0] = 0 is zero. That's the starting state, not a weight.

**2. Readout weights (W_out, b_out): no initialization at all. Ridge computes them directly.** `ridge_prepare` / `ridge_solve` in `esn.py`:

1. Run all 6,056 fit windows through the frozen reservoir and keep each window's final state x[128]. That gives a 6056 × 64 matrix X.
2. Make one-hot targets Y (6056 × 6), for example WALKING → [1,0,0,0,0,0].
3. Solve one linear system: `W = (XᵀX + λI)⁻¹ XᵀY`, using centered X and Y so the bias isn't penalized. Then `b = mean(Y) − mean(X)·W`.

So there are no epochs, no learning rate and no starting point. It's the exact minimum of the squared error plus λ‖W‖², solved in one step, the same way a straight-line fit is solved. This only works because the reservoir is frozen: X is fixed, so the readout is a plain linear least-squares problem.

**Why ridge and not logistic regression:**

**Table 5.** Readout training: ridge (used) vs. logistic regression.

| | Ridge (used, spec §3) | Logistic regression |
|---|---|---|
| Loss | squared error to one-hot targets + λ‖W‖² | cross-entropy (+ penalty) |
| How it's solved | closed form, one linear solve | iterative (gradient steps or a solver like L-BFGS), starting from some W (often 0) |
| Settings | λ only | λ plus solver settings and iteration limit |
| Notes | fast and exact; the λ grid costs almost nothing | usually a bit better for classification; Ronnie's 0.881 val baseline is a logistic model |

Either way the prediction is the same: argmax of W_out·x[128] + b_out.

**Compared with the RNN in `python/rnn.py`:** it uses PyTorch's default initialization. `nn.RNN` and `nn.Linear` draw every weight uniformly in roughly ±1/√64 = ±0.125 (rnn.py has no custom init). Gradient descent then changes **all** of them over many epochs. In the ESN, the random draw is final for the reservoir, and the readout is solved, not trained step by step.

## Background: the leaky update, explained (2026-11-23)

### 0. Leaky vs non-leaky, the short version (2026-11-25)

**Non-leaky makes a sharp transition each step and forgets quickly. Leaky changes smoothly and remembers longer.**

**The ESN, just enough:**
- There are 64 neurons. Their values together are the state x, 64 numbers.
- At every sample (t = 1…128) the state is updated from the previous state and the new input sample.
- The weights doing this are random and fixed. Only the readout at the end is trained.
- The question is how much of the old state survives each update.

**Non-leaky (a = 1, the spec, run A):**

```
x[t] = tanh( W_res·x[t−1] + W_in·u[t] + b )
```

- The whole state is recomputed every step; nothing is kept as is.
- The old state gets in only through W_res·x[t−1], mixed with the new input and squashed by tanh.
- In run A that path shrinks old information by about 0.74× per step (diag Jacobian), so each step mostly overwrites the state with the latest input.

**Leaky (a < 1, for example a = 1/32):**

```
x̃[t] = tanh( W_res·x[t−1] + W_in·u[t] + b )     ← the same update as non-leaky (the "candidate")
x[t]  = (1−a)·x[t−1] + a·x̃[t]                   ← keep 31/32 of the old state, take 1/32 of the new
```

- The neuron moves only 1/32 of the way toward the new value each step. Most of the old state carries over unchanged, like a moving average.
- With a = 1 the second line is x[t] = x̃[t], so non-leaky is the special case a = 1.

**One neuron:** the candidate jumps from 0 to 0.8 and stays there.

**Table 6.** One neuron after its candidate jumps from 0 to 0.8: non-leaky vs. leaky (a = 1/32).

| step after the change | 1 | 32 | 100 |
|---|---|---|---|
| non-leaky x | 0.8 | 0.8 | 0.8 |
| leaky x (a = 1/32) | 0.025 | 0.51 | 0.77 |

**Memory:** how much a sample from k steps ago still counts, relative to the newest sample.

**Table 7.** How much a sample k steps back still counts: non-leaky vs. leaky.

| k steps back | 0 | 10 | 50 |
|---|---|---|---|
| non-leaky (≈ 0.74^k, run A) | 1 | 0.05 | ≈ 0 (3e-7) |
| leaky a = 1/32 ((31/32)^k) | 1 | 0.73 | 0.20 |

- Non-leaky: x[128] reflects the last 10–15 samples, about a quarter of a walking stride (about 50 samples).
- Leaky a = 1/32: x[128] still carries samples from 50+ steps back, so a couple of strides. That's what the walking classes need: val acc rose from 0.637 to 0.852.
- In RNN terms, a leaky ESN is a GRU whose update gate is fixed at a = 1/32 instead of learned.

### 1. An ESN is an RNN where you train only the last layer

- Vanilla RNN: `h[t] = tanh(W_rec·h[t−1] + W_x·u[t] + b)`, then `z = W_out·h[T] + b_out`.
- Spec ESN: `x[t] = tanh(W_res·x[t−1] + W_in·u[t] + b_res)`, then `z = W_out·x[T] + b_out`.

It's the same equation. The only difference is training:

- **RNN:** all the weights are learned by backpropagation through time (BPTT).
- **ESN:** W_res, W_in and b_res are random and frozen. The 64-neuron recurrent part (the "reservoir") is a fixed machine that turns the input sequence into a 64-number state. Only W_out and b_out are trained, by ridge regression: a linear least-squares fit, solved in one step with no epochs.

It can work because a random recurrent network, scaled well, mixes the recent inputs into many different nonlinear combinations. The readout only has to find which mix of them predicts the class. Two knobs set the scaling:

- **ρ (spectral radius)** sets how long the effect of an input stays in the state.
- **σ_in** sets how hard the input drives the neurons: small means nearly linear, large means strongly squashed by tanh.

**Why run A struggled:** the RNN *learned* a W_rec that keeps the useful history (it ended up with ρ ≈ 2.2). The ESN can't learn that. With a random W_res and ρ ≤ 1.1, the state forgets within a few steps, so x[T] reflects only the end of the window.

### 2. The leaky update, step by step

`x[t] = (1−a)·x[t−1] + a·tanh(W_res·x[t−1] + W_in·u[t] + b_res)`

1. **Compute a candidate:** `h̃[t] = tanh(W_res·x[t−1] + W_in·u[t] + b_res)`. This is exactly the non-leaky update: what the state *would* become if it were replaced completely.
2. **Move only part of the way toward it:** `x[t] = (1−a)·x[t−1] + a·h̃[t]`. Keep a fraction (1−a) of the old state and take a fraction a of the candidate.
   - **a = 1:** x[t] = h̃[t]. The old state is thrown away each step; this is the spec model and run A.
   - **a = 1/16:** each step moves the state 1/16 of the way from where it was toward the candidate.

**If you know GRUs:** it's the GRU's update gate, `h = (1−z)·h_prev + z·h̃`, except that z isn't learned or input-dependent. It's one fixed number, a, for every neuron and every step.

### 3. A one-neuron example

Start at x = 0.

- **The candidate is a steady 0.8:**
  - With a = 1, x jumps to 0.8 at once.
  - With a = ¼, x goes 0.20 → 0.35 → 0.46 → 0.55 → … and glides toward 0.8.
- **The candidate flips +0.8, −0.8, +0.8, … (a fast wiggle):**
  - With a = 1, x flips just as hard.
  - With a = 1/16, x stays near 0 with small ripples. The fast wiggle is averaged out, and only slower trends move the state.

### 4. Why this gives memory

Ignore for a moment that h̃ depends on x, and unroll the update. x[t] is then a weighted average of past candidates, where a candidate from k steps back carries weight a·(1−a)^k, fading exponentially. How fast it fades, measured at 50 steps back (about one stride):

**Table 8.** Weight left after 50 steps (about one stride), per leak rate.

| leak a | weight left after 50 steps |
|---|---|
| 1 | 0, gone after 1 step |
| 1/4 | about 0 |
| 1/16 | (15/16)^50 ≈ 4% |
| 1/32 | (31/32)^50 ≈ 20% |

So with a small a, x[T] still carries roughly the last stride or two. That's the information that separates walking, upstairs and downstairs, and it's the user's point that the states "evolve smoothly over long horizons."

**The trade-off:** if a is too small, the state becomes so sluggish that it smooths away the stride rhythm itself. That's why a is tuned on validation rather than set by hand.

### 5. How it relates to the other knobs

- **ρ:** with a leak, each step behaves like `(1−a)·I + a·W_res`, so its eigenvalues are pulled toward 1. That means slow dynamics. The `diag` eigenvalue plot shows both sets of eigenvalues.
- **Mean-state readout:** this experiment averages x[1..T] with *equal* weights over the whole window. The leak gives *exponential* weights that favour recent steps. Both are ways to let the readout see more than the last instant.

### 6. Hardware cost

`(1−a)·x + a·h̃ = x + a·(h̃ − x)`. With a = 2^−k, that's one subtract, one shift by k bits and one add per neuron per step: 64 small operations next to the 4,480 MACs.

## Q7. Framework: DECIDED (asked after the script was written)

- **Decision:** pure NumPy. The reservoir runs through the shared `metrics.forward_batch` / `forward_window` loop, and the ridge readout is a direct float64 NumPy solve. scikit-learn is used only through `metrics.py` (F1, confusion matrix), and matplotlib draws the figures.
- **Rejected:**
  - sklearn `Ridge`: same result for the same λ convention.
  - ReservoirPy: a new dependency whose conventions would need checking against the spec.
  - PyTorch: a NumPy parity issue, and no benefit, since nothing is trained by gradient.
- **Dimensions, for reference:** N_in 6 (channels), N_h 64 (reservoir), N_out 6, T 128.

**Table 9.** Q7 framework options considered.

| Framework | Pros | Cons |
|---|---|---|
| **Pure NumPy** (chosen) | Uses the team's shared `metrics.forward_batch` / `forward_window` loop, the same one behind golden vectors, timing and `rnn.py`'s parity check. No new dependency. Every step is visible and easy to mirror in C/HLS. | We write the reservoir generation and the ridge solve ourselves (about 20 lines). |
| NumPy + sklearn `Ridge` | A well-tested solver; already in `requirements.txt`. | Same result for the same λ convention, but its intercept and scaling conventions must be checked. Adds little over a 64×64 solve. |
| ReservoirPy | ESN-specific library: reservoirs, ridge and the ESP tools are built in. | New dependency. Its update rule (e.g. its leak/bias conventions), init and ridge details must be checked against the spec. The export and golden vectors still go through the shared NumPy loop, so we'd need a second parity check. |
| PyTorch | Matches `rnn.py`'s tooling; GPU possible. | Nothing is trained by gradient, so it brings no benefit. Adds a PyTorch-vs-NumPy parity issue (as RNN run A showed). BLAS paths differ across CPUs. |
