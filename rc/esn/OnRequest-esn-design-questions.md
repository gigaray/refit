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
  - `final` refuses any model other than leak 1 with the x[T] readout until `export.py` / `fixedpoint.py` support it.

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

| | Ridge (used, spec §3) | Logistic regression |
|---|---|---|
| Loss | squared error to one-hot targets + λ‖W‖² | cross-entropy (+ penalty) |
| How it's solved | closed form, one linear solve | iterative (gradient steps or a solver like L-BFGS), starting from some W (often 0) |
| Settings | λ only | λ plus solver settings and iteration limit |
| Notes | fast and exact; the λ grid costs almost nothing | usually a bit better for classification; Ronnie's 0.881 val baseline is a logistic model |

Either way the prediction is the same: argmax of W_out·x[128] + b_out.

**Compared with the RNN in `python/rnn.py`:** it uses PyTorch's default initialization. `nn.RNN` and `nn.Linear` draw every weight uniformly in roughly ±1/√64 = ±0.125 (rnn.py has no custom init). Gradient descent then changes **all** of them over many epochs. In the ESN, the random draw is final for the reservoir, and the readout is solved, not trained step by step.

## Background: the leaky update, explained (2026-11-23)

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

| Framework | Pros | Cons |
|---|---|---|
| **Pure NumPy** (chosen) | Uses the team's shared `metrics.forward_batch` / `forward_window` loop, the same one behind golden vectors, timing and `rnn.py`'s parity check. No new dependency. Every step is visible and easy to mirror in C/HLS. | We write the reservoir generation and the ridge solve ourselves (about 20 lines). |
| NumPy + sklearn `Ridge` | A well-tested solver; already in `requirements.txt`. | Same result for the same λ convention, but its intercept and scaling conventions must be checked. Adds little over a 64×64 solve. |
| ReservoirPy | ESN-specific library: reservoirs, ridge and the ESP tools are built in. | New dependency. Its update rule (e.g. its leak/bias conventions), init and ridge details must be checked against the spec. The export and golden vectors still go through the shared NumPy loop, so we'd need a second parity check. |
| PyTorch | Matches `rnn.py`'s tooling; GPU possible. | Nothing is trained by gradient, so it brings no benefit. Adds a PyTorch-vs-NumPy parity issue (as RNN run A showed). BLAS paths differ across CPUs. |
