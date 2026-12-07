"""Build the second draft (draft2) of the ReFIT final report from the current report file.

Reads report/doc/f26-AIAD-ReFIT-report.docx (never changed) and writes a NEW file,
report/doc/f26-AIAD-ReFIT-report-draft2.docx, laid out in the course's final-report sections:
  Title and authors, Abstract, 1 Introduction (motivation, 1.1 problem definition, 1.2-1.3
  background), 2 Contribution, 3 Related Works, 4 Approach and Method, 5 Experimental Results,
  6 Conclusion, 7 Future Work, Acknowledgments, References, GenAI statement,
  Appendix I (Alpha vs. Beta RNN settings), Appendix II (deliverables).
- the title block, authors, ACM notices, CCS concepts, keywords, Figure 1, the proposal's
  introduction and literature paragraphs, References and the GenAI statement are kept;
- text from the class deck (f26-AIAD-ReFIT-slides-v2f, submitted PDF) is merged in;
- yellow-highlighted notes in [brackets] where Abhi writes, cites, checks or adds an equation;
  yellow-highlighted text without brackets is a new lead-in sentence for the grading rubric;
- the data figures (make_figures.py) and the redrawn esn-anatomy diagrams (make_diagrams.py)
  from report/figures/, all at one-column width (3.3 in).
make_report_draft.py (draft1) is left as it was.

Numbers come from the committed sources: the board report (results/reports/board/summary.md),
spec/model_spec.md, rc/esn/OnRequest-esn-design-questions.md, arm/arm-tests.md,
report/OnRequest-refit-data-collected.md and hls/top/esn_top.cpp.

Usage (from the repo root):
    python report/figures/make_figures.py
    python report/figures/make_diagrams.py
    python report/doc/make_report_draft2.py          # --force to overwrite an existing draft2
Needs python-docx.
"""
import argparse
import copy
import re
import sys
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches
from docx.text.paragraph import Paragraph

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"
FIG_WIDTH = Inches(3.3)
ZERO = {"left": 0, "right": 0, "firstLine": 0}
# headings as they are in the source file
TITLES = {1: "Introduction", 2: "Preliminaries / Background", 3: "Method / System / Approach",
          4: "Evaluation / Experiments", 5: "Results / Discussion", 6: "Applications",
          7: "Future Work", 8: "Conclusion"}
# draft2 headings: source heading -> (new number, new title); 5 and 6 are removed
RETITLE = {2: ("3", "Related Works"), 3: ("4", "Approach and Method"),
           4: ("5", "Experimental Results"), 7: ("6", "Conclusion"), 8: ("7", "Future Work")}

# ============================================================== the text
# Markup: **bold**, [[note]] (a yellow-highlighted [note]), {{lead-in}} (yellow-highlighted text
# without brackets: a new sentence for the rubric, to keep, edit or drop).

ABSTRACT = (
    "We compare a leaky echo state network (ESN), a form of reservoir computing, with a vanilla "
    "recurrent neural network (RNN) of the same size for human activity recognition from raw "
    "inertial (IMU) signals, and take both from floating-point training on a PC to fixed-point "
    "inference on the FPGA of an AMD Kria KR260 board. Both models have a 64-unit state, read 6 IMU "
    "channels and classify 128-sample windows of the UCI HAR dataset into 6 activities. The ESN "
    "trains only its 390 readout values, in closed form; the RNN trains all 4,934 values by "
    "backpropagation through time. On the 2,947 test windows, the ESN reaches 0.815 and 0.791 "
    "accuracy (leak rates 1/32 and 1/64) against 0.857 for the RNN, with about 250× less "
    "training time. One Vitis HLS accelerator design runs all three models in 27,862 cycles per "
    "window (279 µs at 100 MHz), using under 7% of the device. On the board it matches a "
    "fixed-point emulation bit for bit on every test window, so accuracy does not change. It is "
    "about 11× faster than C/C++ on an Arm Cortex-A53 core of the same chip and uses about "
    "11× less energy per window (15× above idle). We also report what we found along "
    "the way: gravity is needed to tell the static postures apart, RNN training can change with "
    "the CPU it runs on, a leak of 2^−k is a shift in hardware, and Python timings and idle "
    "power can mislead a comparison.")

SEC1_TOP = [
    ("note", "[[YOU: draft2 notes. Highlighted text without brackets is new: lead-in sentences "
             "added for the grading rubric; keep, edit or drop each, then remove the highlight. "
             "The proposal's three paragraphs below are kept; update their tense (the proposal "
             "says “will”)]]"),
]

# after the proposal's motivation paragraph (deck slide 2)
SEC1_MOTIV = [
    ("p", "Robots and wearables need recurrent inference at the edge. IMU streams of gait, "
          "terrain or activity must be classified continuously, on the device. Recurrent models "
          "fit such streams, but a trained RNN learns every weight by backpropagation through "
          "time: minutes per model, many epochs, and gradients that can vanish or explode. "
          "Inference on an embedded CPU core costs time and energy. We ask whether an "
          "FPGA-accelerated reservoir can do the same work at lower cost. For scale: an IMU at "
          "50 Hz delivers one sample every 20 ms, and our accelerator processes a 128-sample "
          "window in 279 µs, about 2.2 µs per sample, or 0.01% of that budget "
          "(Section 5.9)."),
]

# after the proposal's research question (deck slide 4), then the background (deck slides 3, 5)
SEC1_PROBLEM = [
    ("p", "{{To make this question measurable, we restate it as one big question and five "
          "smaller ones.}} The big question: is a leaky ESN on an FPGA a suitable alternative to "
          "a trained RNN for edge IMU inference? Each of the five smaller questions is answered "
          "by a measurement:"),
    ("b", "**Q1.** Is UCI HAR a fair stand-in for robot IMU sensing? (Sections 1.3, 5.2 and "
          "5.12)"),
    ("b", "**Q2.** How do a leaky ESN and a vanilla RNN compare in accuracy and training cost? "
          "(Sections 5.3–5.5)"),
    ("b", "**Q3.** What does the FPGA take, and does it cost accuracy? (Sections 5.7 and 5.8)"),
    ("b", "**Q4.** How much faster is the FPGA than the Arm core on the same board? (Section "
          "5.9)"),
    ("b", "**Q5.** How much less energy does it use per inference? (Section 5.10)"),
    ("p", "The aim is to compare and contrast the two models, not to prove that reservoir "
          "computing is better. Figure 1 shows the two comparisons: the model comparison (MC) of "
          "the ESN and the RNN on x86, and the deployment comparison (DC) of the same models on "
          "the KR260's Arm core and FPGA. [[CHECK: Figure 1 holds two images; the proposal's "
          "text called the second one Figure 2]]"),
    ("fig1",),
    ("sub", "1.2", "Recurrent networks and reservoirs"),
    ("p", "{{This subsection gives the background for the rest of the report: two ways to "
          "obtain a recurrent model, and why both can run on one datapath.}} There are two ways "
          "to get a recurrent model: train every weight, or train only the readout. A vanilla RNN "
          "updates a hidden state from the input and its previous state, and a linear readout "
          "maps the final state to class scores:"),
    ("eq", "[[EQUATION (1), LaTeX from deck slide 5: RNN update, h_t = tanh(W_x u_t + W_rec "
           "h_{t−1} + b), and readout z = W_out h_T + b_out]]"),
    ("p", "Training adjusts every weight by backpropagation through time (BPTT): the gradients "
          "flow back through all 128 steps of a window, for many epochs. The gradient for W_rec "
          "sums, over all steps, products of step-to-step Jacobians, so over long windows it can "
          "vanish or explode, and training usually clips it [[CITE: BPTT; vanishing and "
          "exploding gradients]]:"),
    ("eq", "[[EQUATION (2), LaTeX from deck slide 5: BPTT gradient, ∂L/∂W_rec = "
           "Σ_{t=1}^{128} δ_t h_{t−1}ᵀ, δ_t = (W_recᵀ δ_{t+1}) ⊙ (1 − h_t²)]]"),
    ("p", "An echo state network (ESN), a form of reservoir computing, keeps the same recurrent "
          "form but draws the input weights W_in, the recurrent weights W_res and the bias b_res "
          "once, at random, and never trains them [1] [[CITE: Jaeger's ESN paper]]. Only the "
          "linear readout is trained, in one step, by ridge regression on the final states. A "
          "leaky-integrator ESN adds a leak rate a, which sets how slowly the state forgets: each "
          "neuron keeps (1 − a) of its old value:"),
    ("eq", "[[EQUATION (3), LaTeX from deck slide 5: leaky ESN update, x_t = (1 − a) x_{t−1} "
           "+ a tanh(W_in u_t + W_res x_{t−1} + b_res)]]"),
    ("p", "W_res is drawn once from a uniform distribution and scaled to a chosen spectral "
          "radius ρ, which sets how long the state remembers past inputs:"),
    ("eq", "[[EQUATION (4), LaTeX from deck slide 5: W_res = ρ W_0 / max_i |μ_i(W_0)|, "
           "W_0 ~ U(−1, 1)^{64×64}]]"),
    ("p", "With a = 1, Eq. (3) is the update of Eq. (1): a leaky ESN is an RNN whose recurrent "
          "weights are never trained (Figures 2 and 3). Unrolled over a window, it looks like a "
          "128-layer network whose layers all share their weights, and each step also carries "
          "(1 − a) of the previous state straight through. A small a makes the state change "
          "slowly, so the final state keeps information from the whole window [1]. Because the "
          "two models share a datapath, comparing them isolates the training method; that is why "
          "our baseline is a vanilla RNN and not a GRU or LSTM. Both ESNs and RNNs are universal "
          "approximators [[CITE: universal approximation for RNNs and for ESNs; background only, "
          "not tested here]]."),
    ("fig", 2, "fig_esn_network.png",
     "One time step of the leaky reservoir drawn as a network (10 of its 64 units shown): the "
     "6 inputs reach every unit through W_in, every unit feeds every unit through W_res, and "
     "only the readout W_out, which reads the final state, is trained. Adapted from "
     "ESN-Anatomy [[CITE: reference number]]."),
    ("fig", 3, "fig_unrolled.png",
     "The ESN and the RNN unrolled over the 128 steps of a window. The wiring is the same; "
     "the RNN trains every weight by backpropagation through time, the ESN only the readout. "
     "Adapted from ESN-Anatomy [[CITE: reference number]]."),
    ("sub", "1.3", "The UCI HAR data"),
    ("p", "UCI HAR [3] recorded 30 people wearing a smartphone at the waist while walking, "
          "walking upstairs, walking downstairs, sitting, standing and lying down. The raw "
          "inertial signals are sampled at 50 Hz and cut into windows of 128 samples (2.56 s) "
          "with 50% overlap. The official split has 7,352 training windows from 21 subjects and "
          "2,947 test windows from the other 9. Each window has total acceleration (total_acc), "
          "body acceleration (body_acc: total_acc with the gravity component filtered out) and "
          "angular velocity (body_gyro), each on three axes. We use the raw windows, not the "
          "dataset's 561 precomputed features, and 6 of the 9 channels, total_acc and body_gyro "
          "(Section 5.2 shows why). UCI HAR is lab data from a phone at the waist; Section 5.12 "
          "discusses how far it stands in for robot IMU sensing (Q1)."),
]

SEC2_CONTRIB = [
    ("p", "{{This project makes three kinds of contribution: measured answers to the five "
          "questions of Section 1.1, findings we did not set out to look for, and artifacts that "
          "others can reuse. What is new is not a learning algorithm but a controlled comparison: "
          "the same 64-unit datapath, trained two ways, carried from float training to bit-exact "
          "fixed-point inference on one board, with latency and energy measured against an Arm "
          "core on the same chip.}}"),
    ("sub", "2.1", "Questions answered (known unknowns)"),
    ("p", "These are the questions we knew to ask at the start."),
    ("b", "**Q1, UCI HAR as a stand-in.** UCI HAR suits IMU perception, within known limits: it "
          "is lab data from a phone at the waist, cut into windows in advance (Sections 5.2 and "
          "5.12)."),
    ("b", "**Q2, accuracy and training cost.** The leaky ESN reaches 92–95% of the RNN's "
          "test accuracy (0.815 and 0.791 against 0.857) while training 12.7× fewer values "
          "(390 against 4,934) in closed form, about 250× faster (Sections 5.4 and 5.5)."),
    ("b", "**Q3, what the FPGA takes.** One accelerator design runs all three models in 27,862 "
          "cycles per window, using 6.3% of the K26's DSP slices and at most 6.1% of its LUTs. "
          "Its outputs match the fixed-point emulation bit for bit on all 2,947 test windows, so "
          "accuracy is unchanged (Sections 5.7 and 5.8)."),
    ("b", "**Q4, speed.** On the KR260, the FPGA is about 11× faster than the same model "
          "in C/C++ on an Arm Cortex-A53 core of the same chip (279 µs against "
          "3.1–3.2 ms per window; Section 5.9)."),
    ("b", "**Q5, energy.** The FPGA uses about 11× less energy per window for the whole "
          "module, and about 15× less above idle (Section 5.10)."),
    ("sub", "2.2", "Found along the way (unknown unknowns)"),
    ("p", "These we did not set out to find; each changed the design or how we report the "
          "results. In Section 5, each subsection is tagged with the question it answers (Q1–Q5) "
          "or with “found” for these findings."),
    ("b", "**Gravity separates the static postures.** Without the gravity component, sitting, "
          "standing and lying merge into one class for any model; this changed the team's input "
          "channels (Section 5.2)."),
    ("b", "**RNN training is fragile across CPUs.** With the same code, seed and data, an RNN on "
          "body-only channels reached 35–60% test accuracy on different machines (Section "
          "5.6)."),
    ("b", "**One IP serves both models, and the leak is a shift.** An RNN is an ESN with a = 1 "
          "and trained weights, so one FPGA design runs both; a leak of a = 2^−k is a shift "
          "and adds no cycles (Sections 4.5 and 5.8)."),
    ("b", "**Timing and energy pitfalls.** NumPy timings make the ESN look 1.5–1.9× slower "
          "than the RNN, while in C/C++ the two are within 4%; and idle power dominates the "
          "board's draw, so energy per window follows latency (Sections 5.10 and 5.11)."),
    ("sub", "2.3", "What later researchers can reuse"),
    ("p", "{{For researchers who follow, the project leaves a tested path from training to the "
          "board.}} The reusable artifacts are one FPGA IP design that runs all three models, "
          "with the weights and the leak compiled in as constants; the C/C++ Arm baseline; the "
          "golden-vector and test-set tools that check every stage bit for bit; and a table of "
          "all the collected data with its sources, all in the repository (Appendix II)."),
    ("p", "{{The work behind these results: two model families and three deployed models (the "
          "RNN and ESNs with a = 1/32 and 1/64); an ESN search over 240 reservoirs with 11 "
          "regularization values each, plus 10-seed reruns; an RNN tuned over 8 configurations "
          "and cross-checked against an independent second implementation (Appendix I); one HLS "
          "accelerator verified at five stages, from Python to the board; a C/C++ Arm baseline; "
          "and measurements on three platforms, with every test window run on the board.}}"),
]

SEC3_TOP = [
    ("p", "{{This section places the project among prior work on echo state networks, their "
          "FPGA implementations and activity recognition from IMU data.}}"),
]

# after the proposal's last literature paragraph
SEC3_ADD = [
    ("p", "{{Unlike these works, we compare the ESN with a trained RNN on the same datapath and "
          "the same board, so that the difference between the two lies in training alone.}}"),
    ("note", "[[YOU: the three paragraphs above are the proposal's literature review; update "
             "their tense]]"),
    ("note", "[[CITE: related work still to add, one or two sentences each: (a) the original ESN "
             "and leaky-integrator ESNs (Jaeger); (b) other FPGA reservoir accelerators; (c) FPGA "
             "accelerators for RNNs and LSTMs; (d) deep learning on the raw UCI HAR signals, for "
             "accuracy context; (e) reservoir computing in robotics and soft robotics]]"),
]

TABLE_DIMS = [
    ["Quantity", "Value"],
    ["Input channels, N_in", "6"],
    ["State units, N_h", "64"],
    ["Classes, N_out", "6"],
    ["Steps per window, T", "128 (2.56 s)"],
    ["Parameters, all used at inference", "4,934"],
    ["Trained values: RNN / ESN", "4,934 / 390"],
    ["MACs per step", "4,480"],
    ["MACs per window, with the readout", "573,824"],
    ["tanh evaluations per window", "8,192"],
    ["Leak, ESN only (per window)", "8,192 subtract-shift-adds"],
    ["Constants in fixed point", "≈ 11.2 KB"],
]

TABLE_TYPES = [
    ["Quantity", "Type", "Conversion"],
    ["Normalized input u", "ap_fixed<16,5>", "round to nearest, on the host"],
    ["W_in, W_res, b_res (RNN: W_x, W_rec, b)", "ap_fixed<16,2>", "round + saturate, at export"],
    ["State x, tanh output", "ap_fixed<16,2>", "tanh table; leak blend (round)"],
    ["Accumulator", "ap_fixed<32,10>", "truncate, wrap: order-free"],
    ["W_out, b_out", "ap_fixed<20,6>", "round + saturate, at export"],
    ["Logits", "ap_fixed<32,10>", "truncate, wrap"],
]

SEC4 = [
    ("p", "{{This section describes the shared specification, the two models, the fixed-point "
          "design and the two hardware targets.}}"),
    ("sub", "4.1", "A shared specification"),
    ("p", "All implementations follow one model specification that the team agreed in pull "
          "requests: the ESN and the RNN in Python on x86, the C/C++ version for the Arm cores, "
          "and the Vitis HLS accelerator. Both models read 6 channels (total_acc and body_gyro, "
          "three axes each), keep a 64-unit state that starts at zero in every window, and "
          "classify a window from its final state (Table 1). The specification first used "
          "body_acc instead of total_acc; Section 5.2 shows why we changed it. Each channel is "
          "normalized with the mean and standard deviation of the fit windows only. On the board, "
          "the Arm host normalizes each window before sending it to the FPGA."),
    ("p", "The splits are subject-disjoint. Of the official training subjects, 4 (subjects 3, 5, "
          "6 and 15; 1,296 windows) are held out for validation, and the other 17 (6,056 "
          "windows) are used to fit. All hyperparameters were chosen on validation, and the test "
          "set was evaluated once per final model."),
    ("tbl", 1, "Model dimensions and cost per window (both models).", TABLE_DIMS, (2.1, 1.2)),
    ("sub", "4.2", "Vanilla RNN baseline"),
    ("p", "The RNN is PyTorch's single-layer tanh RNN with 64 hidden units and a linear readout "
          "on the final state; its two recurrent biases are merged into one for export, so it "
          "trains 4,934 values:"),
    ("eq", "[[EQUATION (5), LaTeX from deck slide 5: RNN trained values, |W_x| + |W_rec| + |b| + "
           "|W_out| + |b_out| = 384 + 4,096 + 64 + 384 + 6 = 4,934]]"),
    ("p", "It was trained with Adam on the cross-entropy loss, batch size 64, for at most 300 "
          "epochs, with early stopping on validation accuracy (patience 40, best epoch restored). "
          "Eight configurations were tuned on validation: learning rate 1e−3 or 3e−3, "
          "weight decay 0 or 1e−4, and gradient clipping at 1.0 or none. The selected one "
          "(learning rate 1e−3, no weight decay, clipping at 1.0) reached 0.935 validation "
          "accuracy at epoch 86. This committed model (Alpha) is the one exported to the Arm and "
          "the FPGA."),
    ("p", "{{To make sure the baseline is a fair one, the RNN was built twice.}} An earlier, "
          "independently written reference script (Beta) trained the same vanilla RNN with its "
          "own split and settings. Run with Alpha's channels, split, seed and training settings "
          "(Beta3-A), it reached 86.9% test accuracy on the laptop and 86.5% on a Colab Intel "
          "runtime, against 85.7% for the committed model and 87.1% for its laptop retrain: with "
          "the team's channels, the RNN gives 0.857–0.871 on three machines and two "
          "implementations. The Beta runs also exposed the fragility of Section 5.6. Appendix I "
          "compares the two sets of settings."),
    ("sub", "4.3", "Leaky echo state network"),
    ("p", "The ESN draws its fixed weights once, with NumPy's default_rng(0): W_in uniform on "
          "[−1, 1] times σ_in, b_res uniform on [−1, 1] times 0.1, and a dense "
          "W_res uniform on [−1, 1], rescaled to spectral radius ρ as in Eq. (4). None "
          "of them are trained. The leak rate is a power of two, a = 2^−k, so in fixed point "
          "the blend in Eq. (3) is a shift (Section 4.4). The readout W_out, b_out is fitted by "
          "ridge regression on one-hot targets, from the final states of the 6,056 fit windows, "
          "with the regularization λ chosen on validation. The states and targets are "
          "centered before the solve, so the bias is not penalized: each λ needs one "
          "64 × 64 linear solve, and the ESN trains 390 values:"),
    ("eq", "[[EQUATION (6), LaTeX: ridge readout on the centered final states X_c (6,056 × 64) "
           "and one-hot targets Y_c (6,056 × 6): W_out = (X_cᵀ X_c + λI)^{−1} X_cᵀ "
           "Y_c, b_out = ȳ − x̄ W_out, |W_out| + |b_out| = 384 + 6 = 390. Use this "
           "centered 64 × 64 form, not the deck's “65 × 6,056, row of 1s” form]]"),
    ("p", "Training is three steps: draw W_in and W_res once; run each fit window through the "
          "reservoir and keep its final state; fit the readout in one step. The final search "
          "crossed 8 leak rates (1 down to 1/128) with 5 spectral radii (0.5–1.1) and 6 "
          "input scales (0.1–1.9): 240 reservoirs, each with 11 values of λ from "
          "1e−6 to 1e4. Each leak rate's best setting was then rerun on 10 reservoir seeds to "
          "measure the spread. Two leak rates went forward, each with its own setting: a = 1/32 "
          "(ρ 1.0, σ_in 0.5, λ 1) and a = 1/64 (ρ 1.1, σ_in 1.5, "
          "λ 1e2). Both were fixed before the test set was used, and both are reported."),
    ("sub", "4.4", "Fixed point"),
    ("p", "For the FPGA, every quantity has a 16-bit or wider fixed-point type (Table 2), chosen "
          "on validation with a bit-accurate Python emulation of the hardware. The emulation "
          "matched AMD's ap_fixed headers on 195,000 conversions and 2,000 accumulations. Every "
          "float-to-fixed conversion rounds to nearest and saturates. The datapath truncates and "
          "wraps, so the multiply–accumulate loop needs no rounding logic and its result does "
          "not depend on the order of summation. With x̃ the tanh output, the leak blend is "
          "a shift by k:"),
    ("eq", "[[EQUATION (7), LaTeX from deck slide 10: leak as a shift, x_t = x_{t−1} + "
           "2^{−k}(x̃_t − x_{t−1}) = x_{t−1} + ((x̃_t − x_{t−1}) ≫ k), k = 5 for "
           "a = 1/32, k = 6 for a = 1/64, x̃_t = tanh(…)]]"),
    ("p", "In hardware this is x ← x + round((x̃ − x) >> k), the only rounding in the "
          "state update besides the tanh table. tanh is a lookup table with linear interpolation: "
          "513 entries over [0, 8) in steps of 2^−6, used with odd symmetry. Its largest error "
          "is 0.94 of the state's least significant bit (5.7e−5). One instance takes 4 cycles "
          "at an initiation interval of 1 and costs 318 LUT, 230 FF, 1 DSP and 1 BRAM18; the "
          "library's hls::tanh would take 87 cycles, 16,680 LUT, 11,535 FF and 8 DSP. With these "
          "types, the fixed-point model keeps the float model's class on at least 99.93% of the "
          "test windows (Section 5.7)."),
    ("tbl", 2, "Fixed-point types (ap_fixed<W,I>: W bits, I of them integer bits) and how values "
               "are converted.", TABLE_TYPES, (1.2, 0.85, 1.25)),
    ("sub", "4.5", "FPGA accelerator"),
    ("p", "One Vitis HLS design [4] serves all three models (Vitis HLS 2026.1, part "
          "xck26-sfvc784-2LV-c, 100 MHz): each model is a build of the same source with its own "
          "weights and leak shift compiled in as constants, k = 5 or 6 for the ESNs and k = 0 "
          "for the RNN, which is the ESN datapath with a = 1 and trained weights. The IP has an "
          "AXI-Lite control interface and two AXI master ports to DDR (Figure 4). For each window "
          "it reads the 768 16-bit inputs (1,536 bytes) in one burst into on-chip memory, runs "
          "the 128 recurrent steps, computes the readout, writes the 6 logits (24 bytes) back to "
          "DDR and leaves the class in an AXI-Lite register."),
    ("p", "In each step, a neuron loop pipelined at a target initiation interval of 1 computes one "
          "neuron's 70 multiply–accumulates (64 recurrent and 6 input) in parallel per "
          "iteration, followed by the 4-cycle tanh table, which is pipelined with them. A second "
          "loop over the 64 neurons then applies the leak, or for the RNN copies the new state, "
          "so the leak adds no cycles. After step 128, the readout computes 6 dot products of "
          "length 64 on 8 DSP slices in 54 cycles, and the argmax. In C/RTL co-simulation, a "
          "window takes 27,862 cycles, 278.6 µs at 100 MHz, for all three models. [[CHECK "
          "(team): the achieved initiation interval of the neuron loop and the cycles per step, "
          "from the csynth report; 27,862 cycles is far more than 128 steps of 64 cycles]]"),
    ("p", "Inference uses all 4,934 values for every model on every platform: on the FPGA as "
          "constants in the IP, on the Arm and the PC as 19.7 KB of float32 in memory. 390 is "
          "only what the ESN trains."),
    ("fig", 4, "fig_fpga_step.png",
     "One step of the leaky ESN as the FPGA IP computes it: a multiply–accumulate array, "
     "the tanh table, the leak as a shift by k, and the state fed back for the next step. "
     "After step 128, the readout gives 6 logits. Adapted from ESN-Anatomy [[CITE: reference "
     "number]]."),
    ("sub", "4.6", "Arm baseline"),
    ("p", "The same three models also run in C/C++ on one Arm Cortex-A53 core of the KR260, in "
          "float32, with the same exported weights (g++ 13.3.0, -std=c++11 -O3, aarch64, one "
          "thread, batch 1). The code is portable and not hand-optimized: it uses no NEON "
          "intrinsics. NumPy versions of both models ran on the A53 and on the PC for "
          "comparison."),
]

TABLE_MODELS = [
    ["", "ESN a = 1/32", "ESN a = 1/64", "RNN"],
    ["ρ / σ_in / λ", "1.0 / 0.5 / 1", "1.1 / 1.5 / 1e2", "trained"],
    ["Val acc, seed 0", "0.852", "0.859", "0.935"],
    ["Val acc, 10 seeds", "0.841 ± 0.017", "0.841 ± 0.019", "—"],
    ["Test acc", "0.815", "0.791", "0.857"],
    ["Test macro-F1", "0.812", "0.772", "0.855"],
]

TABLE_BOARD_ACC = [
    ["", "RNN", "ESN 1/32", "ESN 1/64"],
    ["Float (PC)", "0.8571", "0.8154", "0.7910"],
    ["FPGA (board)", "0.8571", "0.8154", "0.7910"],
    ["Same class as float, FPGA", "2,947", "2,946", "2,945"],
    ["Same class as float, Arm C/C++", "2,947", "2,947", "2,947"],
    ["FPGA vs. emulation", "bit-exact", "bit-exact", "bit-exact"],
]

TABLE_RESOURCES = [
    ["", "RNN", "ESN 1/32", "ESN 1/64"],
    ["LUT", "6,915", "6,923", "7,131"],
    ["FF", "8,436", "9,378", "9,359"],
    ["DSP", "79", "79", "79"],
    ["BRAM18", "2", "2", "2"],
    ["Setup slack (ns)", "+3.68", "+2.65", "+3.35"],
    ["Cycles / window (co-sim)", "27,862", "27,862", "27,862"],
    ["Kernel (µs, board)", "278.97", "278.83", "278.83"],
    ["End to end (µs, board)", "283.56", "283.65", "283.47"],
]

SEC5 = [
    ("p", "{{This section first describes the setup, then answers Q1–Q5 in turn together with "
          "what we found along the way; Section 5.14 returns to the big question.}}"),
    ("sub", "5.1", "Setup"),
    ("p", "We used three machines: a PC with an AMD Ryzen 7 9800X3D, which trained the committed "
          "RNN and ran the NumPy timings; a laptop with an Intel Core Ultra 5 135H, which ran the "
          "ESN search, an RNN retrain and the training-time comparison; and the KR260 board, "
          "with four Arm Cortex-A53 cores (one used) and the FPGA fabric at 100 MHz. Earlier RNN "
          "experiments also ran on Google Colab runtimes (Section 5.6). Each result is labeled by "
          "where and how it was obtained: HLS estimate, C/RTL co-simulation, post-implementation "
          "report, or board measurement."),
    ("p", "Accuracy and macro-F1 are computed on all 2,947 test windows. Agreement with the float "
          "model counts the windows whose predicted class is unchanged. Latency is the median per "
          "window at batch 1: over 1,000 runs for C/C++ on the Arm, and over 2,000 runs on the "
          "FPGA, where we report the kernel time and the end-to-end time including the data "
          "transfer. NumPy timings use float32 and one BLAS thread. Power is the whole module's "
          "draw at 5 V, read from the board's INA260 monitor (10 mW resolution) while a "
          "benchmark loops. Energy per window is power times latency, for the whole module and "
          "above idle."),
    ("p", "Each setting was chosen on validation, and the test set was evaluated once per final "
          "model. [[YOU: validation accuracy was measured in float and in the fixed-point "
          "emulation, but not on the board; word this here]]"),
    ("sub", "5.2", "Gravity separates the static postures (Q1; found)"),
    ("p", "The specification first used body_acc and body_gyro. With these, the tuned RNN reached "
          "only 0.671 on validation, and its F1 for the three static classes was 0.02–0.53 "
          "(Figure 5). Replacing body_acc with total_acc, which keeps gravity, raised validation "
          "accuracy to 0.935 and the static-class F1 to 0.86–1.00. A logistic regression on "
          "each window's channel means and standard deviations shows the same jump (0.660 to "
          "0.881), so the effect comes from the data, not the model: the direction of gravity is "
          "what tells sitting, standing and lying apart. All 9 channels gave the logistic model "
          "0.887, barely more than total_acc alone, because body_acc is total_acc minus the "
          "gravity estimate. The team changed the specification to total_acc and body_gyro, "
          "which kept N_in = 6 and every hardware interface unchanged."),
    ("fig", 5, "fig_channels.png",
     "Validation accuracy with and without the gravity component (1,296 windows; the test set "
     "was not used)."),
    ("sub", "5.3", "Choosing the leak rate (Q2)"),
    ("p", "Without a leak (a = 1), the ESN reached only 0.637 on validation. Lowering the leak "
          "rate raised validation accuracy up to a = 1/32, after which it levels off (Figure 6): "
          "1/32, 1/64 and 1/128 are tied within the spread over reservoir seeds (means 0.841, "
          "0.841 and 0.834, standard deviation about 0.02). Seed 0, on which each setting was "
          "chosen, sits 1–2.5 points above its 10-seed mean. Two other changes were each "
          "tested against a = 1: a wider grid of ρ and σ_in (0.646) and a readout on "
          "the mean state over the window (0.887). The mean-state readout would have needed 64 "
          "wider accumulators and a final shift in hardware, and changes to the shared export "
          "tools; the leak was already supported end to end, so the leak went forward."),
    ("fig", 6, "fig_leak_sweep.png",
     "Accuracy vs. leak rate a. Validation: mean ± 1 standard deviation over 10 reservoir "
     "seeds (filled) and seed 0 (open), each rate with its best ρ, σ_in and λ. "
     "Test: the two models carried forward (diamonds)."),
    ("sub", "5.4", "Accuracy: ESN vs. RNN (Q2)"),
    ("p", "On the test set, the RNN reached 0.857 (macro-F1 0.855), and the ESN 0.815 (0.812) at "
          "a = 1/32 and 0.791 (0.772) at a = 1/64 (Table 3): 92–95% of the RNN's accuracy. "
          "The non-leaky ESN of the first specification reached 0.640, so the leak adds "
          "15–18 points."),
    ("tbl", 3, "The selected models: settings and accuracy (seed 0 for the ESN).", TABLE_MODELS,
     (0.95, 0.8, 0.85, 0.7)),
    ("p", "The tuned models lost accuracy from validation to test (Figure 7): the RNN 7.8 points, "
          "the ESN 3.7 (a = 1/32) and 6.8 (a = 1/64); the non-leaky ESN did not. Since the RNN "
          "drops as much, most of the drop is likely a difference between the 4 validation "
          "subjects and the 9 test subjects. Selection may add to it for a = 1/64, whose seed 0 "
          "was 1.8 points above its seed mean and whose setting sits at the edge of the ρ "
          "grid. The 2.4-point test gap between a = 1/32 and 1/64 is one reservoir draw on one "
          "test set; on validation, the two tie across 10 seeds."),
    ("fig", 7, "fig_val_test.png", "Validation and test accuracy of the selected models."),
    ("sub", "5.5", "Training cost and stability (Q2)"),
    ("p", "The ESN trains 390 values (W_out and b_out) against the RNN's 4,934 (Figure 8). Fitting "
          "its readout needs one forward pass of the reservoir over the fit windows and one small "
          "linear solve per λ, and every λ reuses the same states. On the laptop, the "
          "ESN search took 193 s for 240 reservoirs with 11 values of λ each, about 0.8 s "
          "per reservoir. The RNN took 150–272 s per configuration, about 205 s on average "
          "(1,640 s for the 8 configurations); the selected run stopped after about 129 epochs, "
          "with its best at epoch 89. That is about 250× less time per fitted model."),
    ("p", "The RNN's training was also less stable. In the laptop retrain, the four "
          "configurations without gradient clipping ended at 0.85–0.89 validation accuracy, "
          "against 0.93–0.95 with clipping, and validation accuracy sometimes collapsed "
          "during training (0.38 at epoch 40 with learning rate 3e−3 and no clipping). "
          "Within the selected run, validation accuracy swung by up to 0.2 between epochs. The "
          "ESN has no gradients to vanish or explode; its run-to-run variation comes from the "
          "reservoir draw, about ±0.02 on validation across 10 seeds."),
    ("fig", 8, "fig_training_cost.png",
     "Training cost: values trained, and time to fit one model on the laptop (log scale; ESN: "
     "one reservoir with all 11 values of λ)."),
    ("sub", "5.6", "RNN training is fragile across machines (found)"),
    ("p", "An earlier reference script (Beta; seed 42, its own validation split, at most 30 epochs "
          "with patience 5) trained the same vanilla RNN on body-only channels on five machines. "
          "With identical code, seed and data, test accuracy ranged from 35.2% to 60.1% (Figure "
          "9). The spread followed the CPU: Intel's Math Kernel Library takes a different "
          "matrix-multiply code path on Intel and AMD processors, the float32 rounding differs, "
          "and the training amplifies it. Neither path is wrong. With all 9 channels the spread "
          "narrowed to 73.7–84.6%, and with the team's channels and settings the RNN reached "
          "85.7–87.1% on three machines and two implementations (Appendix I). The ESN's "
          "closed-form readout has no long iterative training to amplify such differences. "
          "[[CHECK: name the machines in the text or the caption?]]"),
    ("fig", 9, "fig_rnn_fragility.png",
     "Test accuracy of the same vanilla RNN on different machines. The body-only and 9-channel "
     "runs used an earlier reference script with identical code, seed and data on every "
     "machine."),
    ("sub", "5.7", "Verification and accuracy on the FPGA (Q3)"),
    ("p", "The design was verified at five stages: the float model, a bit-exact Python model of "
          "the fixed point, HLS C simulation (with g++ and with Vitis), C/RTL co-simulation of "
          "the Verilog RTL, and the board. C simulation and co-simulation compare six points "
          "with the Python fixed-point model on 64 golden windows: the compiled-in weights, the "
          "input conversion, the state after step 1, the state after 128 steps, the logits and "
          "the class. All six matched bit for bit for all three models. Against the float golden "
          "vectors, the largest logit error was 2.9e−3 for the RNN and 1.8e−3 and "
          "3.5e−4 for the ESNs (a = 1/32 and 1/64), within the specification's limit of "
          "2e−2."),
    ("p", "In the fixed-point emulation, the RNN gave the same class as float on every test "
          "window, and the ESN on 99.97% (a = 1/32, one window) and 99.93% (a = 1/64, two "
          "windows), with no change in accuracy. On the board, the FPGA's logits matched the "
          "emulation bit for bit on all 2,947 test windows for all three models, so the hardware "
          "accuracy equals the float accuracy to four decimals (Table 4). For a = 1/64, the FPGA "
          "corrects one window that float gets wrong and misses one that float gets right, so "
          "the count of correct windows is unchanged. The C/C++ version on the Arm core gave the "
          "same class as float on every window. No quantization-aware training was needed."),
    ("tbl", 4, "Test accuracy in float and on the board (2,947 windows).", TABLE_BOARD_ACC,
     (1.35, 0.65, 0.65, 0.65)),
    ("sub", "5.8", "FPGA resources and timing (Q3; found)"),
    ("p", "After implementation, each model uses 79 of the K26's 1,248 DSP slices (6.3%), 2 of "
          "its 288 BRAM18, at most 7,131 of its 117,120 LUTs (6.1%) and at most 9,378 of its "
          "234,240 flip-flops (4.0%), and meets timing at 100 MHz with 2.65–3.68 ns of setup "
          "slack; synthesis estimated a maximum clock of 137 MHz (Table 5). All three take "
          "27,862 cycles per window in co-simulation. The leak changes no cycle count, DSP or "
          "BRAM. It is a subtract, a shift by the constant k and an add per neuron, and costs "
          "0.1–3% more LUTs and about 11% more flip-flops than the RNN."),
    ("tbl", 5, "Post-implementation resources (Vivado 2026.1) and timing.", TABLE_RESOURCES,
     (1.35, 0.65, 0.65, 0.65)),
    ("sub", "5.9", "Latency (Q4)"),
    ("p", "On the board, the FPGA computes a window in 279 µs (284 µs end to end), "
          "about 11× faster than the same model in C/C++ on one A53 core (3.09–3.22 ms) "
          "and 28–53× faster than NumPy on the A53 (Figure 10). Per input sample this is "
          "2.2 µs, about 0.01% of the 20 ms between samples at 50 Hz. In C/C++ the three "
          "models take about the same time (within 4%), as their operation counts predict. The "
          "C/C++ code was compiled with -O3 but not hand-tuned, so an optimized Arm version would "
          "narrow the gap. A desktop x86 core running NumPy took 299–459 µs, close to "
          "the FPGA; its power was not measured."),
    ("fig", 10, "fig_latency.png",
     "Latency per window by platform: median at batch 1, log scale. FPGA: kernel time measured "
     "on the board."),
    ("sub", "5.10", "Energy (Q5; found)"),
    ("p", "While the FPGA ran, the module drew 3.42–3.43 W, against 3.30 W idle; while the "
          "A53 ran the C/C++ code, 3.33–3.34 W, against 3.175 W idle (Figure 12). Energy per "
          "window was 954–956 µJ on the FPGA and 10.3–10.8 mJ on the A53 for the "
          "whole module, and 33–36 µJ against 494–531 µJ above idle (Figure "
          "11): about 11× less on the FPGA for the whole module and about 15× less "
          "above idle. The module draws over 3 W at idle and only 0.12–0.16 W more while "
          "computing, so energy per window follows latency: the FPGA saves energy mostly by "
          "finishing sooner. These are per-window numbers on one board. The FPGA and Arm runs "
          "were measured on different days and setups; a second board gave the Arm values within "
          "the sensor's resolution. We do not claim a system-level energy saving."),
    ("fig", 11, "fig_energy.png", "Energy per window on the KR260: whole module and above idle."),
    ("fig", 12, "fig_power.png",
     "Module power at idle and while computing, RNN runs (the ESN runs are within 0.01 W). The "
     "two runs were measured on different days."),
    ("sub", "5.11", "NumPy timing misleads (found)"),
    ("p", "In NumPy the ESN looks 1.5–1.9× slower than the RNN (PC: 456–459 against "
          "299 µs; A53: 14.6 against 7.9 ms), yet in C/C++ the two are within 4%. The leak "
          "adds a few small operations on 64-element vectors per step. Their arithmetic is tiny, "
          "but each NumPy call has a fixed overhead: about 1.2 µs per step on the PC and "
          "53 µs on the A53, over 128 steps. These timings are inference at batch 1, as a "
          "device would run it; tuning runs batched over all windows and does not pay this "
          "overhead per window."),
    ("sub", "5.12", "Limitations"),
    ("p", "UCI HAR is a classification task on pre-cut windows, recorded in a lab from 30 people "
          "with a phone at the waist; it is neither robot data nor a control task. Each ESN is "
          "one reservoir draw (seed 0), and the spread of test accuracy over draws was not "
          "measured. Validation accuracy was not measured on the hardware. Energy is per window "
          "on one board, and the FPGA and Arm runs were measured on different days. The baseline "
          "is a vanilla RNN, chosen because it shares the ESN's datapath; gated RNNs (GRU, LSTM), "
          "which need about 3–4× more multiply–accumulates per window, were not "
          "compared. [[YOU: finalize the limitations]]"),
    ("sub", "5.13", "Applications"),
    ("note", "[[YOU: Applications. Possible points: IMU perception on robots and wearables (gait, "
             "terrain, activity); retraining for a new user or sensor, where only the 390 readout "
             "values change; several models sharing one IP design, since the RNN and the ESNs "
             "differ only in their constants]]"),
    ("p", "At 2.2 µs per input sample, the accelerator uses about 0.01% of the 20 ms between "
          "samples at 50 Hz, which leaves room for longer windows, more channels or more "
          "sensors. [[YOU: keep or drop]]"),
    ("sub", "5.14", "When is a leaky ESN on an FPGA a suitable alternative?"),
    ("p", "At inference, both models run on the same IP design at the same latency and energy, "
          "and both use all 4,934 values. The ESN's advantage is in training: 12.7× fewer "
          "trained values, about 250× less training time, a closed-form fit with nothing to "
          "diverge, and a fixed reservoir, so retraining changes only the 390 readout values. In "
          "our IP the weights are compile-time constants, so on-device retraining is future "
          "work. The RNN is 4–7 points more accurate on this task. For IMU perception at the "
          "edge, where retraining cost and predictable training matter, a leaky ESN on an FPGA is "
          "a suitable alternative to a trained RNN; it is not shown to replace one, and control "
          "was not tested."),
    ("p", "In short, we claim three things. The ESN wins every training measure: 12.7× fewer "
          "trained values (390 against 4,934), about 250× less training time, and a "
          "closed-form fit with no gradients and no epochs. Its inference cost equals the RNN's "
          "on every platform, at 4–7 points lower accuracy. On the FPGA, it runs about 11× "
          "faster and with about 11× less energy per window than on the Arm core of the same "
          "board. We do not claim control or prediction of robot dynamics (there was no robot "
          "data and no control task), a system-level energy saving (the numbers are per window "
          "on one board), or that the ESN beats a gated RNN (GRU or LSTM), which was not "
          "tested."),
    ("p", "We rate the pipeline's closeness to production as moderate to high. It is high "
          "because every step is standard practice: ridge regression and BPTT training, "
          "fixed-point arithmetic, and Vitis HLS on the K26, a production module (the KR260 is "
          "its starter kit). It is not very high because UCI HAR is lab data: a phone at the "
          "waist, 30 people, windows cut in advance. The next step is real robot data. [[YOU: "
          "Discussion wording]]"),
]

SEC_CONCL = [
    ("p", "A leaky ESN with the same 64-unit datapath as a vanilla RNN reached 92–95% of the "
          "RNN's test accuracy on UCI HAR while training 390 values in closed form, about "
          "250× faster. One FPGA IP design ran both models bit-exactly, in 279 µs per "
          "window: about 11× faster and with about 11× less energy per window than an "
          "Arm core on the same chip. The trade-off is training cost and stability against "
          "4–7 points of accuracy. To the big question of Section 1.1: for IMU perception at "
          "the edge, a leaky ESN on an FPGA is a suitable alternative to a trained RNN; it is not "
          "shown to replace one. [[YOU: closing sentence]]"),
]

SEC_FUTURE = [
    ("p", "{{Future work follows from the limitations in Section 5.12, in two steps: the next "
          "version of this study, then the steps toward real use.}}"),
    ("p", "**Next version of this study (v1.1).** The spread of test accuracy over reservoir "
          "seeds, since each ESN here is one draw; a sparse reservoir, to reduce the recurrent "
          "multiplies; and CPU batch throughput and peak memory. [[CHECK: the full v1.1 list, "
          "design .md Table 23]]"),
    ("p", "**Toward real use.** The next step is real robot data, since UCI HAR is lab data from "
          "a phone at the waist. Then: continuous streams instead of pre-cut windows; on-device "
          "readout retraining, which the ESN's 390-value closed-form fit makes cheap but our IP, "
          "with its compiled-in weights, does not yet support; idle power management, since idle "
          "power dominates the energy per window; other users and sensors; and a gated RNN (GRU "
          "or LSTM) on the FPGA, to test the comparison we do not claim."),
]

ACK = [("note", "[[YOU: acknowledgments]]")]
REFS_NOTE = [("refnote", "[[CITE: references still to add: the ESN (Jaeger); leaky-integrator "
                         "ESNs; BPTT and vanishing/exploding gradients; ridge regression; universal "
                         "approximation (background); PyTorch; NumPy; KR260 and K26 documentation; "
                         "INA260 data sheet; the human-movement and soft-robotics framing; the "
                         "related-work topics of Section 3; ESN-Anatomy, the source of Figures "
                         "2–4 (https://claude.ai/artifact/B3gAmyHoKGz8Ht1aWBvwXx)]]")]
GENAI_NOTE = [("note", "[[YOU: update the GenAI statement: this draft was prepared with Claude "
                       "(Anthropic); the current text names ChatGPT]]")]

APP1_TITLE = "APPENDIX I: ALPHA VS. BETA RNN SETTINGS"
TABLE_ALPHA_BETA = [
    ["Setting", "Alpha (team spec)", "Beta (v1.3 script)"],
    ["Channels", "total_acc + body_gyro",
     "Beta1: body_acc + body_gyro; Beta2: all 9; Beta3: total_acc + body_gyro"],
    ["Train / val subjects", "17 / 4 (val 3, 5, 6, 15)", "16 / 5 (val 1, 3, 15, 25, 27)"],
    ["Normalization", "per channel, fit-window mean and std", "same rule"],
    ["Hyperparameters", "best of 8 on validation: lr 1e−3, weight decay 0, clip 1",
     "fixed: Adam, lr 1e−3, batch 64, clip 1"],
    ["Max epochs / patience", "300 / 40", "30 / 5"],
    ["Early stop on", "validation accuracy", "validation loss"],
    ["Seed", "0", "42"],
    ["Test accuracy", "0.857", "see text"],
]
APP1 = [
    ("p", "The committed RNN baseline (Alpha) was trained with the team specification's script. "
          "An earlier, independently written reference script (Beta, v1.3) trained the same "
          "vanilla RNN; its runs are numbered in the order they were made. Beta runs use their "
          "own split and settings, so they compare with each other and not with Alpha, except "
          "Beta3-A, which uses Alpha's settings (Table 6)."),
    ("tbl", 6, "RNN settings: Alpha (the baseline on the FPGA) and Beta (the earlier reference "
               "script).", TABLE_ALPHA_BETA, (0.95, 1.15, 1.2)),
    ("p", "On a Colab Intel Broadwell runtime, Beta reached 36.5% test accuracy with body_acc and "
          "body_gyro (Beta1), 73.7% with all 9 channels (Beta2) and 76.8% with total_acc and "
          "body_gyro (Beta3). Beta3-A, the Beta script with Alpha's channels, split, seed 0, 300 "
          "epochs and patience 40, reached 86.5% on the same runtime type and 86.9% on the "
          "laptop: about 10 points above Beta3, with the same channels on the same machine type. "
          "The settings, not the channels, separate Alpha from Beta. Beta3-A is not bit-identical "
          "to Alpha but lands within about one point of it (0.857 for the committed model, 0.871 "
          "for its laptop retrain). Beta1 and Beta2 on other machines are in Figure 9 (Section "
          "5.6)."),
]

APP2_TITLE = "APPENDIX II: DELIVERABLES"
APP2 = [
    ("p", "The project produced the following deliverables."),
    ("b", "**Slide deck:** the class presentation (PDF). [[YOU: link]]"),
    ("b", "**Source code:** the GitHub repository, with the models, export tools, HLS IP, Arm "
          "baseline, tests, results and the table of collected data. [[YOU: link]]"),
    ("b", "**Video:** the KR260 running the accelerator. [[YOU: link]]"),
    ("b", "**This report.** [[YOU: link]]"),
]

# ============================================================== docx mechanics

TOKEN = re.compile(r"(\*\*.+?\*\*|\[\[.+?\]\]|\{\{.+?\}\})", re.S)

def norm(text):
    return " ".join(text.split())


class Tpl:
    """Paragraph and run formatting copied from an existing paragraph (the file has no styles)."""

    def __init__(self, p):
        el = p._p
        ppr = el.find(qn("w:pPr"))
        self.ppr = copy.deepcopy(ppr) if ppr is not None else OxmlElement("w:pPr")
        for tag in ("w:sectPr", "w:numPr"):
            for x in self.ppr.findall(qn(tag)):
                self.ppr.remove(x)
        r = el.find(qn("w:r"))
        rpr = r.find(qn("w:rPr")) if r is not None else None
        self.rpr = copy.deepcopy(rpr) if rpr is not None else None


def ppr_set(ppr, jc=None, ind=None, before=None, after=None, line=None, keep_next=None):
    if jc is not None:
        e = ppr.find(qn("w:jc"))
        if e is not None:
            e.set(qn("w:val"), jc)
    if ind is not None:
        e = ppr.find(qn("w:ind"))
        if e is not None:
            for a in ("left", "right", "firstLine", "hanging", "start", "end"):
                e.attrib.pop(qn(f"w:{a}"), None)
            for a, v in ind.items():
                e.set(qn(f"w:{a}"), str(v))
    sp = ppr.find(qn("w:spacing"))
    if sp is not None:
        for a, v in (("before", before), ("after", after), ("line", line)):
            if v is not None:
                sp.set(qn(f"w:{a}"), str(v))
    if keep_next is not None:
        e = ppr.find(qn("w:keepNext"))
        if e is not None:
            e.set(qn("w:val"), "1" if keep_next else "0")


def run(tpl, text, size=None, bold=None, highlight=False):
    r = OxmlElement("w:r")
    rpr = copy.deepcopy(tpl.rpr) if tpl.rpr is not None else OxmlElement("w:rPr")
    if size is not None:
        for tag in ("w:sz", "w:szCs"):
            e = rpr.find(qn(tag))
            if e is not None:
                e.set(qn("w:val"), str(size))
    if bold is not None:
        for tag in ("w:b", "w:bCs"):
            e = rpr.find(qn(tag))
            if e is not None:
                e.set(qn("w:val"), "1" if bold else "0")
    if highlight:
        hl = OxmlElement("w:highlight")
        hl.set(qn("w:val"), "yellow")
        anchor = None
        for tag in ("w:u", "w:effect", "w:bdr", "w:shd", "w:fitText", "w:vertAlign", "w:rtl",
                    "w:cs", "w:em", "w:lang"):
            anchor = rpr.find(qn(tag))
            if anchor is not None:
                break
        if anchor is not None:
            anchor.addprevious(hl)
        else:
            rpr.append(hl)
    r.append(rpr)
    t = OxmlElement("w:t")
    t.text = text
    t.set(XML_SPACE, "preserve")
    r.append(t)
    return r


def add_runs(p, tpl, text, size=None):
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            p.append(run(tpl, part[2:-2], size=size, bold=True))
        elif part.startswith("[[") and part.endswith("]]"):
            p.append(run(tpl, "[" + part[2:-2] + "]", size=size, highlight=True))
        elif part.startswith("{{") and part.endswith("}}"):
            p.append(run(tpl, part[2:-2], size=size, highlight=True))
        else:
            p.append(run(tpl, part, size=size))


def para(tpl, text="", size=None, **fmt):
    p = OxmlElement("w:p")
    ppr = copy.deepcopy(tpl.ppr)
    ppr_set(ppr, **fmt)
    p.append(ppr)
    if text:
        add_runs(p, tpl, text, size=size)
    return p


class Builder:
    def __init__(self, doc, figdir, t_body, t_sub, t_ref, fig1):
        self.doc, self.figdir = doc, figdir
        self.body = doc._body
        self.t_body, self.t_sub, self.t_ref = t_body, t_sub, t_ref
        self.fig1 = fig1
        self.body_sect = doc.element.body.find(qn("w:sectPr"))
        self.first_wide = True
        self.missing = []
        self.counts = {"fig": 0, "tbl": 0, "wide": 0}

    def caption(self, label, text, table=False):
        p = para(self.t_body, jc="center", ind=ZERO, before=160 if table else 60,
                 after=60 if table else 200, keep_next=table)
        p.append(run(self.t_body, label + " ", size=16, bold=True))
        add_runs(p, self.t_body, text, size=16)
        return p

    def picture(self, path):
        p = para(self.t_body, jc="center", ind=ZERO, before=120, after=0, keep_next=True)
        Paragraph(p, self.body).add_run().add_picture(str(path), width=FIG_WIDTH)
        return p

    def table(self, rows, widths):
        t = self.doc.add_table(rows=len(rows), cols=len(rows[0]))
        tbl = t._tbl
        tbl.getparent().remove(tbl)
        tblPr = tbl.tblPr
        for tag in ("w:jc", "w:tblBorders", "w:tblLayout"):
            for e in tblPr.findall(qn(tag)):
                tblPr.remove(e)
        tblW = tblPr.find(qn("w:tblW"))
        if tblW is None:
            tblW = OxmlElement("w:tblW")
            tblPr.insert(0, tblW)
        tblW.set(qn("w:w"), str(int(sum(widths) * 1440)))
        tblW.set(qn("w:type"), "dxa")
        jc = OxmlElement("w:jc")
        jc.set(qn("w:val"), "center")
        borders = OxmlElement("w:tblBorders")
        for side in ("top", "bottom"):
            b = OxmlElement(f"w:{side}")
            for a, v in (("val", "single"), ("sz", "8"), ("space", "0"), ("color", "000000")):
                b.set(qn(f"w:{a}"), v)
            borders.append(b)
        layout = OxmlElement("w:tblLayout")
        layout.set(qn("w:type"), "fixed")
        tblW.addnext(jc)
        jc.addnext(borders)
        borders.addnext(layout)
        for gc, w in zip(tbl.tblGrid.findall(qn("w:gridCol")), widths):
            gc.set(qn("w:w"), str(int(w * 1440)))
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                cell = t.cell(i, j)
                cell.width = Inches(widths[j])
                p = cell.paragraphs[0]._p
                old = p.find(qn("w:pPr"))
                if old is not None:
                    p.remove(old)
                ppr = copy.deepcopy(self.t_body.ppr)
                ppr_set(ppr, jc="left" if j == 0 else "center", ind=ZERO, before=20, after=20,
                        line=240)
                p.insert(0, ppr)
                if val:
                    p.append(run(self.t_body, val, size=15, bold=(i == 0)))
                if i == 0:
                    tcPr = cell._tc.get_or_add_tcPr()
                    bd = OxmlElement("w:tcBorders")
                    b = OxmlElement("w:bottom")
                    for a, v in (("val", "single"), ("sz", "4"), ("space", "0"),
                                 ("color", "000000")):
                        b.set(qn(f"w:{a}"), v)
                    bd.append(b)
                    tcW = tcPr.find(qn("w:tcW"))
                    if tcW is not None:
                        tcW.addnext(bd)
                    else:
                        tcPr.insert(0, bd)
        return tbl

    def sect_para(self, one_col):
        p = para(self.t_body, ind=ZERO, before=0, after=0)
        s = copy.deepcopy(self.body_sect)
        if not self.first_wide or one_col:
            for tag in ("w:pgNumType", "w:titlePg"):
                for e in s.findall(qn(tag)):
                    s.remove(e)
        if one_col:
            cols = s.find(qn("w:cols"))
            new = OxmlElement("w:cols")
            new.set(qn("w:num"), "1")
            new.set(qn("w:space"), "720")
            if cols is not None:
                cols.addprevious(new)
                s.remove(cols)
            else:
                s.append(new)
        p.find(qn("w:pPr")).append(s)
        return p

    def wide(self, items):
        out = [self.sect_para(one_col=False)]
        self.first_wide = False
        for n, src, cap in items:
            out.append(para(self.t_body, f"[[FIGURE, full page width: paste the screenshot of "
                                         f"{src} here]]", jc="center", ind=ZERO, before=200,
                            after=0, keep_next=True))
            out.append(self.caption(f"Figure {n}:", cap))
            self.counts["wide"] += 1
        out.append(self.sect_para(one_col=True))
        return out

    def render(self, b):
        kind = b[0]
        if kind == "p":
            return [para(self.t_body, b[1])]
        if kind == "b":
            return [para(self.t_body, "• " + b[1], ind={"left": 240, "right": 0,
                                                             "hanging": 180})]
        if kind == "eq":
            return [para(self.t_body, b[1], jc="center", ind=ZERO, before=80, after=80)]
        if kind == "note":
            return [para(self.t_body, b[1], ind=ZERO)]
        if kind == "refnote":
            return [para(self.t_ref, b[1])]
        if kind == "sub":
            return [para(self.t_sub, f"{b[1]} {b[2]}", ind=ZERO)]
        if kind == "fig":
            n, fname, cap = b[1:]
            path = self.figdir / fname
            self.counts["fig"] += 1
            if path.exists():
                first = self.picture(path)
            else:
                self.missing.append(fname)
                first = para(self.t_body, f"[[FIGURE: {fname} not found; run "
                                          f"python report/figures/make_figures.py or make_diagrams.py, then rebuild "
                                          f"this draft]]", jc="center", ind=ZERO, keep_next=True)
            return [first, self.caption(f"Figure {n}:", cap)]
        if kind == "tbl":
            n, cap, rows, widths = b[1:]
            self.counts["tbl"] += 1
            return [self.caption(f"Table {n}:", cap, table=True), self.table(rows, widths),
                    para(self.t_body, ind=ZERO, before=0, after=80)]
        if kind == "wide":
            return self.wide(b[1])
        if kind == "fig1":
            return [e for e in self.fig1 if e is not None]
        raise ValueError(f"unknown block {kind!r}")

    def insert_after(self, anchor, blocks):
        cur = anchor
        for b in blocks:
            for el in self.render(b):
                cur.addnext(el)
                cur = el
        return cur


def between(a, b):
    out, el = [], a.getnext()
    while el is not None and el is not b:
        out.append(el)
        el = el.getnext()
    if el is None:
        raise SystemExit("report structure not as expected (a heading is out of order); nothing "
                         "written")
    return out


def text_of(el):
    return norm("".join(t.text or "" for t in el.iter(qn("w:t"))))




def strip_ids(el):
    """Remove bookmarks and Word paragraph ids from a copied paragraph."""
    for tag in ("w:bookmarkStart", "w:bookmarkEnd"):
        for e in list(el.iter(qn(tag))):
            e.getparent().remove(e)
    for e in el.iter():
        for a in list(e.attrib):
            if "paraId" in a or "textId" in a:
                del e.attrib[a]
    return el


def set_run_text(r, text):
    ts = list(r.iter(qn("w:t")))
    ts[0].text = text
    ts[0].set(XML_SPACE, "preserve")
    for t in ts[1:]:
        t.getparent().remove(t)


def run_text(r):
    return "".join(t.text or "" for t in r.iter(qn("w:t")))


def retitle(p_el, num, title):
    """Numbered heading: keep the number run, the space runs and the formatting; replace the
    number and the title, and drop any further title runs."""
    runs = [r for r in p_el.iter(qn("w:r")) if r.find(qn("w:t")) is not None]
    idx = [i for i, r in enumerate(runs) if run_text(r).strip()]
    if len(idx) < 2:
        sys.exit(f"heading {text_of(p_el)!r} is not number + title; nothing written")
    set_run_text(runs[idx[0]], num)
    set_run_text(runs[idx[1]], title)
    for r in runs[idx[1] + 1:]:
        r.getparent().remove(r)
    return p_el


def plain_heading(src_el, title):
    """A copy of an unnumbered heading (ACKNOWLEDGMENTS) with new text."""
    el = strip_ids(copy.deepcopy(src_el))
    runs = [r for r in el.iter(qn("w:r")) if r.find(qn("w:t")) is not None]
    set_run_text(runs[0], title)
    for r in runs[1:]:
        r.getparent().remove(r)
    return el


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default=str(HERE / "f26-AIAD-ReFIT-report.docx"))
    ap.add_argument("--out", default=str(HERE / "f26-AIAD-ReFIT-report-draft2.docx"))
    ap.add_argument("--figdir", default=str(HERE.parent / "figures"))
    ap.add_argument("--force", action="store_true", help="overwrite --out if it exists")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    if src.resolve() == out.resolve():
        sys.exit("refusing: --out must differ from --src (the report file is never changed)")
    if out.name.endswith("draft1.docx"):
        sys.exit("refusing: --out is draft1, which holds Abhi's edits")
    if out.exists() and not a.force:
        sys.exit(f"refusing: {out} exists; pass --force to overwrite")

    doc = Document(str(src))
    print(f"read {src.name}: {len(doc.paragraphs)} paragraphs", flush=True)

    def find(pred, what):
        hits = [p for p in doc.paragraphs if pred(norm(p.text))]
        if len(hits) != 1:
            sys.exit(f"expected one paragraph for {what!r}, found {len(hits)}; nothing written")
        return hits[0]

    heads = {n: find(lambda t, n=n: t.startswith(str(n)) and t.endswith(TITLES[n]),
                     f"{n} {TITLES[n]}") for n in TITLES}
    p_abs = find(lambda t: t.startswith("This project explores FPGA-accelerated"), "abstract")
    p_absnote = find(lambda t: "will be revised for the final report" in t, "abstract note")
    p_motiv = find(lambda t: t.startswith("Our motivation is based"), "motivation paragraph")
    p_rq_sub = find(lambda t: t.startswith("Research question"), "Research question heading")
    p_rq = find(lambda t: t.startswith("How do Reservoir Computing"), "research question")
    p_bg_last = find(lambda t: t.startswith("For a reproducible first application"),
                     "last background paragraph")
    p_mc_sub = find(lambda t: t == "Model Comparison (MC)", "Model Comparison (MC)")
    p_body = find(lambda t: t.startswith("Time-series inference is important"),
                  "first Introduction paragraph")
    p_fig_cap = find(lambda t: "Model Comparison and Deployment Comparison" in t,
                     "Figure 1 caption")
    p_ack = find(lambda t: t == "ACKNOWLEDGMENTS", "ACKNOWLEDGMENTS")
    p_refs = find(lambda t: t == "REFERENCES", "REFERENCES")
    p_ref1 = find(lambda t: t.startswith("[1]"), "reference [1]")
    p_ref6 = find(lambda t: t.startswith("[6]"), "reference [6]")
    p_genai = find(lambda t: t.startswith("The core experiments"), "GenAI statement")

    # sections 5-8 and the acknowledgments must still be empty (nothing written there by hand)
    order = [heads[5]._p, heads[6]._p, heads[7]._p, heads[8]._p, p_ack._p, p_refs._p]
    for a_el, b_el in zip(order, order[1:]):
        for el in between(a_el, b_el):
            if text_of(el):
                sys.exit(f"{text_of(a_el)!r} already has text; nothing written")

    t_body, t_sub, t_ref = Tpl(p_body), Tpl(p_mc_sub), Tpl(p_ref1)
    t_abs = Tpl(p_abs)

    fig_cap = p_fig_cap._p
    fig_img = fig_cap.getprevious()
    if fig_img is None or fig_img.find(".//" + qn("w:drawing")) is None:
        fig_img = None

    # ranges to replace: sections 3, 4, 5-8 and the acknowledgments
    ranges = [between(heads[3]._p, heads[4]._p), between(heads[4]._p, heads[5]._p)]
    ranges += [between(x, y) for x, y in zip(order, order[1:])]
    keep = [e for e in (fig_img, fig_cap) if e is not None]
    for rng in ranges:
        for el in rng:
            if any(el is k for k in keep):
                continue
            if el.find(".//" + qn("w:sectPr")) is not None or el.tag == qn("w:sectPr"):
                sys.exit("a section break lies inside a range to replace; nothing written")
    for el in keep:
        el.getparent().remove(el)
    for rng in ranges:
        for el in rng:
            if not any(el is k for k in keep) and el.getparent() is not None:
                el.getparent().remove(el)

    # headings: "5 Results / Discussion" and "6 Applications" go (their content moves into the
    # new section 5); the others are renumbered and retitled; "2 Contribution" is new
    new_h2 = retitle(strip_ids(copy.deepcopy(heads[1]._p)), "2", "Contribution")
    for n in (5, 6):
        heads[n]._p.getparent().remove(heads[n]._p)
    for n, (num, title) in RETITLE.items():
        retitle(heads[n]._p, num, title)

    bld = Builder(doc, Path(a.figdir), t_body, t_sub, t_ref, [fig_img, fig_cap])

    # Abstract
    for child in list(p_abs._p):
        if child.tag != qn("w:pPr"):
            p_abs._p.remove(child)
    add_runs(p_abs._p, t_abs, ABSTRACT)
    p_absnote._p.getparent().remove(p_absnote._p)

    # 1 Introduction: motivation, 1.1 problem definition, 1.2-1.3 background
    bld.insert_after(heads[1]._p, SEC1_TOP)
    bld.insert_after(p_motiv._p, SEC1_MOTIV)
    new_rq = para(t_sub, "1.1 Problem definition", ind=ZERO)
    p_rq_sub._p.addprevious(new_rq)
    p_rq_sub._p.getparent().remove(p_rq_sub._p)
    end1 = bld.insert_after(p_rq._p, SEC1_PROBLEM)
    print("  sections: 1", flush=True)

    # 2 Contribution (new heading, before the old background heading)
    end1.addnext(new_h2)
    bld.insert_after(new_h2, SEC2_CONTRIB)
    print("  sections: 2", flush=True)

    # 3 Related Works: the proposal's literature paragraphs
    bld.insert_after(heads[2]._p, SEC3_TOP)
    bld.insert_after(p_bg_last._p, SEC3_ADD)
    print("  sections: 3", flush=True)

    # 4-7, acknowledgments, references, GenAI
    for label, anchor, blocks in (("4", heads[3], SEC4), ("5", heads[4], SEC5),
                                  ("6", heads[7], SEC_CONCL), ("7", heads[8], SEC_FUTURE)):
        bld.insert_after(anchor._p, blocks)
        print(f"  sections: {label}", flush=True)
    bld.insert_after(p_ack._p, ACK)
    bld.insert_after(p_ref6._p, REFS_NOTE)
    end_g = bld.insert_after(p_genai._p, GENAI_NOTE)

    # Appendices I and II after the GenAI statement
    h_app1 = plain_heading(p_ack._p, APP1_TITLE)
    end_g.addnext(h_app1)
    end_a1 = bld.insert_after(h_app1, APP1)
    h_app2 = plain_heading(p_ack._p, APP2_TITLE)
    end_a1.addnext(h_app2)
    bld.insert_after(h_app2, APP2)
    print("  appendices: I, II", flush=True)

    # Page numbering restarts and first-page headers belong only to the first body section.
    if not bld.first_wide:
        for tag in ("w:pgNumType", "w:titlePg"):
            for e in bld.body_sect.findall(qn(tag)):
                bld.body_sect.remove(e)

    doc.save(str(out))

    # self-check: reopen, print the outline and the counts
    chk = Document(str(out))
    xml = chk.element.body
    hl = list(xml.iter(qn("w:highlight")))
    hl_yellow = sum(1 for e in hl if e.get(qn("w:val")) == "yellow")
    texts = [norm(p.text) for p in chk.paragraphs]
    print(f"\nwrote {out}\noutline:")
    want = ["1 Introduction", "2 Contribution", "3 Related Works", "4 Approach and Method",
            "5 Experimental Results", "6 Conclusion", "7 Future Work"]
    found = []
    for t in texts:
        if t in want or t in ("ACKNOWLEDGMENTS", "REFERENCES", "GenAI Statement", APP1_TITLE,
                              APP2_TITLE):
            found.append(t)
            print(f"  {t}")
        elif re.match(r"^\d+\.\d+ ", t):
            print(f"    {t}")
    missing = [w for w in want if w not in found]
    eqs = sum(1 for t in texts if t.startswith("[EQUATION"))
    print(f"  paragraphs {len(chk.paragraphs)}, tables {len(chk.tables)}, "
          f"pictures {len(chk.inline_shapes)}, yellow-highlighted runs {hl_yellow}, "
          f"equation placeholders {eqs}")
    print(f"  data figures {bld.counts['fig']}, tables {bld.counts['tbl']}, "
          f"full-width placeholders {bld.counts['wide']}")
    if bld.missing:
        print(f"  MISSING figures (placeholders inserted): {', '.join(bld.missing)}")
    if missing:
        print(f"  MISSING headings: {', '.join(missing)}")
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
