# ReFIT: Reservoir-based FPGA Inference for Time-series

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25114405.svg)](https://doi.org/10.5281/zenodo.25114405)

ReFIT compares an **echo state network** (ESN, a reservoir computing model) with a **vanilla RNN** for
human-activity recognition from IMU data, and runs the ESN as a fixed-point Vitis HLS accelerator on the
**AMD Kria KR260**. The question is how the two models compare in accuracy and inference cost, and what an
FPGA implementation of the reservoir costs and gains next to the board's Arm cores.

Group project for MECPS 295 (AI Accelerator Design), Fall 2026, UC Irvine.
Team: Abhijit Rao, Tamjid Khan, Ronnie Yin.

## Results so far

As of 2026-11-29. The project ends Dec 11; every number is labeled with where it comes from.

| Result | RNN | ESN, leak 1/32 | ESN, leak 1/64 | Source |
|---|---|---|---|---|
| Test accuracy (macro-F1), evaluated once | 0.857 (0.855) | 0.815 (0.812) | 0.791 (0.772) | x86, [results/mc/](results/mc/) |
| Validation accuracy | 0.935 | 0.852 | 0.859 | x86; validation picked leak 1/64 |
| Trained parameters | 4,934 | 390 (readout only) | 390 (readout only) | all: 573,440 MACs per 128-step window |
| Fixed point vs. float, same class on test | 100% | 99.97% | 99.93% | [results/numerics/](results/numerics/) |
| FPGA vs. golden vectors (64 windows) | bit-exact | bit-exact | bit-exact | C simulation, C/RTL co-simulation and the board |
| Test accuracy measured on the FPGA / C++ Arm (all 2,947 windows) | 0.857 / 0.857 | 0.815 / 0.815 | 0.791 / 0.791 | KR260 board; FPGA bit-exact vs. the fixed-point model on every window, [section 5](results/reports/board/summary.md) |
| FPGA latency per window, kernel / end to end | 279.0 / 283.6 µs | 278.8 / 283.7 µs | 278.8 / 283.5 µs | KR260 board, 100 MHz, [results/reports/board/](results/reports/board/summary.md) |
| C++ RC-ARM on the KR260's Cortex-A53, 1 core (`-O3`) | 3,191 µs | 3,087 µs | 3,219 µs | team KR260 board, [arm/arm-tests.md](arm/arm-tests.md) (64 golden windows × 1,000 runs) |
| NumPy on the KR260's Cortex-A53, 1 core | 7,911 µs | 14,646 µs | 14,569 µs | KR260 board |
| NumPy on a Ryzen 7 9800X3D, 1 thread | 299 µs | 456 µs | 459 µs | PC, [results/mc/](results/mc/) |
| FPGA resources (LUT / FF; all 2 BRAM18, 79 DSP) | 6,915 / 8,436 | 6,923 / 9,378 | 7,131 / 9,359 | Vivado 2026.1 post-route, `xck26-sfvc784-2LV-c` |
| Energy per window, whole SOM at 5 V: FPGA / C++ Arm | 954 µJ / 10.6 mJ | 954 µJ / 10.3 mJ | 956 µJ / 10.8 mJ | KR260 power monitor (INA260), [sections 3 and 6](results/reports/board/summary.md); RNN in NumPy on the Arm: 27.6 mJ |
| Energy per window above idle: FPGA / C++ Arm | 33 / 494 µJ | 33 / 510 µJ | 36 / 531 µJ | same; the team board's C++ Arm run agrees within the sensor's resolution |

The FPGA costs the same for all three models: the leak is a shift that adds no cycles, and the weights are
compiled into the bitstream. ESN test numbers come from one reservoir draw (seed 0); over 10 seeds, the two
leak rates tie on validation (0.841 ± 0.02). The C++ Arm baseline (RC-ARM, [`arm/`](arm/)) gives the same classes as
float on every test window; the FPGA kernel is about 11× faster than it and uses about 11× less energy per window
(whole SOM; about 15× less above idle).

## How it works

```mermaid
flowchart LR
    A["UCI-HAR windows<br/>128 steps x 6 channels"] --> B["Train on x86<br/>python/rnn.py · rc/esn/esn.py"]
    B --> C["Export<br/>python/export.py"]
    C --> D["Weights + golden vectors<br/>artifacts/"]
    D --> E["HLS accelerator<br/>hls/top + readout + tanh LUT"]
    E --> F["Vivado block design<br/>vivado/"]
    F --> G["Kria app on the KR260<br/>board/"]
    D -. "bit-exact check" .-> E
    D -. "bit-exact check" .-> G
```

- **Data:** UCI-HAR raw inertial windows, 6 channels (total acceleration xyz, gyroscope xyz), 6 classes,
  subject-disjoint splits: fit 6,056 / validation 1,296 (subjects 3, 5, 6, 15) / official test 2,947.
- **Models:** 64 hidden units, 6 inputs, readout on the final state.

  ```text
  RNN:  h[t] = tanh(W_rec h[t-1] + W_x u[t] + b)                      all weights trained
  ESN:  x[t] = (1 - a) x[t-1] + a tanh(W_res x[t-1] + W_in u[t] + b)  only the readout is trained (ridge)
        z = W_out x[T] + b_out,  class = argmax(z)                    leak rate a = 1/32 or 1/64 (a shift in hardware)
  ```

- **Fixed point:** 16-bit inputs, weights and state; 20-bit readout weights; 32-bit accumulator; tanh from
  a 513-entry lookup table with linear interpolation (4 cycles, under 1 LSB error).
  [python/fixedpoint.py](python/fixedpoint.py) emulates the hardware arithmetic exactly, and every
  hardware stage is checked against the golden vectors it produces.
- **Hardware:** one HLS IP (`esn_accelerator`) with an AXI-Lite control port and AXI master ports to DDR,
  clocked at 100 MHz. The Arm host writes a window to a DMA buffer, starts the IP and reads back the logits
  and class.

The shared contract (splits, dimensions, weight layout, number formats, error tolerances) is
[spec/model_spec.md](spec/model_spec.md), including the leaky ESN (a = 2^-k) added after the proposal.

## Repository layout

| Path | Contents | Owner |
|---|---|---|
| [`spec/`](spec/) | Shared model contract | all |
| [`python/`](python/) | Shared data loader, metrics and export; RNN training (`rnn.py`); fixed-point emulation (`fixedpoint.py`); tanh study; model comparison (`mc_compare.py`); ESN checks (`esn_landing.py`); tests | Ronnie (shared modules: all) |
| [`rc/`](rc/) | ESN training (`esn/esn.py`), reference RNN experiments (`ref_rnn4rc/`), parity check | Abhijit |
| [`artifacts/`](artifacts/) | Exported weights, normalization constants, golden test vectors | all |
| [`hls/common/`](hls/common/) | Fixed-point types and the tanh lookup table | all |
| [`hls/readout/`](hls/readout/) | Readout kernel, testbench and synthesis reports | Ronnie |
| [`hls/top/`](hls/top/) | Top-level accelerator IP (reservoir currently inside it), golden testbench | Tamjid |
| [`vivado/`](vivado/) | Block design and bitstream scripts | Tamjid |
| [`board/`](board/) | Kria app sources and on-board test, timing and power scripts | Ronnie |
| [`arm/`](arm/) | RC-ARM: C++ ESN for the KR260 Arm cores, with a golden test and a benchmark | Tamjid |
| [`host/`](host/) | Host driver for the FPGA accelerator: a draft, not tested on the board (the tested path is [`board/`](board/)) | Tamjid |
| [`results/`](results/) | Model comparison, numerics studies, synthesis and board reports | all |
| [`docs/`](docs/) | Board walkthrough, HLS build notes, deployment plan | all |
| [`scripts/`](scripts/) | Dataset download | all |

All tool output goes to `build/`, which is git-ignored, as is the dataset in `data/`.

## Getting started

Python 3.12:

```bash
# Windows (PowerShell): py -3.12 -m venv .venv ; .venv\Scripts\Activate.ps1
# Linux / macOS:        python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/get_data.py          # downloads UCI-HAR (~60 MB) into data/ and verifies it
python -m pytest -q python/tests    # unit tests
```

Reproducing the x86 results:

| Command | Does |
|---|---|
| `python python/rnn.py tune` | RNN hyperparameter grid, validation only |
| `python python/rnn.py final` | Trains the chosen RNN and evaluates the test set once (refuses a second run without `--force`) |
| `python rc/esn/esn.py tune --out DIR` | ESN reservoir grid, validation only (see the script header for `diag` / `final`) |
| `python python/export.py rnn` | Re-exports `artifacts/rnn/` (headers, `weights.bin`, golden vectors) from `weights.npz` |
| `python python/mc_compare.py` | RNN and both ESNs: accuracy, F1, confusion matrices, parameters, MACs, latency → `results/mc/` |
| `python python/fixedpoint.py --model esn/a1-64` | Fixed-point format sweep (`rnn`, `esn/a1-32`, `esn/a1-64`) → `results/numerics/` |
| `python python/esn_landing.py --model esn/a1-64 [--vitis]` | Every check that depends on an exported ESN, in one run |

Hardware:

- **HLS (Vitis 2026.1):** `vitis-run --mode hls --tcl run_hls.tcl` in `hls/common/test/` or `hls/readout/`,
  and `run_golden.tcl` in `hls/top/` for the end-to-end golden check. The RNN is the default model; set
  `REFIT_MODEL_DIR=<repo>/artifacts/esn/a1-64` (or `esn/a1-32`) for an ESN. Each folder's README has a g++
  command that runs the same testbench without Vitis.
- **Arm (RC-ARM):** `make test-golden` in `arm/` (`MODEL=../artifacts/esn/a1-32` or `../artifacts/rnn` for the
  others); `make arm` cross-compiles for the KR260.
- **KR260:** set up the board with [docs/kr260_walkthrough.md](docs/kr260_walkthrough.md), then load and
  test the accelerator with [board/README.md](board/README.md) (bit-exact check, latency, power).

## Toolchain notes

- **AMD Vitis / Vivado 2026.1** (not 2026.1.1). The free Vivado Basic Tier and Vitis HLS licenses
  (node-locked, generated on AMD's site) cover the K26 (`xck26-sfvc784-2LV-c`). Install Vitis with the
  *Zynq UltraScale+ MPSoCs* and *Kria SOMs and Starter Kits* devices.
- Use `vitis-run --mode hls --tcl <script>.tcl`; the old `vitis_hls` command is gone in 2026.1.
- Keep the tools, the repo and any g++ install in paths **without spaces**; Vitis and the GNU linker fail
  on them.
- Without Vitis, the HLS C++ compiles with any C++17 g++/clang++ plus AMD's open-source
  [`ap_fixed` headers](https://github.com/Xilinx/HLS_arbitrary_Precision_Types) (`-isystem <clone>/include`).
- The UCI EECS servers have a licensed Vitis 2023.1 only; label any result from them with that version.

More detail: [docs/hls_build_instructions.md](docs/hls_build_instructions.md).

## Contributing

- Work on a branch (`<name>/<topic>`) and open a pull request into `main`.
- Changes to `spec/model_spec.md` need agreement from all three members.
- Tune on validation only; the test set is evaluated once per final model.
- Label every reported number with the tool version, part, clock, and whether it is an HLS estimate, a
  post-implementation report, or a board measurement.

Background and project plan: [FPGA_RC_Project_Context_v3a.md](FPGA_RC_Project_Context_v3a.md).
