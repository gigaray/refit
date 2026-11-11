# aiad_refit

## AI Accelerator Design

## ReFIT \-> "Reservoir-based FPGA Inference for Time-series"

Group project for MECPS 295 (AI Accelerator Design), Fall 2026, UC Irvine. Team: Abhijit Rao, Tamjid Khan, Ronnie Yin.

We compare an Echo State Network (reservoir computing) with a vanilla RNN for human-activity
classification on UCI-HAR IMU windows (**MC**, Model Comparison), then deploy the ESN on the AMD Kria
KR260, on the Arm cores and as a Vitis HLS accelerator (**DC**, Deployment Comparison).
Background: [FPGA_RC_Project_Context_v3a.md](FPGA_RC_Project_Context_v3a.md).
The shared model contract (dimensions, splits, weight format, fixed point) is in
[spec/model_spec.md](spec/model_spec.md).

## Setup (x86, Python 3.12)

```bash
# Windows (PowerShell): py -3.12 -m venv .venv ; .venv\Scripts\Activate.ps1
# Linux / macOS / Colab: python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/get_data.py      # downloads UCI-HAR (~60 MB) into data/ and verifies it
```

`data/` is git-ignored. Never commit the dataset.

### C++ fixed-point testing before Vitis (optional)

HLS-style C++ (`ap_fixed`, `ap_int`) can be compiled and tested with a normal compiler before Vitis is
installed:

- Any recent g++ or clang++ with `-std=c++17`. On Windows, `winget install BrechtSanders.WinLibs.POSIX.UCRT`
  works. Install it to a path **without spaces** (e.g. `--location E:\Tools\winlibs`), because the GNU
  linker fails on paths like `C:\Users\First Last\...`.
- AMD's open-source headers: `git clone https://github.com/Xilinx/HLS_arbitrary_Precision_Types`
  (Apache-2.0). Add `-isystem <clone>/include` to the compile command. Once Vitis is installed, its own
  `include/` directory can be used instead. These headers don't include `hls_math.h` (`hls::tanh`).

Keep AMD tool installs and project paths free of spaces too.

### AMD Vitis / Vivado toolchain

- **Version: 2026.1** (not 2026.1.1). The free BASIC license tier covers the KR260's Kria K26 SOM
  (part `xck26-sfvc784-2LV-c`) but is listed for releases only, not updates, so 2026.1.1 is untested.
- Install with the AMD Unified Installer: Vitis (includes Vitis HLS and Vivado), devices
  *Zynq UltraScale+ MPSoCs* and *Kria SOMs and Starter Kits*, to a path without spaces (~80 GB).
- License: in the Vivado License Manager, generate the no-charge **Vivado Basic Tier (Node Locked)** and
  **Vitis HLS** licenses on AMD's site for your own machine, then *Load License*. Licenses are per
  machine and renew yearly at no cost.
- Run HLS from a shell with the tools set up (`settings64.bat` on Windows, `settings64.sh` on Linux):
  `vitis-run --mode hls --tcl run_hls.tcl`. The old `vitis_hls` command is gone in 2026.1.
- Vitis refuses project paths containing spaces, so build inside the repo (which must also be in a
  space-free path).
- UCI EECS servers (`doheny`/`balboa.eecs.uci.edu`) have a working **2023.1** but an unlicensed 2026.1.
  Use them only as a fallback; 2023.1 uses `vitis_hls -f` with `open_project`/`open_solution` Tcl, and
  its results must be labeled with the tool version.

## Repository layout

| Path | Contents | Owner |
|---|---|---|
| `spec/` | Shared model contract | all |
| `docs/` | Setup guides (toolchain, KR260 board bring-up) and troubleshooting notes | all |
| `scripts/` | Utilities (dataset download, etc.) | all |
| `python/` | x86 reference code: shared `data.py`, `metrics.py`, `export.py`; `esn.py` (RC-x86), `rnn.py` (RNN-x86) | ESN: Abhijit · RNN/metrics: Ronnie |
| `rc/` | Reservoir computing experiments (`rc_toy.py`) | Abhijit |
| `artifacts/` | Exported weights, normalization constants, golden test vectors (small, committed) | all |
| `hls/common/` | Shared HLS headers: fixed-point types, generated `weights.h` include path | all |
| `hls/reservoir/` | Reservoir state-update kernel: source, testbench, `run_hls.tcl` (unit csim/csynth/cosim) | Abhijit |
| `hls/readout/` | Readout and activation kernel: source, testbench, `run_hls.tcl` | Ronnie |
| `hls/top/` | Top-level accelerator that calls both kernels; the one IP exported to Vivado | Tamjid |
| `vivado/` | Block-design Tcl (Zynq PS + accelerator IP), constraints, Kria app packaging | Tamjid · all |
| `arm/` | RC-ARM C/C++ for the KR260 Arm cores | Tamjid |
| `host/` | KR260 host code that drives the FPGA accelerator | Tamjid |
| `results/` | `reports/` (selected HLS/Vivado `.rpt` copies), `figures/`, and tables for the report | all |

Folders are created when their first files arrive. Commit sources and the Tcl scripts that rebuild
everything; all tool output goes to `build/` (git-ignored). Each HLS Tcl script writes its component to
`build/hls_<name>/`.

Every testbench checks against `artifacts/<model>/golden/` using the tolerances in
`spec/model_spec.md`. Every number in `results/` records the tool version, part, clock and whether it is
an HLS estimate, a post-implementation report, or an on-board measurement.

## Workflow

- Work on a branch (`<name>/<topic>`) and open a PR into `main`.
- Changes to `spec/model_spec.md` need agreement from all three members.
