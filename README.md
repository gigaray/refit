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

## Repository layout

| Path | Contents | Owner |
|---|---|---|
| `spec/` | Shared model contract | all |
| `scripts/` | Utilities (dataset download, etc.) | all |
| `python/` | x86 reference code: shared `data.py`, `metrics.py`, `export.py`; `esn.py` (RC-x86), `rnn.py` (RNN-x86) | ESN: Abhijit · RNN/metrics: Ronnie |
| `rc/` | Reservoir computing experiments (`rc_toy.py`) | Abhijit |
| `artifacts/` | Exported weights, normalization constants, golden test vectors (small, committed) | all |
| `hls/` | Vitis HLS sources and Tcl scripts: `reservoir/`, `readout/`, `top/` | Abhijit · Ronnie · all |
| `arm/` | RC-ARM C/C++ for the KR260 Arm cores | Tamjid |
| `host/` | KR260 host code that drives the FPGA accelerator | Tamjid |
| `results/` | Tables and figures for the report | all |

Folders are created when their first files arrive. Generated HLS/Vivado project folders are git-ignored;
commit the sources and the Tcl scripts that rebuild them.

## Workflow

- Work on a branch (`<name>/<topic>`) and open a PR into `main`.
- Changes to `spec/model_spec.md` need agreement from all three members.
