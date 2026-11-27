"""Run every check that waits on a newly exported model, in order (the "ESN landing" runner).

For a newly exported model (default artifacts/esn/; --model esn/a1-32 for the variant in
artifacts/esn/a1-32/), this runs the queued reruns and stops at the first failure:

  1. files     <dir>/<model>/ is complete; golden/ matches the current weight files and HW_CONFIG
  2. clipping  no weight saturates in its hardware type (export's WARNING; spec section 5)
  3. hw-model  bit-accurate fixed-point model (fixedpoint.HW_CONFIG) vs float, per split: spec section 6
               functional criterion (>= 99% class agreement, <= 1 pp accuracy drop) and no overflow
  4. sweep     fixedpoint sweep (as fixedpoint.py --model <model> --artifacts <dir>)  -> <dir>/../results/numerics/
  5. mc        MC comparison of every model in <dir> (as mc_compare.py --artifacts)  -> <dir>/../results/mc/
               (test split; skipped when --splits leaves test out)
  6. readout   hls/readout/readout_tb.cpp, g++, on <dir>/<model>
  7. golden    hls/top/golden_tb.cpp, g++ (weights_fixed.h compiled in), on <dir>/<model>
  8. vitis     only with --vitis: Vitis HLS run_hls.tcl (readout variant 1: csim, csynth, cosim) and
               run_golden.tcl (csim, csynth). Overwrites build/hls_readout/readout_v1 and build/hls_top/golden.

Usage:
    python python/esn_landing.py --model esn/a1-64                    # artifacts/esn/a1-64 (headline ESN)
    python python/esn_landing.py --model esn/a1-32                    # artifacts/esn/a1-32
    python python/esn_landing.py --artifacts build/esn_dryrun/artifacts --splits val   # <dir>/esn (flat)
    python python/esn_landing.py --model esn/a1-64 --reexport --vitis

Prints a summary and writes build/esn_landing/<tag>_summary.json (tag = <artifacts parent>-<name>,
name = esn_a1-32 for esn/a1-32). Exit code 1 if any step failed.
Tool locations: g++ from PATH, else REFIT_GXX or E:/Tools/winlibs/mingw64/bin/g++.exe; Vitis headers
REFIT_VITIS_INCLUDE (default E:/Xilinx/2026.1/Vitis/include); Vitis settings REFIT_VITIS_SETTINGS.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import data
import export
import fixedpoint
import mc_compare

BUILD_DIR = data.REPO_ROOT / "build" / "esn_landing"
GXX_FALLBACK = "E:/Tools/winlibs/mingw64/bin/g++.exe"
VITIS_INCLUDE = "E:/Xilinx/2026.1/Vitis/include"
VITIS_SETTINGS = r"E:\Xilinx\2026.1\Vitis\settings64.bat"
AGREE_MIN, DROP_MAX_PP = 0.99, 1.0  # spec section 6, functional criterion

REQUIRED = ["weights.npz", "weights.h", "weights.bin", "weights_fixed.h", "golden/manifest.json",
            "golden/fixed/manifest.json"]


@dataclass
class Ctx:
    model: str
    root: Path                      # the artifacts dir (holds <model>/; model is an id, e.g. esn/a1-32)
    splits_used: tuple[str, ...] = ("val", "test")
    reexport: bool = False
    vitis: bool = False
    log: object = print
    _splits: dict | None = field(default=None, repr=False)

    @property
    def model_dir(self) -> Path:
        return export.model_dir(self.model, self.root)

    def splits(self) -> dict:
        if self._splits is None:
            self._splits, _ = data.load_splits()
        return self._splits

    def tag(self) -> str:
        """Build subdir for this model dir, e.g. esn_dryrun-esn or refit-esn_a1-32."""
        return f"{self.root.resolve().parent.name}-{export.model_name(self.model)}"


def _result(ok: bool, detail: str, **extra) -> dict:
    return {"status": "PASS" if ok else "FAIL", "detail": detail, **extra}


# ---------------------------------------------------------------- python steps


def step_files(ctx: Ctx) -> dict:
    d = ctx.model_dir
    if ctx.reexport:
        arrays = export.load_weights(ctx.model, ctx.root)
        export.export_model(ctx.model, arrays, ctx.splits()["test"].X, out_root=ctx.root,
                            leak=export.load_leak(ctx.model, ctx.root))
    missing = [f for f in REQUIRED if not (d / f).is_file()]
    if missing:
        found = mc_compare.available_models(ctx.root)
        return _result(False, f"missing in {mc_compare._display(d)}: {', '.join(missing)} "
                              f"(models under {mc_compare._display(ctx.root)}: {found})")
    problems = []
    man = json.loads((d / "golden" / "manifest.json").read_text(encoding="utf-8"))
    for name, w in man.get("weights", {}).items():
        if export._sha256(d / name) != w["sha256"]:
            problems.append(f"golden/ was made from an older {name}")
    fixed = json.loads((d / "golden" / "fixed" / "manifest.json").read_text(encoding="utf-8"))
    if fixed.get("config") != fixedpoint.HW_CONFIG.describe():
        problems.append("golden/fixed/ was made with a different HW_CONFIG")
    leak = export.load_leak(ctx.model, ctx.root)
    if man.get("leak", 1.0) != leak or fixed.get("leak", 1.0) != leak:
        problems.append(f"golden/ was made with a different leak rate (weights.npz has {leak})")
    if problems:
        return _result(False, "; ".join(problems) + " (re-export: --reexport)")
    return _result(True, f"complete, golden/ matches the weights ({man['n_windows']} windows, leak {leak:g})",
                   source_commit=man.get("source_commit"), leak=leak)


def step_clipping(ctx: Ctx) -> dict:
    arrays = export.load_weights(ctx.model, ctx.root)
    _, fmts, clipped = export.quantize_weights(ctx.model, arrays)
    ranges = {}
    for hw_name, name, f in zip(export.FIXED_NAMES, export.ARRAY_NAMES[export.model_kind(ctx.model)], fmts):
        ranges[name] = {"max_abs": float(np.abs(arrays[name]).max()), "type": str(f),
                        "limit": f.max_value, "clipped": clipped[hw_name]}
    text = ", ".join(f"{k} {v['max_abs']:.2f}" + (f" ({v['clipped']} clip)" if v["clipped"] else "")
                     for k, v in ranges.items())
    n = sum(clipped.values())
    limits = "/".join(f"+-{fmts[i].max_value:.2f}" for i in (0, 2, 3, 4))
    detail = (f"max |w| vs limits {limits} (W, b, W_out, b_out): {text}" if not n else
              f"{n} weights saturate: {text}. Needs a wider type before HLS results mean anything")
    return _result(n == 0, detail, ranges=ranges)


def step_hw_model(ctx: Ctx) -> dict:
    roles = export.as_roles(ctx.model, export.load_weights(ctx.model, ctx.root))
    leak = export.load_leak(ctx.model, ctx.root)
    out, ok, parts = {}, True, []
    for s in ctx.splits_used:
        sp = ctx.splits()[s]
        ref = fixedpoint.run_float(roles, sp.X, leak=leak)
        hw = fixedpoint.run_fixed(roles, sp.X, fixedpoint.HW_CONFIG, leak=leak)
        c = fixedpoint.compare(hw, ref, sp.y)
        st = hw["stats"]
        ovf = st["acc_overflow"] + st["state_overflow"] + st["logit_overflow"]
        c.update({"overflows": ovf, "inputs_clipped": st["input_clipped"],
                  "max_abs_preact": st["max_abs_preact"], "max_abs_logit": st["max_abs_logit"]})
        out[s] = c
        good = c["agreement"] >= AGREE_MIN and c["acc_drop_pp"] <= DROP_MAX_PP and ovf == 0
        ok &= good
        parts.append(f"{s}: agree {100 * c['agreement']:.2f}% ({c['n_disagree']}), acc {c['acc_float']:.4f} -> "
                     f"{c['acc']:.4f}, overflows {ovf}")
    return _result(ok, "; ".join(parts), splits=out)


def step_sweep(ctx: Ctx) -> dict:
    res = fixedpoint.sweep(ctx.model, splits_used=ctx.splits_used, artifacts=ctx.root, log=lambda *a: None)
    out_dir = fixedpoint.out_dir_for(ctx.root)
    fixedpoint.write_outputs(res, out_dir)
    rec = next((r for r in res["rows"] if r["config"] == "rec" and r["split"] == ctx.splits_used[0]), None)
    what = f"rec config {ctx.splits_used[0]} agree {100 * rec['agreement']:.2f}%; " if rec else ""
    return _result(True, f"{what}wrote {fixedpoint._display(out_dir)}/quant_{export.model_name(ctx.model)}.*")


def step_mc(ctx: Ctx) -> dict:
    if "test" not in ctx.splits_used:
        return {"status": "SKIP", "detail": "test split excluded by --splits"}
    models = mc_compare.available_models(ctx.root)
    test = ctx.splits()["test"]
    out_dir = mc_compare.out_dir_for(ctx.root)
    results = mc_compare.run(models, test.X, test.y, out_dir=out_dir, root=ctx.root,
                             timing=dict(mc_compare.TIMING))
    text = "; ".join(f"{r['model']} acc {r['test']['accuracy']:.4f} F1 {r['test']['macro_f1']:.4f} "
                     f"{r['latency_us']['median']:.0f} us" for r in results)
    return _result(True, f"{text}; wrote {mc_compare._display(out_dir)}/")


# ---------------------------------------------------------------- C++ testbenches (g++)


def find_gxx() -> str | None:
    for c in (os.environ.get("REFIT_GXX"), shutil.which("g++"), GXX_FALLBACK):
        if c and Path(c).is_file():
            return c
    return None


def _tool_env(gxx: str) -> dict:
    env = dict(os.environ)
    env["PATH"] = str(Path(gxx).parent) + os.pathsep + env.get("PATH", "")  # MinGW runtime DLLs
    return env


def _key_lines(text: str) -> str:
    """Condense testbench output: bit-exact stage count, then the spec section 6 lines and any errors."""
    lines = [" ".join(ln.split()) for ln in text.splitlines()]
    stages = [ln for ln in lines if "differ)" in ln]
    keys = ("class agreement", "max |dx| after T", "max |dz|", "max |z_hw - z_ref|", "ERROR")
    parts = [f"bit-exact {sum(' ok ' in ln for ln in stages)}/{len(stages)} stages"] if stages else []
    parts += [ln for ln in lines if any(k in ln for k in keys)]
    return "; ".join(parts[:6])


def _build_and_run(ctx: Ctx, name: str, sources: list[str], includes: list[Path], cwd: Path, std: str) -> dict:
    gxx = find_gxx()
    if gxx is None:
        return _result(False, "g++ not found (set REFIT_GXX)")
    inc = os.environ.get("REFIT_VITIS_INCLUDE", VITIS_INCLUDE)
    out = BUILD_DIR / ctx.tag()
    out.mkdir(parents=True, exist_ok=True)
    exe = out / f"{name}.exe"
    cmd = [gxx, f"-std={std}", "-O2", "-isystem", inc, *(f"-I{p.resolve().as_posix()}" for p in includes),
           *sources, "-o", str(exe)]
    env = _tool_env(gxx)
    b = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env)
    if b.returncode:
        return _result(False, f"compile failed: {(b.stderr or b.stdout).strip()[:400]}")
    r = subprocess.run([str(exe), str(ctx.model_dir.resolve())], cwd=cwd, capture_output=True, text=True, env=env)
    (out / f"{name}.log").write_text(r.stdout + r.stderr, encoding="utf-8")
    return _result(r.returncode == 0, _key_lines(r.stdout + r.stderr) or f"exit {r.returncode}",
                   log=mc_compare._display(out / f"{name}.log"))


def step_readout(ctx: Ctx) -> dict:
    d = data.REPO_ROOT / "hls" / "readout"
    return _build_and_run(ctx, "readout_tb", ["-DREADOUT_VARIANT=1", "readout_kernel.cpp", "readout_tb.cpp"],
                          [], d, "c++17")


def step_golden(ctx: Ctx) -> dict:
    d = data.REPO_ROOT / "hls" / "top"
    return _build_and_run(ctx, "golden_tb", ["golden_tb.cpp", "esn_top.cpp", "../readout/readout_kernel.cpp"],
                          [data.REPO_ROOT / "hls" / "common", ctx.model_dir], d, "c++14")


# ---------------------------------------------------------------- Vitis (optional)


def _vitis(ctx: Ctx, cwd: Path, tcl: str, env_extra: dict, log_name: str, must: list[str]) -> tuple[bool, str]:
    settings = os.environ.get("REFIT_VITIS_SETTINGS", VITIS_SETTINGS)
    env = dict(os.environ, REFIT_MODEL_DIR=ctx.model_dir.resolve().as_posix(), **env_extra)
    r = subprocess.run(["cmd", "/c", f"call {settings} && vitis-run --mode hls --tcl {tcl}"], cwd=cwd,
                       capture_output=True, text=True, env=env)
    text = r.stdout + r.stderr
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    (BUILD_DIR / log_name).write_text(text, encoding="utf-8")
    ok = r.returncode == 0 and all(m in text for m in must) and "FAIL" not in text
    fmax = [ln.split("Estimated Fmax:")[1].strip() for ln in text.splitlines() if "Estimated Fmax:" in ln]
    return ok, f"{tcl} {'ok' if ok else 'FAILED'}" + (f" (est. Fmax {fmax[-1]})" if fmax else "")


def step_vitis(ctx: Ctx) -> dict:
    if not ctx.vitis:
        return {"status": "SKIP", "detail": "not requested (--vitis)"}
    a = _vitis(ctx, data.REPO_ROOT / "hls" / "readout", "run_hls.tcl", {"READOUT_VARIANTS": "1"},
               f"vitis_readout_{ctx.tag()}.log", ["PASS", "C/RTL co-simulation finished: PASS"])
    b = _vitis(ctx, data.REPO_ROOT / "hls" / "top", "run_golden.tcl", {}, f"vitis_golden_{ctx.tag()}.log",
               ["PASS", "CSim done with 0 errors"])
    return _result(a[0] and b[0], f"{a[1]}; {b[1]}; logs in {mc_compare._display(BUILD_DIR)}/")


# ---------------------------------------------------------------- runner

STEPS = [("files", step_files), ("clipping", step_clipping), ("hw-model", step_hw_model), ("sweep", step_sweep),
         ("mc", step_mc), ("readout", step_readout), ("golden", step_golden), ("vitis", step_vitis)]


def run_steps(ctx: Ctx, steps=None, keep_going: bool = False) -> list[dict]:
    results, failed = [], False
    for name, fn in steps if steps is not None else STEPS:
        if failed and not keep_going:
            results.append({"step": name, "status": "SKIP", "detail": "an earlier step failed"})
            continue
        t0 = time.perf_counter()
        try:
            r = fn(ctx)
        except Exception as e:  # report and stop, don't crash the summary
            r = _result(False, f"{type(e).__name__}: {e}")
        r = {"step": name, **r, "seconds": round(time.perf_counter() - t0, 1)}
        failed |= r["status"] == "FAIL"
        results.append(r)
        ctx.log(f"{name:9s} {r['status']:4s}  {r['detail']}")
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="esn", help="model id: esn (default), rnn or a variant such as esn/a1-32")
    ap.add_argument("--artifacts", type=Path, default=data.ARTIFACTS_DIR,
                    help="directory holding <model>/ (default: artifacts/)")
    ap.add_argument("--splits", default="val,test",
                    help="splits for the hw-model and sweep steps (default val,test; 'val' skips the mc step)")
    ap.add_argument("--reexport", action="store_true",
                    help="regenerate headers and golden vectors from <model>/weights.npz first")
    ap.add_argument("--vitis", action="store_true", help="also run the Vitis HLS scripts (slow)")
    ap.add_argument("--keep-going", action="store_true", help="run every step even after a failure")
    args = ap.parse_args(argv)
    try:
        export.model_kind(args.model)
    except ValueError as e:
        ap.error(str(e))
    splits_used = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    bad = set(splits_used) - {"fit", "val", "test"}
    if bad or not splits_used:
        ap.error(f"--splits: unknown {sorted(bad)}")
    ctx = Ctx(args.model, Path(args.artifacts), splits_used, args.reexport, args.vitis)
    ctx.log(f"landing checks for {mc_compare._display(ctx.model_dir)} (splits: {', '.join(splits_used)})")
    results = run_steps(ctx, keep_going=args.keep_going)
    n_fail = sum(r["status"] == "FAIL" for r in results)
    summary = {"model": args.model, "artifacts": mc_compare._display(ctx.root), "splits": list(splits_used),
               "source_commit": export._git_commit(), "hw_config": fixedpoint.HW_CONFIG.describe(),
               "passed": n_fail == 0, "steps": results}
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    path = BUILD_DIR / f"{ctx.tag()}_summary.json"
    path.write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")
    ctx.log(f"{'ALL PASSED' if not n_fail else f'{n_fail} step(s) FAILED'}; summary in {mc_compare._display(path)}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
