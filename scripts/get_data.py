"""Download and unpack the UCI-HAR dataset into data/.

Usage (from the repo root):
    python scripts/get_data.py            # download if missing, then verify
    python scripts/get_data.py --force    # re-download and re-extract

Standard library only, so it runs before any dependencies are installed.
Result: data/UCI HAR Dataset/{train,test}/Inertial Signals/*.txt, plus labels
and subject IDs. The data/ folder is git-ignored; never commit the dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
# SHA-256 of the outer zip. Set to None to skip the check (prints the hash it sees).
EXPECTED_SHA256: str | None = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DATASET_DIRNAME = "UCI HAR Dataset"
INNER_ZIP_NAME = "UCI HAR Dataset.zip"

# All raw inertial channels are verified. Which ones the models use, and in what order, is defined in
# spec/model_spec.md section 1 and python/data.py (CHANNELS); the others are kept for ablations.
CHANNELS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]
EXPECTED_WINDOWS = {"train": 7352, "test": 2947}
WINDOW_LEN = 128


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "refit-get-data/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.replace(dest)


def extract(zip_path: Path, dest: Path) -> None:
    """Extract, skipping macOS metadata. zipfile already blocks absolute and '..' paths."""
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if not m.startswith("__MACOSX/")]
        zf.extractall(dest, members=members)


def verify(dataset_dir: Path) -> None:
    problems = []
    for split, n_expected in EXPECTED_WINDOWS.items():
        split_dir = dataset_dir / split
        for name in (f"y_{split}.txt", f"subject_{split}.txt"):
            path = split_dir / name
            if not path.is_file():
                problems.append(f"missing {path}")
                continue
            n = sum(1 for line in path.open() if line.strip())
            if n != n_expected:
                problems.append(f"{path.name}: {n} rows, expected {n_expected}")
        for ch in CHANNELS:
            path = split_dir / "Inertial Signals" / f"{ch}_{split}.txt"
            if not path.is_file():
                problems.append(f"missing {path}")
                continue
            with path.open() as f:
                first = f.readline().split()
                n = 1 + sum(1 for line in f if line.strip())
            if len(first) != WINDOW_LEN:
                problems.append(f"{path.name}: {len(first)} samples per window, expected {WINDOW_LEN}")
            if n != n_expected:
                problems.append(f"{path.name}: {n} windows, expected {n_expected}")
    if problems:
        print("Verification FAILED:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print(f"Verified: train {EXPECTED_WINDOWS['train']} / test {EXPECTED_WINDOWS['test']} windows, "
          f"{len(CHANNELS)} channels x {WINDOW_LEN} steps.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--force", action="store_true", help="re-download and re-extract")
    args = ap.parse_args()

    data_dir: Path = args.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = data_dir / DATASET_DIRNAME
    outer_zip = data_dir / "uci_har.zip"

    if dataset_dir.is_dir() and not args.force:
        print(f"Found {dataset_dir}")
        verify(dataset_dir)
        return

    if args.force:
        shutil.rmtree(dataset_dir, ignore_errors=True)
    if args.force or not outer_zip.is_file():
        download(URL, outer_zip)

    digest = sha256_of(outer_zip)
    print(f"SHA-256 {digest}")
    if EXPECTED_SHA256 and digest != EXPECTED_SHA256:
        print(f"Hash mismatch (expected {EXPECTED_SHA256}). Delete {outer_zip} and retry.")
        sys.exit(1)

    # The UCI download is a zip containing another zip ("UCI HAR Dataset.zip").
    staging = data_dir / "_staging"
    shutil.rmtree(staging, ignore_errors=True)
    extract(outer_zip, staging)
    inner = next(staging.rglob(INNER_ZIP_NAME), None)
    if inner is not None:
        extract(inner, data_dir)
    elif (staging / DATASET_DIRNAME).is_dir():
        shutil.move(str(staging / DATASET_DIRNAME), str(dataset_dir))
    else:
        print(f"Could not find {INNER_ZIP_NAME} or {DATASET_DIRNAME}/ in the download.")
        sys.exit(1)
    shutil.rmtree(staging, ignore_errors=True)

    verify(dataset_dir)


if __name__ == "__main__":
    main()
