#!/usr/bin/env python3
"""On-board golden test of the ESN/RNN accelerator on the KR260.

For each of the 64 golden windows: write the input_t window (int16 LSB counts from golden/fixed/inputs_q.bin)
into the u-dma-buf buffer, point the accelerator at it, ap_start, wait for ap_done, then compare the 6 logits
(logit_t = ap_fixed<32,10>, int32 LSB counts) and the class register bit-exact with golden/fixed.

Safety: buffer addresses are written and read back before every start, and both lie inside the u-dma-buf
allocation. The buffer itself is accessed only via pwrite/pread on /dev/udmabuf0 opened O_SYNC (the driver
does the cache maintenance). Registers via /dev/mem, 32-bit aligned accesses only. Any timeout aborts.

usage: sudo python3 board_golden.py <golden_fixed_dir> [n_windows] [--save <out_dir>]
  n_windows: default 64; any number up to the windows in the dir (build/testset/<id>/golden/fixed has all 2,947
  test windows, python/export_testset.py). --save writes what the board returned to <out_dir>/classes.bin
  (int32 class register) and <out_dir>/logits_q.bin (int32 LSB counts), for `export_testset.py score`.
"""
import argparse, ctypes, mmap, os, sys, time
import numpy as np

REG_BASE, REG_SPAN = 0xA0000000, 0x10000
AP_CTRL, GIE, IER, ISR = 0x00, 0x04, 0x08, 0x0C
IN_LO, IN_HI, OUT_LO, OUT_HI, CLS, CLS_VLD = 0x10, 0x14, 0x1C, 0x20, 0x28, 0x2C
T, N_IN, N_OUT = 128, 6, 6
IN_OFF, OUT_OFF = 0x0000, 0x1000          # inside the 64 KB u-dma-buf buffer
SENTINEL = np.int32(-559038737)           # 0xDEADBEEF: logits must be overwritten by the IP

ap = argparse.ArgumentParser()
ap.add_argument("gdir")
ap.add_argument("n_windows", nargs="?", type=int, default=64)
ap.add_argument("--save", metavar="OUT_DIR")
args = ap.parse_args()
gdir, n_win = args.gdir, args.n_windows
inputs = np.fromfile(os.path.join(gdir, "inputs_q.bin"), dtype="<i4").reshape(-1, T, N_IN)
logits_ref = np.fromfile(os.path.join(gdir, "logits_q.bin"), dtype="<i4").reshape(-1, N_OUT)
classes_ref = np.fromfile(os.path.join(gdir, "classes_q.bin"), dtype="<i4")
if not 0 < n_win <= len(classes_ref):
    sys.exit(f"ABORT: {n_win} windows requested, {gdir} has {len(classes_ref)}")
assert inputs.min() >= -32768 and inputs.max() <= 32767, "input_t is 16 bit"
got_logits = np.zeros((n_win, N_OUT), dtype="<i4")
got_classes = np.zeros(n_win, dtype="<i4")
inputs16 = inputs.astype("<i2")

udm = "/sys/class/u-dma-buf/udmabuf0"
phys = int(open(f"{udm}/phys_addr").read(), 16)
size = int(open(f"{udm}/size").read())
assert size >= OUT_OFF + 4 * N_OUT
# The block design maps gmem0/gmem1 to HP0_DDR_LOW only (0x0 .. 0x7FFFFFFF): refuse a buffer outside it.
if phys + size > 0x80000000:
    sys.exit(f"ABORT: u-dma-buf at 0x{phys:x} is outside the accelerator's DDR window (0..2 GB)")
in_phys, out_phys = phys + IN_OFF, phys + OUT_OFF
print(f"u-dma-buf phys=0x{phys:x} size={size} dma_coherent={open(f'{udm}/dma_coherent').read().strip()}")

memfd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
regs = mmap.mmap(memfd, REG_SPAN, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=REG_BASE)
def rd(off): return ctypes.c_uint32.from_buffer(regs, off).value
def wr(off, v): ctypes.c_uint32.from_buffer(regs, off).value = v & 0xFFFFFFFF
bfd = os.open("/dev/udmabuf0", os.O_RDWR | os.O_SYNC)

assert rd(AP_CTRL) & 0x4, f"accelerator not idle before test: AP_CTRL=0x{rd(AP_CTRL):08x}"
assert rd(GIE) == 0 and rd(IER) == 0, "interrupts unexpectedly enabled"

bad_logits = bad_class = 0
max_diff = 0
times = []
for w in range(n_win):
    os.pwrite(bfd, inputs16[w].tobytes(), IN_OFF)
    os.pwrite(bfd, np.full(N_OUT, SENTINEL, dtype="<i4").tobytes(), OUT_OFF)
    wr(IN_LO, in_phys); wr(IN_HI, in_phys >> 32); wr(OUT_LO, out_phys); wr(OUT_HI, out_phys >> 32)
    got = (rd(IN_LO) | rd(IN_HI) << 32, rd(OUT_LO) | rd(OUT_HI) << 32)
    if got != (in_phys, out_phys):
        sys.exit(f"ABORT: address readback {got} != {(in_phys, out_phys)}")
    if not rd(AP_CTRL) & 0x4:
        sys.exit("ABORT: not idle before start")
    t0 = time.perf_counter_ns()
    wr(AP_CTRL, 0x1)                                   # ap_start
    while True:
        c = rd(AP_CTRL)                                # ap_done is clear-on-read: test this one read
        if c & 0x2:
            break
        if time.perf_counter_ns() - t0 > 1_000_000_000:
            sys.exit(f"ABORT: window {w} no ap_done after 1 s (AP_CTRL=0x{c:08x})")
    times.append((time.perf_counter_ns() - t0) / 1e3)
    z = np.frombuffer(os.pread(bfd, 4 * N_OUT, OUT_OFF), dtype="<i4")
    vld, cls = rd(CLS_VLD), rd(CLS)
    got_logits[w], got_classes[w] = z, cls
    d = np.abs(z.astype(np.int64) - logits_ref[w])
    max_diff = max(max_diff, int(d.max()))
    if d.any():
        bad_logits += 1
        if bad_logits <= 3:
            print(f"  window {w}: logits {z.tolist()} vs ref {logits_ref[w].tolist()}")
    if cls != classes_ref[w] or not vld & 1:
        bad_class += 1
        if bad_class <= 3:
            print(f"  window {w}: class {cls} (vld {vld}) vs ref {classes_ref[w]}")

print(f"windows {n_win}: logits bit-exact {n_win - bad_logits}/{n_win} (max |diff| {max_diff} LSB), "
      f"class + ap_vld OK {n_win - bad_class}/{n_win}")
print(f"python-polled start->done us: median {np.median(times):.1f} min {min(times):.1f} max {max(times):.1f}"
      " (includes Python overhead; see board_timing.c for the real number)")
if args.save:
    os.makedirs(args.save, exist_ok=True)
    got_classes.tofile(os.path.join(args.save, "classes.bin"))
    got_logits.tofile(os.path.join(args.save, "logits_q.bin"))
    print(f"saved board classes + logits for {n_win} windows to {args.save}")
print("PASS" if bad_logits == 0 and bad_class == 0 else "FAIL")
