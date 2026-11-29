# Test Outputs on KR260 Board
## Specifications
### Compiler Flags: -std=c++11 -Wall -Wextra -O3
### uname, g++, lscpu output
```
ubuntu@kria:~$ uname -m
aarch64
ubuntu@kria:~$ g++ --version
g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
Copyright (C) 2023 Free Software Foundation, Inc.
This is free software; see the source for copying conditions.  There is NO
warranty; not even for MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.

ubuntu@kria:~$ lscpu
Architecture:                aarch64
  CPU op-mode(s):            32-bit, 64-bit
  Byte Order:                Little Endian
CPU(s):                      4
  On-line CPU(s) list:       0-3
Vendor ID:                   ARM
  Model name:                Cortex-A53
    Model:                   4
    Thread(s) per core:      1
    Core(s) per cluster:     4
    Socket(s):               -
    Cluster(s):              1
    Stepping:                r0p4
    BogoMIPS:                199.99
    Flags:                   fp asimd evtstrm aes pmull sha1 sha2 crc32 cpuid
NUMA:
  NUMA node(s):              1
  NUMA node0 CPU(s):         0-3
Vulnerabilities:
  Gather data sampling:      Not affected
  Indirect target selection: Not affected
  Itlb multihit:             Not affected
  L1tf:                      Not affected
  Mds:                       Not affected
  Meltdown:                  Not affected
  Mmio stale data:           Not affected
  Reg file data sampling:    Not affected
  Retbleed:                  Not affected
  Spec rstack overflow:      Not affected
  Spec store bypass:         Not affected
  Spectre v1:                Mitigation; __user pointer sanitization
  Spectre v2:                Not affected
  Srbds:                     Not affected
  Tsa:                       Not affected
  Tsx async abort:           Not affected
  Vmscape:                   Not affected

```
## Make Test Outputs
### Running make test on ARM
```
Built x86 binary: test_esn_arm_x86
=== Running RC-ARM tests ===
./test_esn_arm_x86
ReFIT RC-ARM Test Program
Model: ESN (N_in=6, N_h=64, N_out=6, T=128)

=== RC-ARM Placeholder Test ===
Predicted class: 0 (WALKING)
Logits: [0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000]
Final state (first 8): [0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000...]


=== Running benchmark (1000 runs, ../artifacts/esn/a1-64) ===
./test_esn_arm_x86 benchmark ../artifacts/esn/a1-64 1000
ReFIT RC-ARM Test Program
Model: ESN (N_in=6, N_h=64, N_out=6, T=128)

=== RC-ARM Performance Benchmark ===
Model directory: ../artifacts/esn/a1-64
Leak rate a = 0.015625; 64 windows, 1000 timed runs (1 thread, batch 1)
Per-window latency: median 3217.8 us (p25 3179.7, p75 3246.1, p5 3148.9, p95 3266.7)
Throughput: 311.1 windows/s
MACs per window: 573824 (0.574 MMAC)
```
### Running make test-golden MODEL=../artifacts/esn/a1-64
```
./test_esn_arm_x86 golden ../artifacts/esn/a1-64
ReFIT RC-ARM Test Program
Model: ESN (N_in=6, N_h=64, N_out=6, T=128)

=== RC-ARM Golden Vector Test ===
Model directory: ../artifacts/esn/a1-64
Leak rate a = 0.015625
Windows: 64
Class agreement: 64 / 64
Max |z - z_ref|: 3.576e-07 (limit 1e-04)
Max |x[T] - x_ref[T]|: 2.980e-07
PASS
```

### Running make test-golden MODEL=../artifacts/esn/a1-32
```
./test_esn_arm_x86 golden ../artifacts/esn/a1-32
ReFIT RC-ARM Test Program
Model: ESN (N_in=6, N_h=64, N_out=6, T=128)

=== RC-ARM Golden Vector Test ===
Model directory: ../artifacts/esn/a1-32
Leak rate a = 0.03125
Windows: 64
Class agreement: 64 / 64
Max |z - z_ref|: 9.462e-07 (limit 1e-04)
Max |x[T] - x_ref[T]|: 2.980e-07
PASS
```
## Golden Vector Tests
### Running ./test_esn_arm_x86 golden ../artifacts/esn/a1-64
```
ReFIT RC-ARM Test Program
Model: ESN (N_in=6, N_h=64, N_out=6, T=128)

=== RC-ARM Golden Vector Test ===
Model directory: ../artifacts/esn/a1-64
Leak rate a = 0.015625
Windows: 64
Class agreement: 64 / 64
Max |z - z_ref|: 3.576e-07 (limit 1e-04)
Max |x[T] - x_ref[T]|: 2.980e-07
PASS
```
### Running ./test_esn_arm_x86 golden ../artifacts/esn/a1-32
```
ReFIT RC-ARM Test Program
Model: ESN (N_in=6, N_h=64, N_out=6, T=128)

=== RC-ARM Golden Vector Test ===
Model directory: ../artifacts/esn/a1-32
Leak rate a = 0.03125
Windows: 64
Class agreement: 64 / 64
Max |z - z_ref|: 9.462e-07 (limit 1e-04)
Max |x[T] - x_ref[T]|: 2.980e-07
PASS
```
### Running ./test_esn_arm_x86 golden ../artifacts/rnn
```
ReFIT RC-ARM Test Program
Model: ESN (N_in=6, N_h=64, N_out=6, T=128)

=== RC-ARM Golden Vector Test ===
Model directory: ../artifacts/rnn
Leak rate a = 1 (non-leaky)
Windows: 64
Class agreement: 64 / 64
Max |z - z_ref|: 2.861e-06 (limit 1e-04)
Max |x[T] - x_ref[T]|: 4.172e-07
PASS
```
## Performance Benchmark Tests (64 golden windows x 1000 runs)
### Running ./test_esn_arm_x86 benchmark ../artifacts/esn/a1-64 1000
```
ReFIT RC-ARM Test Program
Model: ESN (N_in=6, N_h=64, N_out=6, T=128)

=== RC-ARM Performance Benchmark ===
Model directory: ../artifacts/esn/a1-64
Leak rate a = 0.015625; 64 windows, 1000 timed runs (1 thread, batch 1)
Per-window latency: median 3218.9 us (p25 3181.0, p75 3246.3, p5 3149.6, p95 3264.8)
Throughput: 311.1 windows/s
MACs per window: 573824 (0.574 MMAC)
```
### Running ./test_esn_arm_x86 benchmark ../artifacts/esn/a1-32 1000
```
ReFIT RC-ARM Test Program
Model: ESN (N_in=6, N_h=64, N_out=6, T=128)

=== RC-ARM Performance Benchmark ===
Model directory: ../artifacts/esn/a1-32
Leak rate a = 0.03125; 64 windows, 1000 timed runs (1 thread, batch 1)
Per-window latency: median 3087.2 us (p25 3046.6, p75 3122.3, p5 3016.6, p95 3247.8)
Throughput: 322.6 windows/s
MACs per window: 573824 (0.574 MMAC)
```
### Running ./test_esn_arm_x86 benchmark ../artifacts/rnn 1000
``` ReFIT RC-ARM Test Program
Model: ESN (N_in=6, N_h=64, N_out=6, T=128)

=== RC-ARM Performance Benchmark ===
Model directory: ../artifacts/rnn
Leak rate a = 1; 64 windows, 1000 timed runs (1 thread, batch 1)
Per-window latency: median 3190.7 us (p25 3184.4, p75 3197.3, p5 3178.6, p95 3213.8)
Throughput: 313.2 windows/s
MACs per window: 573824 (0.574 MMAC)
```
## Power Consumption (60 seconds, 10 Hz)
### Idle (No other processes running)
```
ubuntu@kria:~/refit/board$ python3 power_sample.py idle 60 10
{"label": "idle", "seconds": 60.0, "hz": 10.0, "n": 592, "hwmon": "/sys/class/hwmon/hwmon2", "update_interval_ms": null, "P_W": {"median": 3.14, "q1": 3.13, "q3": 3.15, "min": 3.11, "max": 3.58}, "I_A": {"median": 0.623, "q1": 0.621, "q3": 0.625, "min": 0.617, "max": 0.711}, "V_V": {"median": 5.037, "q1": 5.037, "q3": 5.037, "min": 5.036, "max": 5.038}, "unique_P": 16, "t": "2026-11-29T16:20:47"}
```
### A1-64 Running (n=20000)
```
ubuntu@kria:~/refit/board$ python3 power_sample.py idle 60 10
{"label": "idle", "seconds": 60.0, "hz": 10.0, "n": 593, "hwmon": "/sys/class/hwmon/hwmon2", "update_interval_ms": null, "P_W": {"median": 3.29, "q1": 3.29, "q3": 3.3, "min": 3.15, "max": 3.66}, "I_A": {"median": 0.653, "q1": 0.653, "q3": 0.656, "min": 0.626, "max": 0.726}, "V_V": {"median": 5.037, "q1": 5.037, "q3": 5.037, "min": 5.036, "max": 5.038}, "unique_P": 15, "t": "2026-11-29T16:26:41"}
-----------------------------------------------
ubuntu@kria:~/refit/arm$ ./test_esn_arm_x86 benchmark ../artifacts/esn/a1-64 20000
ReFIT RC-ARM Test Program
Model: ESN (N_in=6, N_h=64, N_out=6, T=128)

=== RC-ARM Performance Benchmark ===
Model directory: ../artifacts/esn/a1-64
Leak rate a = 0.015625; 64 windows, 20000 timed runs (1 thread, batch 1)
Per-window latency: median 3220.7 us (p25 3183.0, p75 3249.3, p5 3151.2, p95 3268.2)
Throughput: 310.8 windows/s
MACs per window: 573824 (0.574 MMAC)
```
### A1-32 Running (n=20000)
```
ubuntu@kria:~/refit/board$ python3 power_sample.py idle 60 10
{"label": "idle", "seconds": 60.0, "hz": 10.0, "n": 593, "hwmon": "/sys/class/hwmon/hwmon2", "update_interval_ms": null, "P_W": {"median": 3.29, "q1": 3.28, "q3": 3.29, "min": 3.27, "max": 3.62}, "I_A": {"median": 0.652, "q1": 0.651, "q3": 0.653, "min": 0.65, "max": 0.718}, "V_V": {"median": 5.037, "q1": 5.037, "q3": 5.038, "min": 5.036, "max": 5.038}, "unique_P": 14, "t": "2026-11-29T16:30:10"}
-----------------------------------------------
ubuntu@kria:~/refit/arm$ ./test_esn_arm_x86 benchmark ../artifacts/esn/a1-32 20000
ReFIT RC-ARM Test Program
Model: ESN (N_in=6, N_h=64, N_out=6, T=128)

=== RC-ARM Performance Benchmark ===
Model directory: ../artifacts/esn/a1-32
Leak rate a = 0.03125; 64 windows, 20000 timed runs (1 thread, batch 1)
Per-window latency: median 3087.7 us (p25 3046.9, p75 3124.0, p5 3016.6, p95 3245.3)
Throughput: 322.5 windows/s
MACs per window: 573824 (0.574 MMAC)
```
### RNN Running (n=20000)
```
ubuntu@kria:~/refit/board$ python3 power_sample.py idle 60 10
{"label": "idle", "seconds": 60.0, "hz": 10.0, "n": 593, "hwmon": "/sys/class/hwmon/hwmon2", "update_interval_ms": null, "P_W": {"median": 3.29, "q1": 3.28, "q3": 3.29, "min": 3.27, "max": 3.66}, "I_A": {"median": 0.652, "q1": 0.651, "q3": 0.653, "min": 0.648, "max": 0.721}, "V_V": {"median": 5.037, "q1": 5.037, "q3": 5.037, "min": 5.036, "max": 5.038}, "unique_P": 10, "t": "2026-11-29T16:33:30"}
-----------------------------------------------
ubuntu@kria:~/refit/arm$ ./test_esn_arm_x86 benchmark ../artifacts/rnn 20000    ReFIT RC-ARM Test Program
Model: ESN (N_in=6, N_h=64, N_out=6, T=128)

=== RC-ARM Performance Benchmark ===
Model directory: ../artifacts/rnn
Leak rate a = 1; 64 windows, 20000 timed runs (1 thread, batch 1)
Per-window latency: median 3200.2 us (p25 3195.2, p75 3206.7, p5 3188.7, p95 3221.3)
Throughput: 312.3 windows/s
MACs per window: 573824 (0.574 MMAC)
```
