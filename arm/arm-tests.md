# Test Outputs on KR260 Board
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
## Performance Benchmark Tests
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
