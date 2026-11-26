// Accelerator latency on the KR260, CLOCK_MONOTONIC_RAW.
//  kernel: ap_start write -> ap_done seen (input already in the buffer, addresses set)
//  e2e:    pwrite input (O_SYNC: cache clean) + start + wait + pread logits (cache invalidate)
// Every e2e run checks the logits bit-exact against golden/fixed. Same safety rules as board_golden.py.
// usage: sudo ./board_timing <golden_fixed_dir> [window] [runs]
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define REG_BASE 0xA0000000UL
#define T 128
#define N_IN 6
#define N_OUT 6
#define IN_OFF 0x0000
#define OUT_OFF 0x1000

static double now_us(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}
static int cmp(const void* a, const void* b) {
    double x = *(const double*)a, y = *(const double*)b; return (x > y) - (x < y);
}
static void stats(const char* name, double* v, int n) {
    qsort(v, n, sizeof(double), cmp);
    printf("%-7s n=%d  median %.2f us  p5 %.2f  p95 %.2f  min %.2f  max %.2f\n", name, n,
           v[n / 2], v[n * 5 / 100], v[n * 95 / 100], v[0], v[n - 1]);
}
static void load(const char* dir, const char* f, void* dst, size_t off, size_t n) {
    char p[512]; snprintf(p, sizeof p, "%s/%s", dir, f);
    FILE* fp = fopen(p, "rb"); if (!fp || fseek(fp, off, SEEK_SET) || fread(dst, 1, n, fp) != n) { perror(p); exit(1); }
    fclose(fp);
}
static unsigned long long sysfs_ull(const char* p, int base) {
    char b[64] = {0}; FILE* f = fopen(p, "r"); if (!f || !fgets(b, sizeof b, f)) { perror(p); exit(1); }
    fclose(f); return strtoull(b, NULL, base);
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <golden_fixed_dir> [window] [runs]\n", argv[0]); return 2; }
    int w = argc > 2 ? atoi(argv[2]) : 0, runs = argc > 3 ? atoi(argv[3]) : 1000;
    int32_t in32[T * N_IN], ref[N_OUT], z[N_OUT]; int16_t in16[T * N_IN];
    load(argv[1], "inputs_q.bin", in32, (size_t)w * sizeof in32, sizeof in32);
    load(argv[1], "logits_q.bin", ref, (size_t)w * sizeof ref, sizeof ref);
    for (int i = 0; i < T * N_IN; i++) in16[i] = (int16_t)in32[i];

    uint64_t phys = sysfs_ull("/sys/class/u-dma-buf/udmabuf0/phys_addr", 16);
    uint64_t in_p = phys + IN_OFF, out_p = phys + OUT_OFF;
    // The block design maps gmem0/gmem1 to HP0_DDR_LOW only (0x0 .. 0x7FFFFFFF).
    if (phys + sysfs_ull("/sys/class/u-dma-buf/udmabuf0/size", 10) > 0x80000000ULL) {
        fprintf(stderr, "ABORT: u-dma-buf outside the accelerator's DDR window\n"); return 1;
    }
    int mfd = open("/dev/mem", O_RDWR | O_SYNC), bfd = open("/dev/udmabuf0", O_RDWR | O_SYNC);
    if (mfd < 0 || bfd < 0) { perror("open"); return 1; }
    volatile uint32_t* r = mmap(NULL, 0x10000, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, REG_BASE);
    if (r == MAP_FAILED) { perror("mmap"); return 1; }
    if (!(r[0] & 4)) { fprintf(stderr, "ABORT: not idle\n"); return 1; }
    r[0x10 / 4] = (uint32_t)in_p; r[0x14 / 4] = (uint32_t)(in_p >> 32);
    r[0x1c / 4] = (uint32_t)out_p; r[0x20 / 4] = (uint32_t)(out_p >> 32);
    if ((r[0x10 / 4] | (uint64_t)r[0x14 / 4] << 32) != in_p || (r[0x1c / 4] | (uint64_t)r[0x20 / 4] << 32) != out_p) {
        fprintf(stderr, "ABORT: address readback\n"); return 1;
    }
    if (pwrite(bfd, in16, sizeof in16, IN_OFF) != sizeof in16) { perror("pwrite"); return 1; }

    double* k = malloc(runs * sizeof(double)); double* e = malloc(runs * sizeof(double));
    for (int i = 0; i < runs; i++) {                                     // kernel only
        double t0 = now_us(), t1;
        r[0] = 1;
        while (!(r[0] & 2)) if ((t1 = now_us()) - t0 > 1e6) { fprintf(stderr, "ABORT: timeout\n"); return 1; }
        k[i] = now_us() - t0;
    }
    int bad = 0;
    for (int i = 0; i < runs; i++) {                                     // end to end
        double t0 = now_us();
        if (pwrite(bfd, in16, sizeof in16, IN_OFF) != sizeof in16) { perror("pwrite"); return 1; }
        r[0] = 1;
        while (!(r[0] & 2)) if (now_us() - t0 > 1e6) { fprintf(stderr, "ABORT: timeout\n"); return 1; }
        if (pread(bfd, z, sizeof z, OUT_OFF) != sizeof z) { perror("pread"); return 1; }
        e[i] = now_us() - t0;
        bad += memcmp(z, ref, sizeof z) != 0;
    }
    printf("window %d, %d runs, logits bit-exact in %d/%d e2e runs, class reg %u\n", w, runs, runs - bad, runs, r[0x28 / 4]);
    stats("kernel", k, runs);
    stats("e2e", e, runs);
    return bad != 0;
}
