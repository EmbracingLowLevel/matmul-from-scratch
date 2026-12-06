// Levels 2-4: the same matrix multiply, written five ways in C.
// Build: clang -O3 -mcpu=native matmul.c -o matmul      Run: ./matmul 1024
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static int n;
static float *A, *B, *C;          // n x n, stored row by row: A[i][k] is A[i*n + k]

// Level 2: the textbook order. The inner loop walks DOWN a column of B (a jump of n floats each step).
void naive(void) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            float s = 0;
            for (int k = 0; k < n; k++) s += A[i*n + k] * B[k*n + j];
            C[i*n + j] = s;
        }
}

// Level 3: swap the j and k loops. Same math; now the inner loop walks ALONG rows of B and C.
void swapped(void) {
    memset(C, 0, sizeof(float) * n * n);
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            float a = A[i*n + k];
            for (int j = 0; j < n; j++) C[i*n + j] += a * B[k*n + j];
        }
}

// Level 4a: tiles for the cache. Finish all the work on small blocks before moving on.
// (On Apple chips this barely helps: the big caches and prefetcher already did it for "swapped".)
#define MIN(x, y) ((x) < (y) ? (x) : (y))
void blocks(void) {
    memset(C, 0, sizeof(float) * n * n);
    for (int ii = 0; ii < n; ii += 16)
        for (int kk = 0; kk < n; kk += 128)
            for (int jj = 0; jj < n; jj += 1024)
                for (int i = ii; i < MIN(ii + 16, n); i++)
                    for (int k = kk; k < MIN(kk + 128, n); k++) {
                        float a = A[i*n + k];
                        for (int j = jj; j < MIN(jj + 1024, n); j++) C[i*n + j] += a * B[k*n + j];
                    }
}

// Level 4b: tiles for the registers. A 4 x 16 block of C stays in the CPU's registers while k runs,
// so each number loaded from B is used 4 times and each number of C is written once per tile.
#define R 4
#define W 16
#define TK 256
static void reg_rows(int i0, int i1) {
    for (int kk = 0; kk < n; kk += TK) {
        int ke = MIN(kk + TK, n);
        for (int j = 0; j < n; j += W)
            for (int i = i0; i < i1; i += R) {
                float c[R][W];
                for (int r = 0; r < R; r++) for (int x = 0; x < W; x++) c[r][x] = C[(i+r)*n + j + x];
                for (int k = kk; k < ke; k++) {
                    const float *b = B + k*n + j;
                    for (int r = 0; r < R; r++) {
                        float a = A[(i+r)*n + k];
                        for (int x = 0; x < W; x++) c[r][x] += a * b[x];
                    }
                }
                for (int r = 0; r < R; r++) for (int x = 0; x < W; x++) C[(i+r)*n + j + x] = c[r][x];
            }
    }
}
void registers(void) { memset(C, 0, sizeof(float) * n * n); reg_rows(0, n); }

// Level 4c: the register tiles, with every CPU core taking its own rows.
static int cores;
static void *worker(void *p) {
    long w = (long)p; int per = ((n / R + cores - 1) / cores) * R;
    int i0 = w * per, i1 = MIN(i0 + per, n);
    if (i0 < i1) reg_rows(i0, i1);
    return NULL;
}
void threads(void) {
    memset(C, 0, sizeof(float) * n * n);
    pthread_t t[64];
    for (long w = 0; w < cores; w++) pthread_create(&t[w], NULL, worker, (void *)w);
    for (int w = 0; w < cores; w++) pthread_join(t[w], NULL);
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char **argv) {
    n = argc > 1 ? atoi(argv[1]) : 1024;
    if (n % 16) { fprintf(stderr, "n must be a multiple of 16\n"); return 1; }
    const char *only = argc > 2 ? argv[2] : NULL;
    cores = sysconf(_SC_NPROCESSORS_ONLN); if (cores > 64) cores = 64;
    A = malloc(sizeof(float) * n * n); B = malloc(sizeof(float) * n * n); C = malloc(sizeof(float) * n * n);
    srand(0);
    for (int i = 0; i < n * n; i++) { A[i] = rand() / (float)RAND_MAX; B[i] = rand() / (float)RAND_MAX; }

    struct { const char *name; void (*f)(void); } v[] = {{"naive", naive}, {"swapped", swapped}, {"blocks", blocks}, {"registers", registers}, {"threads", threads}};
    for (int x = 0; x < 5; x++) {
        if (only && strcmp(only, v[x].name)) continue;
        int runs = n <= 1024 ? 5 : 3;              // the middle of a few runs, after one warm-up run
        double t[5];
        v[x].f();
        for (int r = 0; r < runs; r++) { double t0 = now(); v[x].f(); t[r] = now() - t0; }
        for (int a = 0; a < runs; a++) for (int b = a + 1; b < runs; b++) if (t[b] < t[a]) { double s = t[a]; t[a] = t[b]; t[b] = s; }
        double sec = t[runs / 2];
        printf("C %-9s n=%d  %7.3f s  %7.1f GFLOPS\n", v[x].name, n, sec, 2.0 * n * n * n / sec / 1e9);
    }
    if (getenv("DUMP")) { FILE *f = fopen("c_out.bin", "wb"); fwrite(A, 4, n*n, f); fwrite(B, 4, n*n, f); fwrite(C, 4, n*n, f); fclose(f); }
    return 0;
}
