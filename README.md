# Matrix multiplication from scratch: 3 loops to 10,000× faster

The code from the Embracing Low Level video on why matrix multiplication is fast. The same math,
two 1024 × 1024 matrices (2.15 billion operations), written step by step until it is about
10,000× faster than three plain Python loops.

Video: https://www.youtube.com/@EmbracingLowLevel · Website: https://embracinglowlevel.com

| Level | Version | File | Idea |
|---|---|---|---|
| 2 | Python, 3 loops | `matmul.py` | The math exactly as written. Python does a lot of bookkeeping around every multiply |
| 2 | C, same 3 loops (`naive`) | `matmul.c` | No interpreter. The inner loop still jumps down a column of B |
| 3 | C, swap two loops (`swapped`) | `matmul.c` | i-k-j order: the inner loop walks along rows, so every fetched cache line is fully used |
| 4a | C, cache tiles (`blocks`) | `matmul.c` | The textbook trick. On Apple chips it barely helps: the prefetcher already does it |
| 4b | C, register tiles (`registers`) | `matmul.c` | A 4 × 16 block of C stays in registers; each number of B is used 4 times |
| 4c | C, every core (`threads`) | `matmul.c` | The register tiles, with each CPU core taking its own rows |
| 5 | NumPy and the GPU | `fast.py` | The library (Apple Accelerate, OpenBLAS or MKL) and PyTorch on the GPU |

## Run it

```bash
python matmul.py 1024              # about a minute: the three Python loops
```

```bash
clang -O3 -mcpu=native matmul.c -o matmul     # Apple Silicon / ARM
cc -O3 -march=native matmul.c -o matmul -lpthread   # Linux on x86
./matmul 1024                      # all five C versions
./matmul 1024 swapped              # just one
```

```bash
pip install -r requirements.txt
python fast.py 1024                # NumPy, plus the GPU if PyTorch finds one (Metal or CUDA)
```

`n` must be a multiple of 16 for the C code. Every C version prints the middle of 5 timed runs after
one warm-up run. To check that a version computes the right answer:

```bash
DUMP=1 ./matmul 256 threads && python check.py
```

## What we measured (Apple M5, 4 performance + 6 efficiency cores, float32)

| Version | Time (1024) | GFLOPS | vs Python |
|---|---|---|---|
| Python, 3 loops | 55.7 s | 0.039 | 1× |
| C, same 3 loops | 1.05 s | 2.0 | 53× |
| C, swap two loops | 0.059 s | 36.6 | ~950× |
| C, cache tiles | 0.059 s | 36.7 | ~950× |
| C, register tiles | 0.022 s | 98 | ~2,500× |
| C, register tiles on 10 cores | 0.006 s | 381 | ~10,000× |
| NumPy (Apple Accelerate) | 0.001 s | ~2,050 | ~54,000× |
| GPU, PyTorch on Metal | 0.0008 s | ~2,530 | ~65,000× |

The GPU's lead grows with size: at 4096 it reaches ~3,650 GFLOPS against ~2,050 for NumPy.
GFLOPS = 2·n³ operations / seconds / 10⁹.

Your numbers will be different, and that is the interesting part. Things to try:

- Change the cache tile sizes in `blocks` (16, 128, 1024). Does tiling help on your chip?
- Change `R` and `W` in the register tiles (4 × 16). Too big, and the block no longer fits in registers.
- Try bigger `n` and watch the naive version get slower per operation while the others hold up.

## License

MIT
