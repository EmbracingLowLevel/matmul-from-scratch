"""Level 2: matrix multiply with three plain Python loops.  python matmul.py 256"""
import random, sys, time

n = int(sys.argv[1]) if len(sys.argv) > 1 else 256
A = [[random.random() for _ in range(n)] for _ in range(n)]
B = [[random.random() for _ in range(n)] for _ in range(n)]
C = [[0.0] * n for _ in range(n)]

t = time.perf_counter()
for i in range(n):
    for j in range(n):
        s = 0.0
        for k in range(n):
            s += A[i][k] * B[k][j]
        C[i][j] = s
sec = time.perf_counter() - t
print(f"python loops  n={n}  {sec:8.3f} s  {2 * n**3 / sec / 1e9:8.3f} GFLOPS")
