"""Check that the C versions compute the right answer.  DUMP=1 ./matmul 256 threads && python check.py"""
import numpy as np

raw = np.fromfile("c_out.bin", dtype=np.float32)
n = int(round((raw.size / 3) ** 0.5))
A, B, C = raw.reshape(3, n, n)
ref = A.astype(np.float64) @ B.astype(np.float64)    # the exact answer, in 64-bit
err = np.abs(C - ref).max() / np.abs(ref).max()
print(f"n={n}  largest relative error: {err:.1e}  ({'ok' if err < 1e-4 else 'WRONG'})")  # float32 rounding: ~1e-6
