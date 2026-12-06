"""Level 5: what the experts use. NumPy (Apple Accelerate on a Mac) and PyTorch on the GPU.  python fast.py 1024"""
import sys, time
import numpy as np

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
A = np.random.rand(n, n).astype(np.float32)
B = np.random.rand(n, n).astype(np.float32)

def best(f, runs=30):
    for _ in range(5): f()                  # warm up (the GPU needs a few runs to settle)
    ts = []
    for _ in range(runs):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return sorted(ts)[len(ts) // 2]         # median

sec = best(lambda: A @ B)
print(f"numpy         n={n}  {sec:8.4f} s  {2 * n**3 / sec / 1e9:8.1f} GFLOPS")

try:
    import torch
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else None
    if dev:
        a, b = torch.from_numpy(A).to(dev), torch.from_numpy(B).to(dev)
        sync = torch.mps.synchronize if dev == "mps" else torch.cuda.synchronize
        sec = best(lambda: (a @ b, sync()))
        print(f"gpu ({dev})     n={n}  {sec:8.4f} s  {2 * n**3 / sec / 1e9:8.1f} GFLOPS")
except ImportError:
    print("(install torch to time the GPU)")
