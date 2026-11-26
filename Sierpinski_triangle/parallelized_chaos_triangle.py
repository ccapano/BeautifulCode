"""CUDA chaos game: many independent trajectories updated as one matrix.

Let T be the (3, 2) vertex matrix and P the (chains, 2) position matrix.
For a one-hot vertex-selection matrix S of shape (chains, 3), each step is

    P_next = 0.5 * P + 0.5 * S @ T

We gather the selected rows of T instead of allocating S or doing a dense
matrix multiplication. A fused CUDA kernel computes both coordinates.
Each chain retains its previous position; only the chains run in parallel.
After burn-in, their points are collected into an (N, 2) float32 matrix.

CUDA 12 installation: python -m pip install "cupy-cuda12x[ctk]" numpy matplotlib
Example: python parallelized_chaos_triangle.py --no-plot --compare-cpu
"""

import argparse
import random
import time

import numpy as np


A = [0, 0]
B = [0.5, 3**0.5 / 2]
C = [1, 0]
N = 1_000_000


def make_step(cp):
    # One thread per coordinate. Both coordinates use the same chosen vertex.
    return cp.ElementwiseKernel(
        "float32 p, raw int32 choices, raw float32 vertices",
        "float32 q",
        "q = 0.5f * (p + vertices[2 * choices[i / 2] + i % 2]);",
        "chaos_midpoint",
    )


def generate_points(cp, step, n=N, chains=65_536, burn_in=32, seed=42):
    """Return exactly n GPU points, retaining the state of each trajectory."""
    if n < 1 or chains < 1 or burn_in < 0:
        raise ValueError("n and chains must be positive; burn_in must be nonnegative")
    chains = min(chains, n)
    vertices = cp.asarray([A, B, C], dtype=cp.float32)
    positions = cp.empty((chains, 2), dtype=cp.float32)
    positions[:] = vertices.mean(axis=0)  # Start inside the triangle.
    rng = cp.random.RandomState(seed)
    V = cp.empty((n, 2), dtype=cp.float32)

    for iteration in range(burn_in + (n + chains - 1) // chains):
        choices = rng.randint(0, 3, size=chains, dtype=cp.int32)
        step(positions, choices, vertices, positions)
        if iteration >= burn_in:
            start = (iteration - burn_in) * chains
            count = min(chains, n - start)
            V[start:start + count] = positions[:count]
    return V


def cpu_reference(n, seed):
    """Original NumPy/Python single-chain algorithm for a practical comparison.

    Uses float64, as in Chaos_Triangle.py. The GPU uses float32 and multiple
    chains, so this compares generation throughput, not identical samples.
    """
    rng = random.Random(seed)
    V = np.empty((n, 2))
    v = np.mean([A, B, C], axis=0)
    for i in range(n):
        X = np.array(rng.choice([A, B, C]))
        r = X - v
        v = v + 0.5 * r
        V[i] = v
    return V


def plot(V):
    import matplotlib.pyplot as plt

    triangle = np.array([A, B, C, A])
    fig, ax = plt.subplots()
    ax.plot(triangle[:, 0], triangle[:, 1], color="black", linewidth=0.6)
    ax.scatter(V[:, 0], V[:, 1], s=0.2, linewidths=0)
    ax.set_aspect("equal", adjustable="box")
    plt.show()


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", "--N", type=positive_int, default=N,
                        help="number of points to generate (default: %(default)s)")
    parser.add_argument("--chains", type=positive_int, default=65_536)
    parser.add_argument("--burn-in", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=positive_int, default=5)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--compare-cpu", action="store_true")
    args = parser.parse_args()
    if args.burn_in < 0:
        parser.error("--burn-in must be nonnegative")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 2**32 - 1")

    setup_start = time.perf_counter()
    try:
        import cupy as cp
    except ImportError as exc:
        raise SystemExit(
            'CuPy is required. For CUDA 12: python -m pip install "cupy-cuda12x[ctk]"'
        ) from exc
    try:
        device = cp.cuda.Device()
        properties = cp.cuda.runtime.getDeviceProperties(device.id)
        cp.cuda.Stream.null.synchronize()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        raise SystemExit(f"Cannot access a CUDA GPU: {exc}") from exc

    print(f"GPU: {properties['name'].decode()}")
    step = make_step(cp)
    generation_args = (cp, step, args.points, args.chains, args.burn_in, args.seed)
    # Warm up compilation, the random generator and allocations at actual size.
    V = generate_points(*generation_args)
    cp.cuda.Stream.null.synchronize()
    del V
    print(f"Setup + first generation: {time.perf_counter() - setup_start:.3f} s")

    gpu_times = []
    wall_times = []
    for repeat in range(args.repeats):
        start, end = cp.cuda.Event(), cp.cuda.Event()
        wall_start = time.perf_counter()
        start.record()
        V = generate_points(*generation_args)
        end.record()
        end.synchronize()  # CUDA launches are asynchronous: wait before timing.
        wall_times.append(time.perf_counter() - wall_start)
        gpu_times.append(cp.cuda.get_elapsed_time(start, end) / 1000)
        if repeat < args.repeats - 1:
            del V

    gpu_seconds = float(np.median(gpu_times))
    wall_seconds = float(np.median(wall_times))
    print(f"Points: {args.points:,}; parallel chains: {min(args.chains, args.points):,}")
    print(f"Median of {args.repeats} warmed runs (RNG, burn-in and output included):")
    print(f"  CUDA event time: {gpu_seconds * 1000:.3f} ms")
    print(f"  Synchronized wall time: {wall_seconds * 1000:.3f} ms")
    print(f"  Throughput: {args.points / wall_seconds / 1e6:.2f} million points/s")

    if args.compare_cpu:
        cpu_start = time.perf_counter()
        cpu_points = cpu_reference(args.points, args.seed)
        cpu_seconds = time.perf_counter() - cpu_start
        del cpu_points
        print(f"CPU single-chain reference (one run): {cpu_seconds:.3f} s")
        print(f"Generation speedup over original-style loop: {cpu_seconds / wall_seconds:.1f}x")

    if not args.no_plot:
        transfer_start = time.perf_counter()
        host_points = cp.asnumpy(V)
        print(f"GPU-to-CPU copy: {(time.perf_counter() - transfer_start) * 1000:.3f} ms")
        print("Displaying plot; rendering is excluded from generation timings.")
        plot(host_points)


if __name__ == "__main__":
    main()
