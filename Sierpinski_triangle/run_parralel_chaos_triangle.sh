# Options for the Python command below:
# --N INTEGER (or --points): number of fractal points (default: 1000000).
# --chains INTEGER: number of parallel trajectories (default: 65536).
# --burn-in INTEGER: initial steps discarded per trajectory (default: 32).
# --seed INTEGER: random seed for repeatable results (default: 42).
# --repeats INTEGER: timed GPU runs used for the median (default: 5).
# --no-plot: skip displaying the fractal; show timings only.
# --compare-cpu: also run the CPU version and report the speedup.
# Example: python parallelized_chaos_triangle.py --N 5000000 --no-plot

source /tmp/chaos-triangle-cuda-venv/bin/activate
python parallelized_chaos_triangle.py --N 50000000
