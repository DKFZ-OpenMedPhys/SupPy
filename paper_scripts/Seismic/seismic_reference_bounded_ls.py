"""
Least-squares references for the seismic study, as quoted in the paper.

Both runs use SciPy's trust-region reflective solver for bound-constrained least
squares (``scipy.optimize.lsq_linear``, at most 50 iterations, LSMR for the
subproblems) with the same box constraint 0 <= x <= 1 as the DROP + box runs in SupPy:

1. exact data, no regularization (100 LSMR iterations per trust-region step)

       min_x ||A x - b||_2^2                         subject to  0 <= x <= 1

2. noisy data, Tikhonov regularization with lambda = 5 (50 LSMR iterations per step)

       min_x ||A x - b||_2^2 + lambda^2 ||x||_2^2    subject to  0 <= x <= 1

   The Tikhonov term is included by appending the rows lambda * I to A and zeros to b.

The script prints runtime, number of iterations, solver status and relative error of
both runs and writes them to ``seismic_reference_bounded_ls.csv``. Runtime: about
10 min for the first and 7 min for the second run (CPU).

Usage
-----
    python seismic_reference_bounded_ls.py                  # both runs
    python seismic_reference_bounded_ls.py --cases noisy    # only one of them
This script was set up with the help of Claude Code.
"""

import argparse
import csv
import os
import time

import numpy as np
import scipy.io
import scipy.sparse as sp
from scipy.optimize import lsq_linear

HERE = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("--data", default=os.path.join(HERE, "data_256_64_128_wave.mat"))
parser.add_argument(
    "--cases",
    nargs="*",
    default=["clean", "noisy"],
    choices=["clean", "noisy"],
    help="runs to perform (default: both)",
)
parser.add_argument("--out", default=os.path.join(HERE, "seismic_reference_bounded_ls.csv"))
args = parser.parse_args()

MAX_ITER = 50  # trust-region iterations of lsq_linear
# (data set, Tikhonov parameter lambda, LSMR iterations inside each trust-region step)
RUNS = [("clean", 0.0, 100), ("noisy", 5.0, 50)]

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
print(f"Loading {os.path.basename(args.data)}")
data = scipy.io.loadmat(args.data)
A = data["A"].tocsr()
x_true = data["x"].ravel()
n = A.shape[1]
print(f"  A {A.shape}, nnz {A.nnz:,}\n")

# ----------------------------------------------------------------------------
# Runs
# ----------------------------------------------------------------------------
results = []
print(
    f"{'data':<6s} {'lambda':>6s} {'time [s]':>9s} {'iters':>6s} {'status':>7s} {'rel. error':>11s}"
)
for case, lam, lsmr_maxiter in RUNS:
    if case not in args.cases:
        continue
    b = (data["b_noise"] if case == "noisy" else data["b"]).ravel()

    t0 = time.perf_counter()
    if lam > 0:  # Tikhonov term as additional rows lambda * I
        A_run = sp.vstack([A, lam * sp.identity(n, format="csr")], format="csr")
        b_run = np.concatenate([b, np.zeros(n)])
    else:
        A_run, b_run = A, b
    res = lsq_linear(A_run, b_run, bounds=(0, 1), max_iter=MAX_ITER, lsmr_maxiter=lsmr_maxiter)
    seconds = time.perf_counter() - t0

    error = np.linalg.norm(res.x - x_true) / np.linalg.norm(x_true)
    print(
        f"{case:<6s} {lam:6g} {seconds:9.1f} {res.nit:6d} {res.status:7d} {error:11.6f}",
        flush=True,
    )
    results.append([case, lam, f"{seconds:.1f}", res.nit, res.status, f"{error:.6f}"])

with open(args.out, "w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    writer.writerow(["data", "lambda", "seconds", "iterations", "status", "rel_error"])
    writer.writerows(results)
print(f"\nResults written to {args.out}")
