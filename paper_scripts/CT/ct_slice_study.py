"""
Slice-wise study of early-stopped TV superiorization for low-dose CT.

Step 1 of 2 (see README.md). Runs the two iterative arms over all slices of the
    LoDoPaB-CT test file ``000``; ``evaluate_all_methods.py`` then builds the table.

For every slice two arms are run from ``x = 0`` with the adaptive-step Landweber
method as the basic algorithm:

* **F** -- feasibility seeking only (``AdaptiveStepLandweberHyperplane``),
* **S** -- the same algorithm superiorized with a TV power-series
  perturbation (``PowerSeriesGradientPerturbation``).

Both arms always run the full ``--max-iter`` iterations.

Results are written incrementally, one ``.npz`` per slice, and a completed
slice is never recomputed unless ``--force`` is given.
This script was set up with the help of Claude Code.
"""

import argparse
import csv
import gc
import os
import time
from pathlib import Path

import cupy as cp
import cupyx.scipy.sparse
import h5py
import numpy as np
import scipy.sparse as sp

from suppy.feasibility import AdaptiveStepLandweberHyperplane
from suppy.perturbations import PowerSeriesGradientPerturbation
from suppy.superiorization import Superiorization

HERE = Path(__file__).resolve().parent

# Location of CT.npz, observation_test/ and ground_truth_test/. Defaults to this
# directory; override with --data-dir or the LODOPAB_DIR environment variable.
DATA_DIR = Path(os.environ.get("LODOPAB_DIR", HERE))
MATRIX_FILE = DATA_DIR / "CT.npz"
OBSERVATION_FILE = DATA_DIR / "observation_test" / "observation_test_000.hdf5"
GROUND_TRUTH_FILE = DATA_DIR / "ground_truth_test" / "ground_truth_test_000.hdf5"


def set_data_dir(path):
    """Point the module at a different copy of the LoDoPaB-CT data."""
    global DATA_DIR, MATRIX_FILE, OBSERVATION_FILE, GROUND_TRUTH_FILE
    DATA_DIR = Path(path).resolve()
    MATRIX_FILE = DATA_DIR / "CT.npz"
    OBSERVATION_FILE = DATA_DIR / "observation_test" / "observation_test_000.hdf5"
    GROUND_TRUTH_FILE = DATA_DIR / "ground_truth_test" / "ground_truth_test_000.hdf5"


N_PIXELS = 362
STOP_LEVEL = 0.01
PROXIMITY_MEASURES = [("p_norm", 2), "max_norm"]

# Perturbation parameters, fixed a priori from an earlier slice-14 sweep.
PERTURBATION_KWARGS = {
    "step_size": 0.99,
    "n_restart": 50,
    "n_red": 4,
    "step_size_modifier": 5,
}

# Overwrites the built-in proximity stopping criterion of both `Feasibility.solve` and
# `Superiorization.solve`, so that every run performs exactly `max_iter` iterations. The
# superiorized criterion requires `stop_objective and stop_prox`, so disabling the proximity
# half is enough there too. This changes only the run length, never the iterates.
NEVER_STOP = {"prox_tol": 0.0, "del_prox_n": 10**9}


class TV_Objective:
    """
    Isotropic total variation of a square image and its subgradient.

    Parameters
    ----------
    N : int
        Side length of the (square) image.
    """

    def __init__(self, N):
        self.N = N
        self.x = None
        self.TV = None
        self.TV_grad = None
        self.TV_ij = None

    def calc_quantities(self, x):
        """Evaluate the TV value and subgradient of the image `x` and cache
        them.
        """
        xp = np if isinstance(x, np.ndarray) else cp
        self.x = x.copy()
        diff_x = xp.diff(x, axis=1)
        diff_y = xp.diff(x, axis=0)
        M1 = xp.pad(diff_x, ((0, 0), (0, 1)), mode="constant")
        M2 = xp.pad(diff_y, ((0, 1), (0, 0)), mode="constant")

        TV_ij = xp.sqrt(M1**2 + M2**2)
        self.TV_ij = TV_ij.copy()
        self.TV = xp.sum(TV_ij)

        TV_ij[TV_ij == 0] = xp.inf  # No contribution to subgradient
        self.TV_grad = xp.zeros_like(TV_ij)
        self.TV_grad -= (M1 + M2) / TV_ij  # contribution from TV of own voxel
        self.TV_grad[1:, :] += diff_y / TV_ij[:-1, :]  # neighbour voxel above
        self.TV_grad[:, 1:] += diff_x / TV_ij[:, :-1]  # neighbour voxel on top

    def objective(self, x):
        """Return the TV value of the flattened image `x`."""
        xp = np if isinstance(x, np.ndarray) else cp
        x = x.reshape((self.N, self.N))
        if self.x is None or not xp.array_equal(self.x, x):
            self.calc_quantities(x)
        return self.TV

    def gradient(self, x):
        """Return the TV subgradient of the flattened image `x`."""
        xp = np if isinstance(x, np.ndarray) else cp
        x = x.reshape((self.N, self.N))
        if self.x is None or not xp.array_equal(self.x, x):
            self.calc_quantities(x)
        return self.TV_grad.reshape((self.N**2))


class VarianceStoppingCriterion:
    """
    Variance-based early-stopping criterion, Nikazad et al. (2022), eq.
    (29).

    Let ``w_k = ||x^k - x^(k-1)|| / ||x^k||``. The criterion triggers at the
    first ``k >= 2`` for which ``var(w_1, ..., w_k) < level``.

    Parameters
    ----------
    level : float
        Variance threshold below which the iteration is considered stopped.
    """

    def __init__(self, level):
        self._last_x = None
        self.w_history = []
        self.variance_history = []
        self.level = level

    def initial_call(self, x, algorithm):
        """Seed the criterion with the starting point and never stop on it."""
        self._last_x = x.copy()
        return False

    def evaluate(self, x, algorithm):
        """Record the step ratio for `x` and report whether the criterion
        triggers.
        """
        self.w_history.append((cp.linalg.norm(x - self._last_x) / cp.linalg.norm(x)).get())
        self._last_x = x.copy()
        self.variance_history.append(np.var(self.w_history))
        # already called once
        if len(self.variance_history) > 1 and self.variance_history[-1] < self.level:
            return True
        return False


def to_numpy(value):
    """
    Convert a CuPy array, or a list of them, to a NumPy array.

    Parameters
    ----------
    value : cp.ndarray or list or array_like
        Value to convert.

    Returns
    -------
    np.ndarray
        The value as a NumPy array.
    """
    if isinstance(value, cp.ndarray):
        return value.get()
    if isinstance(value, list):
        return np.array([np.asarray(to_numpy(v)) for v in value])
    return np.asarray(value)


def first_stop_index(variance_history, level):
    """
    Return the iteration at which `VarianceStoppingCriterion` would have
    stopped.

    This mirrors the online criterion exactly: the check is skipped on the very
    first evaluation and the first triggering index is returned.

    Parameters
    ----------
    variance_history : array_like
        Variance of the step-ratio history after each iteration.
    level : float
        Variance threshold.

    Returns
    -------
    int
        Iteration index at which the criterion triggers, or the index of the
        last recorded iteration if it never triggers.
    """
    for k, variance in enumerate(variance_history, start=1):
        if k > 1 and variance < level:
            return k
    return len(variance_history)


def load_system(dtype):
    """
    Load the system matrix, drop its empty rows and upload it to the GPU.

    The row mask depends on `A` alone, not on the measurement, so the reduced
    matrix is built once and shared by every slice.

    Parameters
    ----------
    dtype : np.dtype
        Precision the operator is stored in on the device.

    Returns
    -------
    A_red_cp : cupyx.scipy.sparse.csr_matrix
        Reduced system matrix on the GPU.
    mask : np.ndarray
        Boolean mask of the retained rows, to be applied to every sinogram.
    """
    A = sp.csr_array(sp.load_npz(MATRIX_FILE))
    mask = np.asarray(A.sum(axis=1)).ravel() > 0
    A_red = A[mask, :]
    del A
    gc.collect()
    # Canonicalize before upload. Without this cuSPARSE reorders the operator on every
    # product; see the module docstring. Cheap (3.2 s) and worth about 30x at runtime.
    A_red.sort_indices()
    if A_red.dtype != dtype:
        A_red = A_red.astype(dtype)
    A_red_cp = cupyx.scipy.sparse.csr_matrix(A_red)
    del A_red
    gc.collect()
    return A_red_cp, mask


def relative_errors(iterates, true_sol):
    """
    Relative reconstruction error of every stored iterate.

    Parameters
    ----------
    iterates : sequence of np.ndarray
        Stored iterates, flattened.
    true_sol : np.ndarray
        Flattened ground truth.

    Returns
    -------
    np.ndarray
        ``||x^k - x*|| / ||x*||`` for every stored iterate.
    """
    norm_true = np.linalg.norm(true_sol)
    return np.array([np.linalg.norm(x_el - true_sol) / norm_true for x_el in iterates])


def tv_values(iterates):
    """
    Total variation of every stored iterate, evaluated on the host.

    Parameters
    ----------
    iterates : sequence of np.ndarray
        Stored iterates, flattened.

    Returns
    -------
    np.ndarray
        TV value of every stored iterate.
    """
    objective = TV_Objective(N=N_PIXELS)
    return np.array([float(objective.objective(np.asarray(x_el))) for x_el in iterates])


def run_arm(algorithm, iterates_attr, x_0, max_iter, solve_kwargs):
    """
    Run one arm to `max_iter` iterations while recording the stopping
    criterion.

    The criterion is driven from the ``callback`` hook, which receives the same
    iterate at the same point in the loop as the built-in
    ``alternative_stopping_criterion`` would, but its verdict is discarded so
    that the run always completes the full budget.

    Parameters
    ----------
    algorithm : Projection
        The algorithm to run; either the basic method or its superiorization.
    iterates_attr : str
        Attribute holding the stored iterates (``all_x`` or ``all_x_basic``).
    x_0 : cp.ndarray
        Starting point.
    max_iter : int
        Number of iterations to perform.
    solve_kwargs : dict
        Extra keyword arguments forwarded to ``solve``.

    Returns
    -------
    dict
        Iterates, the criterion object, the solution and the elapsed time.
    """
    criterion = VarianceStoppingCriterion(STOP_LEVEL)
    criterion.initial_call(x_0, algorithm)

    def record_only(x, k):
        """Record the criterion each iteration without ever stopping the
        run.
        """
        criterion.evaluate(x, algorithm)
        return False

    t_start = time.time()
    solution = algorithm.solve(
        x_0.copy(),
        max_iter=max_iter,
        proximity_measures=PROXIMITY_MEASURES,
        storage=True,
        callback=record_only,
        **NEVER_STOP,
        **solve_kwargs,
    )
    elapsed = time.time() - t_start

    return {
        "iterates": getattr(algorithm, iterates_attr),
        "criterion": criterion,
        "solution": solution,
        "elapsed": elapsed,
    }


def summarize_arm(arm, true_sol, save_images):
    """
    Reduce a completed arm to the quantities that are stored.

    Parameters
    ----------
    arm : dict
        Output of :func:`run_arm`.
    true_sol : np.ndarray
        Flattened ground truth.
    save_images : bool
        Whether to keep the reconstructions at the stopping and oracle points.

    Returns
    -------
    dict
        Curves, scalars and (optionally) images describing the arm.
    """
    iterates = arm["iterates"]
    criterion = arm["criterion"]

    rel_errors = relative_errors(iterates, true_sol)
    k_stop = first_stop_index(criterion.variance_history, STOP_LEVEL)
    k_min = int(rel_errors.argmin())

    result = {
        "rel_errors": rel_errors,
        "tv": tv_values(iterates),
        "w_history": np.asarray(criterion.w_history, dtype=float),
        "variance_history": np.asarray(criterion.variance_history, dtype=float),
        "k_stop": k_stop,
        "k_min": k_min,
        "eps_stop": float(rel_errors[k_stop]),
        "eps_min": float(rel_errors[k_min]),
        "n_iter": len(iterates) - 1,
        "time": arm["elapsed"],
    }
    if save_images:
        result["img_stop"] = np.asarray(iterates[k_stop], dtype=np.float32)
        result["img_min"] = np.asarray(iterates[k_min], dtype=np.float32)
    return result


def run_slice(slice_index, A_red_cp, mask, max_iter, save_images):
    """
    Run both arms on a single slice and return everything worth storing.

    Parameters
    ----------
    slice_index : int
        Index of the slice within the LoDoPaB test file ``000``.
    A_red_cp : cupyx.scipy.sparse.csr_matrix
        Reduced system matrix on the GPU, shared across slices.
    mask : np.ndarray
        Boolean row mask to apply to the sinogram.
    max_iter : int
        Number of iterations per arm.
    save_images : bool
        Whether to store the reconstructions.

    Returns
    -------
    dict
        Arrays and scalars for this slice, ready to be written to an ``.npz``.
    """
    with h5py.File(OBSERVATION_FILE, "r") as handle:
        b = handle["data"][slice_index].flatten()
    with h5py.File(GROUND_TRUTH_FILE, "r") as handle:
        true_sol = handle["data"][slice_index].flatten()

    b_red_cp = cp.asarray(b[mask].astype(A_red_cp.dtype))
    true_sol = np.asarray(true_sol, dtype=np.float64)
    x_0 = cp.zeros(A_red_cp.shape[1])

    # Arm F: feasibility seeking only. A fresh algorithm instance per slice and arm, since
    # the algorithm, the perturbation and the criterion all carry mutable state.
    alg_feasibility = AdaptiveStepLandweberHyperplane(A_red_cp, b_red_cp)
    arm_f = run_arm(alg_feasibility, "all_x", x_0, max_iter, {"del_prox_tol": 1e-10})
    result_f = summarize_arm(arm_f, true_sol, save_images)
    result_f["proximities"] = to_numpy(alg_feasibility.proximities)
    del alg_feasibility, arm_f
    gc.collect()

    # Arm S: the same basic algorithm, superiorized with the TV perturbation.
    objective = TV_Objective(N=N_PIXELS)
    perturbation = PowerSeriesGradientPerturbation(
        objective.objective, objective.gradient, **PERTURBATION_KWARGS
    )
    alg_basic = AdaptiveStepLandweberHyperplane(A_red_cp, b_red_cp)
    alg_superiorization = Superiorization(alg_basic, perturbation)
    arm_s = run_arm(alg_superiorization, "all_x_basic", x_0, max_iter, {})
    result_s = summarize_arm(arm_s, true_sol, save_images)
    result_s["proximities"] = to_numpy(alg_superiorization.proximities_basic)
    del alg_basic, alg_superiorization, perturbation, arm_s
    gc.collect()

    stored = {"slice": slice_index, "max_iter": max_iter, "stop_level": STOP_LEVEL}
    for arm_name, result in (("feasibility", result_f), ("superiorization", result_s)):
        for key, value in result.items():
            stored[f"{key}_{arm_name}"] = value
    return stored


def slice_path(out_dir, slice_index):
    """Return the result file path for a slice."""
    return out_dir / f"slice_{slice_index:03d}.npz"


def save_slice(out_dir, slice_index, stored):
    """Write a slice result atomically, so an interrupted run leaves no corrupt
    file.
    """
    final = slice_path(out_dir, slice_index)
    temporary = final.with_suffix(".npz.tmp")
    with open(temporary, "wb") as handle:
        np.savez(handle, **stored)
    os.replace(temporary, final)


def parse_slices(spec, n_slices):
    """
    Parse a slice specification such as ``"0-9,14,20"``.

    Parameters
    ----------
    spec : str or None
        Comma-separated indices and inclusive ranges. ``None`` selects all.
    n_slices : int
        Number of slices available.

    Returns
    -------
    list of int
        Sorted, de-duplicated slice indices.
    """
    if spec is None:
        return list(range(n_slices))

    selected = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-")
            selected.update(range(int(start), int(end) + 1))
        else:
            selected.add(int(part))

    out_of_range = [index for index in selected if not 0 <= index < n_slices]
    if out_of_range:
        raise ValueError(f"slice indices out of range 0..{n_slices - 1}: {sorted(out_of_range)}")
    return sorted(selected)


SUMMARY_FIELDS = [
    "slice",
    "eps_stop_feasibility",
    "eps_stop_superiorization",
    "delta_eps_stop",
    "eps_min_feasibility",
    "eps_min_superiorization",
    "k_stop_feasibility",
    "k_stop_superiorization",
    "k_min_feasibility",
    "k_min_superiorization",
    "tv_stop_feasibility",
    "tv_stop_superiorization",
    "prox_stop_feasibility",
    "prox_stop_superiorization",
    "time_feasibility",
    "time_superiorization",
]


def summary_row(stored):
    """
    Build one summary row from a stored slice result.

    Parameters
    ----------
    stored : Mapping
        Contents of a slice ``.npz`` (or the dict about to be written).

    Returns
    -------
    dict
        One row keyed by :data:`SUMMARY_FIELDS`.
    """
    row = {"slice": int(stored["slice"])}
    for arm in ("feasibility", "superiorization"):
        k_stop = int(stored[f"k_stop_{arm}"])
        row[f"eps_stop_{arm}"] = float(stored[f"eps_stop_{arm}"])
        row[f"eps_min_{arm}"] = float(stored[f"eps_min_{arm}"])
        row[f"k_stop_{arm}"] = k_stop
        row[f"k_min_{arm}"] = int(stored[f"k_min_{arm}"])
        row[f"tv_stop_{arm}"] = float(np.asarray(stored[f"tv_{arm}"])[k_stop])
        row[f"prox_stop_{arm}"] = float(np.asarray(stored[f"proximities_{arm}"])[k_stop, 0])
        row[f"time_{arm}"] = float(stored[f"time_{arm}"])
    row["delta_eps_stop"] = row["eps_stop_superiorization"] - row["eps_stop_feasibility"]
    return row


def write_summary(out_dir):
    """
    Rebuild ``summary.csv`` from every slice result present on disk.

    Parameters
    ----------
    out_dir : Path
        Directory holding the per-slice ``.npz`` files.

    Returns
    -------
    list of dict
        The rows that were written, ordered by slice index.
    """
    rows = []
    for path in sorted(out_dir.glob("slice_*.npz")):
        with np.load(path) as stored:
            rows.append(summary_row(stored))
    rows.sort(key=lambda row: row["slice"])

    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def report(rows):
    """
    Print the per-slice relative errors and the paired aggregate.

    Parameters
    ----------
    rows : list of dict
        Summary rows as produced by :func:`summary_row`.
    """
    if not rows:
        print("no results yet")
        return

    print()
    print("relative error at the stopping point, per slice")
    print(f"{'slice':>5}  {'feasibility':>11}  {'superiorized':>12}  {'delta':>8}  {'k_stop':>12}")
    for row in rows:
        k_stops = f"{row['k_stop_feasibility']}/{row['k_stop_superiorization']}"
        print(
            f"{row['slice']:>5}  {row['eps_stop_feasibility']:>11.4f}  "
            f"{row['eps_stop_superiorization']:>12.4f}  {row['delta_eps_stop']:>+8.4f}  "
            f"{k_stops:>12}"
        )

    deltas = np.array([row["delta_eps_stop"] for row in rows])
    eps_f = np.array([row["eps_stop_feasibility"] for row in rows])
    eps_s = np.array([row["eps_stop_superiorization"] for row in rows])
    k_stop_f = np.array([row["k_stop_feasibility"] for row in rows])
    k_stop_s = np.array([row["k_stop_superiorization"] for row in rows])

    print()
    print(f"slices: {len(rows)}")
    print(
        f"  eps_stop feasibility    median {np.median(eps_f):.4f}   "
        f"IQR [{np.percentile(eps_f, 25):.4f}, {np.percentile(eps_f, 75):.4f}]"
    )
    print(
        f"  eps_stop superiorized   median {np.median(eps_s):.4f}   "
        f"IQR [{np.percentile(eps_s, 25):.4f}, {np.percentile(eps_s, 75):.4f}]"
    )
    print(
        f"  paired delta            median {np.median(deltas):+.4f}  "
        f"IQR [{np.percentile(deltas, 25):+.4f}, {np.percentile(deltas, 75):+.4f}]"
    )
    print(f"  superiorization better on {int((deltas < 0).sum())} of {len(deltas)} slices")
    print(
        f"  k_stop feasibility      min {k_stop_f.min()}  median "
        f"{int(np.median(k_stop_f))}  max {k_stop_f.max()}"
    )
    print(
        f"  k_stop superiorized     min {k_stop_s.min()}  median "
        f"{int(np.median(k_stop_s))}  max {k_stop_s.max()}"
    )

    if len(deltas) >= 2 and np.any(deltas != 0):
        from scipy.stats import wilcoxon

        statistic, p_value = wilcoxon(deltas)
        print(f"  Wilcoxon signed-rank    W = {statistic:.1f}, p = {p_value:.3e}")

    print()
    print(
        "Note: the perturbation parameters were tuned on slice 14, which should "
        "therefore be reported separately from the aggregate."
    )


def main():
    """Parse the command line and run the study."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--slices", default=None, help='e.g. "0-9,14" (default: all)')
    parser.add_argument("--max-iter", type=int, default=300, help="iterations per arm")
    parser.add_argument("--out", default="results_slice_study", help="output directory")
    parser.add_argument("--data-dir", default=None, help="where CT.npz and the HDF5 files live")
    parser.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    parser.add_argument("--force", action="store_true", help="recompute completed slices")
    parser.add_argument("--no-images", action="store_true", help="do not store reconstructions")
    parser.add_argument("--summary-only", action="store_true", help="rebuild summary.csv only")
    args = parser.parse_args()
    if args.data_dir is not None:
        set_data_dir(args.data_dir)
    for required in (MATRIX_FILE, OBSERVATION_FILE, GROUND_TRUTH_FILE):
        if not required.exists():
            raise SystemExit(f"missing {required} -- use --data-dir to point at the data")

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = HERE / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.summary_only:
        report(write_summary(out_dir))
        return

    with h5py.File(GROUND_TRUTH_FILE, "r") as handle:
        n_slices = handle["data"].shape[0]
    slices = parse_slices(args.slices, n_slices)

    pending = [s for s in slices if args.force or not slice_path(out_dir, s).exists()]
    print(f"{len(slices)} slices requested, {len(pending)} to compute, results in {out_dir}")
    if not pending:
        report(write_summary(out_dir))
        return

    t_setup = time.time()
    A_red_cp, mask = load_system(np.dtype(args.dtype))
    print(f"system matrix {A_red_cp.shape} ({args.dtype}) on GPU in {time.time() - t_setup:.1f} s")

    t_study = time.time()
    for position, slice_index in enumerate(pending, start=1):
        stored = run_slice(slice_index, A_red_cp, mask, args.max_iter, not args.no_images)
        save_slice(out_dir, slice_index, stored)
        row = summary_row(stored)
        elapsed = time.time() - t_study
        remaining = elapsed / position * (len(pending) - position)
        print(
            f"[{position}/{len(pending)}] slice {slice_index:3d}  "
            f"eps_stop F {row['eps_stop_feasibility']:.4f} / S "
            f"{row['eps_stop_superiorization']:.4f}  "
            f"(eps_min {row['eps_min_feasibility']:.4f} / {row['eps_min_superiorization']:.4f})  "
            f"k_stop {row['k_stop_feasibility']}/{row['k_stop_superiorization']}  "
            f"{row['time_feasibility'] + row['time_superiorization']:.1f} s  "
            f"eta {remaining / 60:.0f} min",
            flush=True,
        )
        del stored
        gc.collect()

    print(f"\ndone in {(time.time() - t_study) / 60:.1f} min")
    report(write_summary(out_dir))


if __name__ == "__main__":
    main()
