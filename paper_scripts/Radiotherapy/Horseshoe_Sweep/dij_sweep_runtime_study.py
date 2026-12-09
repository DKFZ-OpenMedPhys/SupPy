"""Runtime study of the TG119 split-feasibility / superiorization setup over a
sweep of dose-influence matrices of different sizes.

This file was set up with the help of Claude Code.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import gc
import json
import os
import random
import subprocess
import time
import traceback

import h5py
import numpy as np
from scipy import sparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import cupy as cp  # noqa: E402

from suppy.feasibility import CQAlgorithm, ExtrapolatedLandweberHyperslab  # noqa: E402
from suppy.projections import BoxProjection, MaxDVHProjection, MinDVHProjection  # noqa: E402
from suppy.projections import SequentialProjection  # noqa: E402
from suppy.perturbations import PowerSeriesGradientPerturbation  # noqa: E402
from suppy.superiorization import SplitSuperiorization  # noqa: E402
from suppy.utils import calc_dvh  # noqa: E402


# --------------------------------------------------------------------------- #
# Problem definition (identical to TG119_starting_point.ipynb)
# --------------------------------------------------------------------------- #

ORGANS_C = ["OuterTarget"]
ORGANS_Q = ["Core", "OuterTarget"]
ORGANS_SUP = ["BODY"]

# Prescription / constraint levels in Gy (total dose; divided by the number of
# fractions further down).
D_MIN_TARGET = 58.0
D_MAX_TARGET = 68.0
DVH_CORE_D_MAX = 10.0
DVH_CORE_V_MAX = 0.05
DVH_TARGET_D_MAX = 65.0
DVH_TARGET_V_MAX = 0.05
DVH_TARGET_D_MIN = 60.0
DVH_TARGET_V_MIN = 0.95

# ColorBrewer Dark2 - the qualitative palette already used for the TG119
# figures.  Colour carries the structure, line style carries the configuration,
# so identity is never encoded by colour alone.
# Only the C / Q / BODY row blocks go to the GPU, not the full matrix.  BODY is
# the external contour and therefore holds almost every non-zero, while the
# target rows are counted twice (once in the C block, once in the Q block).  The
# net factor measured over the sweep is very stable at ~1.065, which is what the
# device memory estimate in the sweep table is based on.
GPU_NNZ_RATIO = 1.07

STRUCTURE_COLORS = ["#1b9e77", "#7570b3", "#d95f02"]
CONFIG_COLORS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]
CONFIG_LINESTYLES = ["-.", "-", "--", ":", (0, (3, 1, 1, 1))]


class objectives:
    """Weighted sum of dose objectives, evaluated through a dose-influence
    matrix.

    Kept identical to the class defined in ``TG119_starting_point.ipynb``.

    Parameters
    ----------
    objectives : list
        Objective instances exposing ``objective_value`` / ``objective_gradient``.
    penalties : list
        One scalar weight per objective.
    dij : cupyx.scipy.sparse.spmatrix
        Dose-influence matrix mapping fluence to dose.
    """

    def __init__(self, objectives: list, penalties: list, dij):
        self.objectives = objectives
        self.penalties = penalties
        self.dij = dij

    def objective_value(self, x):
        """Return the weighted objective value at fluence *x*."""
        d = self.dij @ x
        return sum(f.objective_value(d) * p for f, p in zip(self.objectives, self.penalties))

    def objective_gradient(self, x):
        """Return the gradient of the weighted objective at fluence *x*."""
        d = self.dij @ x
        return (
            sum(f.objective_gradient(d) * p for f, p in zip(self.objectives, self.penalties))
            @ self.dij
        )


class MeanDose:
    """Mean dose over a set of voxels.

    Kept identical to the class defined in ``TG119_starting_point.ipynb``.

    Parameters
    ----------
    idxs : npt.ArrayLike
        Voxel indices (integer array or boolean mask).
    """

    def __init__(self, idxs):
        self.idxs = idxs
        self.length = self.idxs.sum() if self.idxs.dtype == bool else len(self.idxs)

    def objective_value(self, x):
        """Return the mean dose at dose vector *x*."""
        return 1 / self.length * ((x[self.idxs]).sum())

    def objective_gradient(self, x):
        """Return the gradient of the objective with respect to *x*."""
        xp = cp if isinstance(x, cp.ndarray) else np
        grad = xp.zeros(x.shape[0])
        grad[self.idxs] = 1 / self.length * np.ones(self.length)
        return grad


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #


def _h5_str(dataset) -> str:
    """Decode a MATLAB char array stored as uint16 into a Python string."""
    return "".join(chr(int(c)) for c in np.asarray(dataset).ravel())


def read_meta(path: str, itemsize: int = 8) -> dict:
    """Read the ``meta`` group (and a few ``pln`` fields) of a sweep file.

    Only the tiny metadata datasets are touched, so this is cheap even for the
    multi-GB files.

    Parameters
    ----------
    path : str
        Path to a MATLAB v7.3 sweep file.
    itemsize : int, optional
        Bytes per matrix entry (8 for float64), used for the memory estimates.

    Returns
    -------
    dict
        Metadata of the data set, including the estimated host memory needed to
        load it (``est_host_gb``) and the estimated device memory the row blocks
        will occupy (``est_device_gb``).
    """
    out = {"name": os.path.splitext(os.path.basename(path))[0], "file": path}
    out["file_gb"] = os.path.getsize(path) / 2**30
    with h5py.File(path, "r") as f:
        meta = f["meta"]
        for key in meta:
            dset = meta[key]
            if dset.dtype == np.float64:
                values = np.asarray(dset[()]).ravel()
                out[key] = float(values[0]) if values.size == 1 else values.copy()
        try:
            out["numOfFractions"] = float(np.asarray(f["pln"]["numOfFractions"][()]).ravel()[0])
        except KeyError:
            out["numOfFractions"] = 30.0
    nnz = int(out.get("nnz", 0))
    per_nnz = itemsize + 4  # data + int32 column index
    # Host: the CSC matrix, plus the CSR copy scipy builds in tocsr().
    out["est_host_gb"] = 2 * nnz * per_nnz / 2**30
    # Device: only the C / Q / BODY row blocks, see GPU_NNZ_RATIO.
    out["est_device_gb"] = nnz * GPU_NNZ_RATIO * per_nnz / 2**30
    # Unsorted column indices force cusparse.csrsort, which allocates a
    # permutation array (int32 per non-zero) and a full copy of the data on top.
    out["est_device_unsorted_gb"] = (
        out["est_device_gb"] + nnz * GPU_NNZ_RATIO * (itemsize + 4) / 2**30
    )
    return out


def _read_cst(f: h5py.File, key: str) -> tuple:
    """Read structure names and dose-grid voxel indices from a matRad ``cst``
    cell.

    MATLAB stores the ``nStructs x 6`` cell transposed in HDF5, so the dataset
    normally has shape ``(6, nStructs)``; the orientation is verified rather
    than assumed.

    Parameters
    ----------
    f : h5py.File
        Open sweep file.
    key : str
        Name of the cell array, e.g. ``"cstOnDoseGrid"``.

    Returns
    -------
    tuple
        ``(labels, idxs)`` - structure names and 0-based voxel index arrays.
    """
    cst = f[key]
    transposed = cst.shape[0] == 6
    if not transposed and cst.shape[1] != 6:
        raise ValueError(f"unexpected {key} shape {cst.shape}")

    def cell(field: int, struct: int):
        return f[cst[field, struct]] if transposed else f[cst[struct, field]]

    n_structs = cst.shape[1] if transposed else cst.shape[0]
    labels, idxs = [], []
    for j in range(n_structs):
        labels.append(_h5_str(cell(1, j)))
        inner = cell(3, j)
        voxels = np.asarray(f[inner[0, 0]][()]).ravel().astype(np.int64) - 1
        idxs.append(voxels)
    return labels, idxs


def load_dataset(path: str) -> tuple:
    """Load the dose-influence matrix and the dose-grid structures of a sweep
    file.

    Parameters
    ----------
    path : str
        Path to a MATLAB v7.3 sweep file.

    Returns
    -------
    tuple
        ``(A, labels, idxs, timings)`` where ``A`` is a host CSR matrix
        (voxels x bixels), ``labels``/``idxs`` describe the structures on the
        dose grid and ``timings`` holds the read and the CSC->CSR times.
    """
    timings = {}
    t0 = time.perf_counter()
    with h5py.File(path, "r") as f:
        group = f[f["dij"]["physicalDose"][0, 0]]
        n_rows = int(group.attrs["MATLAB_sparse"])
        data = np.asarray(group["data"][()], dtype=np.float64)
        indices = group["ir"][()].astype(np.int32)
        indptr = group["jc"][()].astype(np.int32)
        labels, idxs = _read_cst(f, "cstOnDoseGrid")
    timings["t_read"] = time.perf_counter() - t0

    # MATLAB sparse matrices are stored column-compressed.
    t0 = time.perf_counter()
    A = sparse.csc_matrix((data, indices, indptr), shape=(n_rows, indptr.size - 1))
    del data, indices, indptr
    A = A.tocsr()
    gc.collect()
    timings["t_tocsr"] = time.perf_counter() - t0
    return A, labels, idxs, timings


def csr_indices_sorted(A: sparse.csr_matrix) -> bool:
    """Check whether the column indices of every row of *A* are strictly
    increasing.

    ``scipy``'s ``has_sorted_indices`` is a cached flag that can be ``False``
    even when the data happens to be sorted; this looks at the data itself.

    Parameters
    ----------
    A : scipy.sparse.csr_matrix
        Matrix to check.

    Returns
    -------
    bool
        True if all rows have sorted column indices.
    """
    if A.nnz < 2:
        return True
    diffs = np.diff(A.indices)
    boundary = np.zeros(diffs.size, dtype=bool)
    starts = A.indptr[1:-1]
    starts = starts[(starts > 0) & (starts <= diffs.size)]
    boundary[starts - 1] = True
    return bool(np.all((diffs > 0) | boundary))


def scramble_csr(A: sparse.csr_matrix) -> sparse.csr_matrix:
    """Return a copy of *A* with the column indices of every row reversed.

    The matrix it returns represents exactly the same operator but has
    maximally unsorted column indices.  ``cupyx.scipy.sparse`` re-derives
    ``has_sorted_indices`` on the device and, when the indices really are
    unsorted, calls ``cusparse.csrsort`` - which allocates a scratch buffer, an
    ``nnz``-long permutation array and a full copy of ``data`` on top of the
    matrix itself.  This variant makes that cost measurable even when the row
    slicing happens to leave the ordering intact.

    Parameters
    ----------
    A : scipy.sparse.csr_matrix
        Matrix to scramble.

    Returns
    -------
    scipy.sparse.csr_matrix
        Copy with reversed within-row ordering.
    """
    counts = np.diff(A.indptr)
    starts = np.repeat(A.indptr[:-1], counts)
    ends = np.repeat(A.indptr[1:], counts)
    order = starts + ends - 1 - np.arange(A.nnz)
    B = sparse.csr_matrix((A.data[order], A.indices[order], A.indptr.copy()), shape=A.shape)
    B.has_sorted_indices = False
    return B


# --------------------------------------------------------------------------- #
# GPU helpers
# --------------------------------------------------------------------------- #


def gpu_free_all() -> None:
    """Release every cached block of the cupy memory pools."""
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def device_free_gb() -> float:
    """Return the currently free device memory in GiB."""
    return cp.cuda.Device().mem_info[0] / 2**30


def warm_up_cuda() -> None:
    """Initialise the CUDA context and the cuSPARSE handle.

    The very first GPU call of a process pays for context creation and library
    loading.  Doing that here keeps it out of the first measured conversion,
    which would otherwise look far more expensive than it is.

    This only covers *software* warm-up; see :func:`warm_up_gpu` for driving the
    device to its sustained clock state.
    """
    tiny = cp.sparse.csr_matrix(sparse.eye(8, format="csr", dtype=np.float64))
    for _ in range(2):
        _ = tiny @ cp.ones(8)
    cp.cuda.Stream.null.synchronize()
    del tiny
    gpu_free_all()


def gpu_telemetry() -> dict:
    """Query SM clock, temperature, power and throttle reasons via ``nvidia-
    smi``.

    Returns NaNs (and an empty throttle string) if ``nvidia-smi`` is unavailable,
    so callers never have to guard the call.

    Returns
    -------
    dict
        ``sm_clock_mhz``, ``gpu_temp_c``, ``gpu_power_w`` and ``throttle``.
    """
    blank = {
        "sm_clock_mhz": float("nan"),
        "gpu_temp_c": float("nan"),
        "gpu_power_w": float("nan"),
        "throttle": "",
    }
    fields = "clocks.sm,temperature.gpu,power.draw,clocks_throttle_reasons.active"
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        parts = [p.strip() for p in raw.strip().splitlines()[0].split(",")]
        return {
            "sm_clock_mhz": float(parts[0]),
            "gpu_temp_c": float(parts[1]),
            "gpu_power_w": float(parts[2]),
            "throttle": parts[3],
        }
    except Exception:  # noqa: BLE001 - telemetry must never break the sweep
        return blank


def warm_up_gpu(
    config: str,
    gpu_blocks: dict,
    bounds: dict,
    frac: float,
    x0,
    seconds: float,
    chunk_iters: int,
) -> dict:
    """Drive the GPU to its sustained clock state with representative work.

    A laptop GPU starts a burst at boost clocks and settles to a markedly lower
    sustained clock once it heats up, so the first configuration measured in a
    process is timed under conditions the later ones never see.  In the stopped
    sweep the first data set came in at 17 ms/iter for feasibility seeking while
    everything after it sat at ~30 - the same code, a different clock.

    This runs the configuration that is about to be timed, discarding the
    results, until ``seconds`` have elapsed.  Using the real configuration (not a
    synthetic load) means the caches, the memory pool and the clocks all settle
    into the state the measured run will actually see.

    Parameters
    ----------
    config : str
        Key into :data:`CONFIGS` - the configuration about to be timed.
    gpu_blocks : dict
        Device CSR blocks.
    bounds : dict
        Per-organ row ranges inside each block.
    frac : float
        Number of fractions.
    x0 : cupy.ndarray
        Starting point.
    seconds : float
        How long to keep the device busy.  Zero disables the warm-up.
    chunk_iters : int
        Iterations per discarded run; small enough to check the clock often,
        large enough not to be dominated by set-up.

    Returns
    -------
    dict
        Telemetry after the warm-up, plus ``warmup_runs`` and ``warmup_s``.
    """
    if seconds <= 0:
        return {**gpu_telemetry(), "warmup_runs": 0, "warmup_s": 0.0}
    start = time.perf_counter()
    runs = 0
    while time.perf_counter() - start < seconds:
        run_config(config, gpu_blocks, bounds, frac, x0, chunk_iters, 0, timed=False)
        runs += 1
    return {
        **gpu_telemetry(),
        "warmup_runs": runs,
        "warmup_s": time.perf_counter() - start,
    }


class PoolWatch:
    """Context manager measuring the cupy memory pool growth of a code block.

    The pool never shrinks on its own, so ``total_bytes()`` acts as a
    high-water mark for everything allocated inside the block - including the
    scratch buffers cuSPARSE requests.

    Attributes
    ----------
    peak_gb : float
        Pool growth over the block in GiB.
    device_used_gb : float
        Device memory consumed over the block in GiB, as reported by the driver.
    """

    def __enter__(self):
        gpu_free_all()
        cp.cuda.Stream.null.synchronize()
        self._base = cp.get_default_memory_pool().total_bytes()
        self._free0 = cp.cuda.Device().mem_info[0]
        self.peak_gb = float("nan")
        self.device_used_gb = float("nan")
        return self

    def __exit__(self, *exc):
        cp.cuda.Stream.null.synchronize()
        self.peak_gb = (cp.get_default_memory_pool().total_bytes() - self._base) / 2**30
        self.device_used_gb = (self._free0 - cp.cuda.Device().mem_info[0]) / 2**30
        return False


OOM_ERRORS = (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError, MemoryError)


def prepare_variant(A: sparse.csr_matrix, variant: str) -> tuple:
    """Produce the host matrix for one index-ordering variant.

    ``"sorted"`` mutates *A* in place, so it must be the last variant applied
    to a given block.

    Parameters
    ----------
    A : scipy.sparse.csr_matrix
        The block as it comes out of the row slicing.
    variant : {"as_sliced", "sorted", "scrambled"}
        Which ordering to produce.

    Returns
    -------
    tuple
        ``(matrix, t_prep)``.
    """
    if variant == "as_sliced":
        return A, 0.0
    t0 = time.perf_counter()
    if variant == "sorted":
        A.sort_indices()
        return A, time.perf_counter() - t0
    if variant == "scrambled":
        return scramble_csr(A), time.perf_counter() - t0
    raise ValueError(f"unknown variant {variant!r}")


def to_gpu_measured(A_cpu: sparse.csr_matrix, variant: str, t_prep: float) -> tuple:
    """Move a host CSR matrix to the GPU, timing every stage.

    The first matrix-vector product is included because that is where cuSPARSE
    sorts unsorted column indices - and therefore where the device memory
    actually blows up.

    Parameters
    ----------
    A_cpu : scipy.sparse.csr_matrix
        Host matrix, already prepared by :func:`prepare_variant`.
    variant : str
        Name of the ordering variant (recorded in the result).
    t_prep : float
        Time :func:`prepare_variant` needed for this variant.

    Returns
    -------
    tuple
        ``(A_gpu, record)``.  ``A_gpu`` is ``None`` if the transfer ran out of
        memory; ``record`` always holds the timings and the memory high-water
        mark.
    """
    record = {
        "variant": variant,
        "flag_sorted_before": bool(A_cpu.has_sorted_indices),
        "actually_sorted_before": csr_indices_sorted(A_cpu),
        "t_prep": t_prep,
        "t_transfer": float("nan"),
        "t_first_spmv": float("nan"),
        "peak_gpu_gb": float("nan"),
        "device_used_gb": float("nan"),
        "status": "ok",
        "error": "",
    }

    A_gpu = None
    watch = PoolWatch()
    try:
        with watch:
            t0 = time.perf_counter()
            A_gpu = cp.sparse.csr_matrix(A_cpu)
            cp.cuda.Stream.null.synchronize()
            record["t_transfer"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            probe = A_gpu @ cp.ones(A_gpu.shape[1])
            cp.cuda.Stream.null.synchronize()
            record["t_first_spmv"] = time.perf_counter() - t0
            del probe
    except OOM_ERRORS as exc:
        record["status"] = "oom"
        record["error"] = f"{type(exc).__name__}: {exc}"
        A_gpu = None
        gpu_free_all()
    record["peak_gpu_gb"] = watch.peak_gb
    record["device_used_gb"] = watch.device_used_gb
    return A_gpu, record


# --------------------------------------------------------------------------- #
# Problem assembly
# --------------------------------------------------------------------------- #


def row_blocks(A: sparse.csr_matrix, idxs_map: dict) -> tuple:
    """Slice the C / Q / superiorization row blocks out of the full matrix.

    Parameters
    ----------
    A : scipy.sparse.csr_matrix
        Full dose-influence matrix (voxels x bixels).
    idxs_map : dict
        Mapping of structure name to dose-grid voxel indices.

    Returns
    -------
    tuple
        ``(blocks, bounds, t_slice)`` - the three host CSR blocks, the per-organ
        row ranges inside each block and the slicing time.
    """
    blocks, bounds = {}, {}
    t0 = time.perf_counter()
    for key, organs in (("c", ORGANS_C), ("q", ORGANS_Q), ("sup", ORGANS_SUP)):
        offsets, start = {}, 0
        for organ in organs:
            offsets[organ] = (start, start + len(idxs_map[organ]))
            start += len(idxs_map[organ])
        rows = np.concatenate([idxs_map[organ] for organ in organs])
        blocks[key] = A[rows, :]
        bounds[key] = offsets
    return blocks, bounds, time.perf_counter() - t0


def build_basic_algorithm(gpu_blocks: dict, bounds: dict, frac: float) -> CQAlgorithm:
    """Build the CQ split-feasibility algorithm of the TG119 notebook.

    Parameters
    ----------
    gpu_blocks : dict
        Device CSR blocks under the keys ``"c"``, ``"q"`` and ``"sup"``.
    bounds : dict
        Per-organ row ranges inside each block.
    frac : float
        Number of fractions; all dose levels are per fraction.

    Returns
    -------
    CQAlgorithm
        The basic feasibility-seeking algorithm.
    """
    dij_c, dij_q = gpu_blocks["c"], gpu_blocks["q"]
    d_min_c = cp.ones(dij_c.shape[0]) * D_MIN_TARGET / frac
    d_max_c = cp.ones(dij_c.shape[0]) * D_MAX_TARGET / frac

    c_projection = SequentialProjection(
        [
            ExtrapolatedLandweberHyperslab(dij_c, d_min_c, d_max_c),
            BoxProjection(0, np.inf),
        ]
    )
    core = cp.arange(bounds["q"]["Core"][0], bounds["q"]["Core"][1])
    target = cp.arange(bounds["q"]["OuterTarget"][0], bounds["q"]["OuterTarget"][1])
    q_projection = SequentialProjection(
        [
            MaxDVHProjection(DVH_CORE_D_MAX / frac, DVH_CORE_V_MAX, idx=core, relaxation=0.1),
            SequentialProjection(
                [
                    MaxDVHProjection(DVH_TARGET_D_MAX / frac, DVH_TARGET_V_MAX, idx=target),
                    MinDVHProjection(DVH_TARGET_D_MIN / frac, DVH_TARGET_V_MIN, idx=target),
                ]
            ),
        ],
        relaxation=1.9,
    )
    return CQAlgorithm(
        dij_q,
        C_projection=c_projection,
        Q_projection=q_projection,
        algorithmic_relaxation=float(1 / (dij_q.data**2).sum()),
    )


def build_objective(gpu_blocks: dict, bounds: dict) -> objectives:
    """Build the mean-BODY-dose objective used for the perturbation.

    Parameters
    ----------
    gpu_blocks : dict
        Device CSR blocks.
    bounds : dict
        Per-organ row ranges inside each block.

    Returns
    -------
    objectives
        The weighted objective wrapper.
    """
    body = cp.arange(bounds["sup"]["BODY"][0], bounds["sup"]["BODY"][1])
    return objectives([MeanDose(body)], [100], gpu_blocks["sup"])


# Configurations compared in the study.  ``perturbation`` is None for pure
# feasibility seeking; otherwise it holds the keyword arguments of
# PowerSeriesGradientPerturbation.
CONFIGS = {
    "feasibility": {
        "label": "Feasibility seeking (CQ)",
        "perturbation": None,
    },
    "sup_ps_0.95": {
        "label": "Superiorization, power series 0.95",
        "perturbation": dict(step_size=0.95, step_size_modifier=1, n_restart=500),
    },
    "sup_ps_0.70": {
        "label": "Superiorization, power series 0.70",
        "perturbation": dict(step_size=0.70, step_size_modifier=1, n_restart=500),
    },
    "sup_ps_0.95_norestart": {
        "label": "Superiorization, power series 0.95, no restart",
        "perturbation": dict(step_size=0.95, step_size_modifier=1),
    },
}

DEFAULT_CONFIGS = ["feasibility", "sup_ps_0.70"]


def never_stop(x, alg) -> bool:
    """Alternative stopping criterion that never fires.

    Passing this to ``solve`` bypasses the proximity/objective based stopping
    rules completely, so every configuration performs exactly ``max_iter``
    iterations and the wall-clock times stay comparable.

    Parameters
    ----------
    x : cupy.ndarray
        Current iterate (unused).
    alg : object
        The algorithm instance (unused).

    Returns
    -------
    bool
        Always ``False``.
    """
    return False


def starting_point(gpu_blocks: dict, frac: float, mode: str):
    """Build the starting fluence vector.

    The matRad starting point of the notebook only exists for one bixel width,
    so the default (``"scaled"``) is a uniform fluence scaled such that the mean
    target dose matches the middle of the prescribed hyperslab.  That is
    deterministic and defined for every matrix in the sweep.

    Parameters
    ----------
    gpu_blocks : dict
        Device CSR blocks.
    frac : float
        Number of fractions.
    mode : {"scaled", "ones", "zeros"}
        How to build the starting point.

    Returns
    -------
    cupy.ndarray
        Starting fluence vector.
    """
    n = gpu_blocks["c"].shape[1]
    if mode == "zeros":
        return cp.zeros(n)
    x = cp.ones(n)
    if mode == "ones":
        return x
    mean_dose = float((gpu_blocks["c"] @ x).mean())
    target = 0.5 * (D_MIN_TARGET + D_MAX_TARGET) / frac
    return x * (target / mean_dose if mean_dose > 0 else 1.0)


def run_config(
    name: str,
    gpu_blocks: dict,
    bounds: dict,
    frac: float,
    x0,
    max_iter: int,
    store_every: int,
    timed: bool,
) -> dict:
    """Run one configuration for a fixed number of iterations.

    Parameters
    ----------
    name : str
        Key into :data:`CONFIGS`.
    gpu_blocks : dict
        Device CSR blocks.
    bounds : dict
        Per-organ row ranges inside each block.
    frac : float
        Number of fractions.
    x0 : cupy.ndarray
        Starting point (copied before use).
    max_iter : int
        Number of iterations to perform - no early stopping is applied.
    store_every : int
        Store the iterate every ``store_every`` iterations (0 disables storage).
    timed : bool
        ``False`` for the dummy/warm-up runs, ``True`` for the measured runs.

    Returns
    -------
    dict
        Status, timings, memory high-water mark and (on success) the solution.
    """
    spec = CONFIGS[name]
    result = {
        "config": name,
        "status": "ok",
        "error": "",
        "iters": max_iter,
        "t_solve": float("nan"),
        "t_build": float("nan"),
        "t_per_iter": float("nan"),
        "peak_gpu_gb": float("nan"),
        "device_used_gb": float("nan"),
        "objective_final": float("nan"),
        "prox_c_final": float("nan"),
        "prox_q_final": float("nan"),
        "x": None,
        "prox_trace": None,
        "iter_times": None,
        "stored_x": None,
        "store_every": store_every,
    }

    storage = store_every > 0
    solve_kwargs = dict(
        max_iter=max_iter,
        storage=storage,
        storage_iters=store_every if storage else None,
        alternative_stopping_criterion=never_stop,
    )

    solver = basic = objective = sol = None
    watch = PoolWatch()
    try:
        with watch:
            # Constructing the algorithm is timed separately: the hyperslab and
            # DVH projections compute row norms over the full blocks, which is
            # not negligible for the larger matrices and is not part of the
            # per-iteration cost.
            cp.cuda.Stream.null.synchronize()
            t_build_start = time.perf_counter()
            basic = build_basic_algorithm(gpu_blocks, bounds, frac)
            objective = build_objective(gpu_blocks, bounds)
            if spec["perturbation"] is None:
                solver = basic
            else:
                perturbation = PowerSeriesGradientPerturbation(
                    objective.objective_value,
                    objective.objective_gradient,
                    **spec["perturbation"],
                )
                solver = SplitSuperiorization(basic, input_perturbation_scheme=perturbation)
            cp.cuda.Stream.null.synchronize()
            result["t_build"] = time.perf_counter() - t_build_start

            iter_times = []

            def callback(x, k):
                """Record a synchronised time stamp after every iteration."""
                cp.cuda.Stream.null.synchronize()
                iter_times.append(time.perf_counter())
                return False

            x = x0.copy()
            cp.cuda.Stream.null.synchronize()
            t_start = time.perf_counter()
            sol = solver.solve(x, callback=callback, **solve_kwargs)
            cp.cuda.Stream.null.synchronize()
            result["t_solve"] = time.perf_counter() - t_start

            if timed:
                result["t_per_iter"] = result["t_solve"] / max(1, max_iter)
                result["x"] = cp.asnumpy(sol)
                result["iter_times"] = np.asarray(iter_times) - t_start
                result["objective_final"] = float(objective.objective_value(sol))
                if spec["perturbation"] is None:
                    prox = cp.asnumpy(basic.proximities)
                else:
                    prox = np.asarray(solver.proximities_basic, dtype=float)
                # prox[:, 0] is the proximity to C, prox[:, 1] the one to Q;
                # the trailing axis holds the requested proximity measures.
                result["prox_trace"] = prox[:, :, 0]
                result["prox_c_final"] = float(prox[-1, 0, 0])
                result["prox_q_final"] = float(prox[-1, 1, 0])
                if storage:
                    stored = solver.all_x if spec["perturbation"] is None else solver.all_x_basic
                    result["stored_x"] = np.asarray(stored)
    except OOM_ERRORS as exc:
        result["status"] = "oom"
        result["error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001 - one bad config must not kill the sweep
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        del solver, basic, objective, sol
        gc.collect()
        gpu_free_all()

    result["peak_gpu_gb"] = watch.peak_gb
    result["device_used_gb"] = watch.device_used_gb
    return result


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #


def plot_dvh(dataset: str, dvhs: dict, labels: list, frac: float, out_path: str) -> None:
    """Plot the DVHs of the final plan of every configuration of one data set.

    Colour identifies the structure, line style the configuration, so no
    information is carried by colour alone.

    Parameters
    ----------
    dataset : str
        Data set name (used in the title).
    dvhs : dict
        Mapping config name to ``(curves, dose_grid)`` as returned by ``calc_dvh``.
    labels : list
        Structure names, in the order of the curves.
    frac : float
        Number of fractions.
    out_path : str
        Where to write the figure.
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    structure_handles = []
    for config_index, (config, (curves, grid)) in enumerate(dvhs.items()):
        style = CONFIG_LINESTYLES[config_index % len(CONFIG_LINESTYLES)]
        for structure_index, (curve, label) in enumerate(zip(curves, labels)):
            line = ax.plot(
                grid,
                curve * 100,
                color=STRUCTURE_COLORS[structure_index % len(STRUCTURE_COLORS)],
                linestyle=style,
                linewidth=1.6,
                label=label,
            )[0]
            if config_index == 0:
                structure_handles.append(line)

    config_handles = [
        ax.plot(
            [],
            [],
            color="k",
            linestyle=CONFIG_LINESTYLES[i % len(CONFIG_LINESTYLES)],
            linewidth=1.6,
            label=CONFIGS[config]["label"],
        )[0]
        for i, config in enumerate(dvhs)
    ]

    # Constraint levels of the split feasibility problem.
    ax.scatter(DVH_CORE_D_MAX / frac, DVH_CORE_V_MAX * 100, marker="x", color=STRUCTURE_COLORS[0])
    ax.scatter(D_MAX_TARGET / frac, 0, marker="x", color=STRUCTURE_COLORS[1])
    ax.scatter(D_MIN_TARGET / frac, 100, marker="x", color=STRUCTURE_COLORS[1])
    ax.scatter(
        DVH_TARGET_D_MAX / frac, DVH_TARGET_V_MAX * 100, marker="x", color=STRUCTURE_COLORS[1]
    )
    ax.scatter(
        DVH_TARGET_D_MIN / frac, DVH_TARGET_V_MIN * 100, marker="x", color=STRUCTURE_COLORS[1]
    )

    legend_structures = ax.legend(
        handles=structure_handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0
    )
    ax.legend(
        handles=config_handles, loc="lower left", bbox_to_anchor=(1.02, 0.0), borderaxespad=0
    )
    ax.add_artist(legend_structures)

    ax.set_xlabel("Dose per fraction [Gy]")
    ax.set_ylabel("Volume [%]")
    ax.set_title(dataset)
    ax.grid(alpha=0.3)
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_runtime(rows: list, out_dir: str) -> None:
    """Plot solve time and time per iteration against the matrix size.

    Parameters
    ----------
    rows : list
        Rows of the runtime summary table.
    out_dir : str
        Output directory.
    """
    ok = [r for r in rows if r.get("status") == "ok"]
    if not ok:
        return
    configs = sorted({r["config"] for r in ok})

    for value_key, ylabel, fname in (
        ("t_solve", "Total solve time [s]", "runtime_vs_nnz.png"),
        ("t_per_iter", "Time per iteration [s]", "time_per_iteration_vs_nnz.png"),
    ):
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for i, config in enumerate(configs):
            sel = sorted([r for r in ok if r["config"] == config], key=lambda r: r["nnz"])
            ax.plot(
                [r["nnz"] for r in sel],
                [r[value_key] for r in sel],
                marker="o",
                markersize=4,
                linewidth=1.6,
                color=CONFIG_COLORS[i % len(CONFIG_COLORS)],
                label=CONFIGS[config]["label"],
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Non-zeros of the full dose-influence matrix")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
        fig.savefig(os.path.join(out_dir, fname), bbox_inches="tight", dpi=300)
        plt.close(fig)

    # Pipeline breakdown for the first configuration: how much of the total is
    # reading the file, converting it and actually solving.
    reference = configs[0]
    sel = sorted([r for r in ok if r["config"] == reference], key=lambda r: r["nnz"])
    stages = [
        ("t_read", "Read file (HDF5)"),
        ("t_tocsr", "CSC -> CSR"),
        ("t_slice", "Row slicing"),
        ("t_gpu_transfer", "Host -> GPU"),
        ("t_solve", "Solve"),
    ]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for i, (key, label) in enumerate(stages):
        ax.plot(
            [r["nnz"] for r in sel],
            [r.get(key, float("nan")) for r in sel],
            marker="o",
            markersize=4,
            linewidth=1.6,
            color=CONFIG_COLORS[i % len(CONFIG_COLORS)],
            label=label,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Non-zeros of the full dose-influence matrix")
    ax.set_ylabel("Wall-clock time [s]")
    ax.set_title(f"Pipeline breakdown ({CONFIGS[reference]['label']})")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(out_dir, "pipeline_breakdown.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_conversion(rows: list, out_dir: str) -> None:
    """Plot the sort_indices comparison: transfer time and peak device memory.

    Parameters
    ----------
    rows : list
        Rows of the conversion summary table.
    out_dir : str
        Output directory.
    """
    rows = [r for r in rows if r.get("block") == "all"]
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = {
        "as_sliced": "as sliced",
        "sorted": "sort_indices() first",
        "scrambled": "deliberately unsorted",
    }
    present = [
        v for v in ("as_sliced", "sorted", "scrambled") if any(r["variant"] == v for r in rows)
    ]
    # "as sliced" and "sorted" coincide whenever the slicing preserves the
    # ordering; the wider marker and line underneath keep both visible.
    markers = {"as_sliced": "o", "sorted": "s", "scrambled": "^"}
    widths = {"as_sliced": 3.2, "sorted": 1.6, "scrambled": 1.6}
    sizes = {"as_sliced": 9, "sorted": 4, "scrambled": 5}
    for i, variant in enumerate(present):
        label = labels[variant]
        sel = sorted([r for r in rows if r["variant"] == variant], key=lambda r: r["nnz"])
        ok = [r for r in sel if r["status"] == "ok"]
        for ax, key in ((axes[0], "t_total"), (axes[1], "peak_gpu_gb")):
            ax.plot(
                [r["nnz"] for r in ok],
                [r[key] for r in ok],
                marker=markers[variant],
                markersize=sizes[variant],
                markerfacecolor="none" if variant == "as_sliced" else CONFIG_COLORS[i],
                linewidth=widths[variant],
                alpha=0.9,
                color=CONFIG_COLORS[i],
                label=label,
            )
        for r in [r for r in sel if r["status"] != "ok"]:
            axes[0].plot(r["nnz"], 0, marker="X", color=CONFIG_COLORS[i], markersize=9)
            axes[1].plot(r["nnz"], 0, marker="X", color=CONFIG_COLORS[i], markersize=9)

    axes[0].set_ylabel("Prepare + transfer + first SpMV [s]")
    axes[1].set_ylabel("Peak device memory [GiB]")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Non-zeros of the full dose-influence matrix")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.suptitle("GPU conversion of the sliced blocks - X marks an out-of-memory failure")
    fig.savefig(os.path.join(out_dir, "sort_indices_comparison.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_proximity(dataset: str, traces: dict, out_path: str) -> None:
    """Plot the proximity to the target set Q over the iterations.

    Parameters
    ----------
    dataset : str
        Data set name.
    traces : dict
        Mapping config name to the proximity trace array.
    out_path : str
        Where to write the figure.
    """
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for i, (config, trace) in enumerate(traces.items()):
        ax.semilogy(
            np.arange(trace.shape[0]),
            trace[:, 1],
            linewidth=1.6,
            color=CONFIG_COLORS[i % len(CONFIG_COLORS)],
            label=CONFIGS[config]["label"],
        )
    ax.set_xlabel("Iteration")
    ax.set_ylabel(r"Proximity to $Q$ ($\ell_2$)")
    ax.set_title(dataset)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def write_csv(path: str, rows: list, fieldnames: list) -> None:
    """Rewrite a CSV file from scratch with the given rows.

    Parameters
    ----------
    path : str
        Target file.
    rows : list
        Rows (dicts) to write.
    fieldnames : list
        Column order.
    """
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv=None) -> argparse.Namespace:
    """Parse the command line."""
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", default=os.path.join(here, "dij_sweep"))
    parser.add_argument("--out-dir", default=os.path.join(here, "dij_sweep_results"))
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="glob patterns selecting data set names, e.g. '*res8*'",
    )
    parser.add_argument("--configs", nargs="*", default=DEFAULT_CONFIGS, choices=list(CONFIGS))
    parser.add_argument(
        "--iters",
        type=int,
        default=2000,
        help="iterations every configuration performs (no early stopping).  The "
        "per-iteration cost is flat to within ~5%% after the first ~100 iterations, so "
        "runtime alone needs far fewer; the proximity is still falling at 600, so DVHs "
        "of a genuinely converged plan need far more (the notebook used 10000)",
    )
    parser.add_argument(
        "--dummy-iters", type=int, default=3, help="iterations of the memory-probing dummy run"
    )
    parser.add_argument(
        "--warmup-seconds",
        type=float,
        default=0.0,
        help="keep the GPU busy with the configuration about to be timed for this long, "
        "discarding the results.  Off by default: measurement showed it does not fix the "
        "clock state, because each configuration settles at its own sustained clock "
        "(feasibility ~960 MHz, superiorization ~1350 MHz).  Pin the clock instead - "
        "'Prefer maximum performance' in the NVIDIA control panel, or nvidia-smi -lgc",
    )
    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=100,
        help="iterations per discarded warm-up run",
    )
    parser.add_argument(
        "--store-every",
        type=int,
        default=0,
        help="store the iterate every N iterations (0 = off, keeps the timing clean)",
    )
    parser.add_argument("--start", default="scaled", choices=["scaled", "ones", "zeros"])
    parser.add_argument(
        "--frac",
        type=float,
        default=None,
        help="number of fractions; default: taken from pln.numOfFractions",
    )
    parser.add_argument(
        "--use",
        default="auto",
        choices=["auto", "sorted", "unsorted"],
        help="which index ordering to use for the timed runs",
    )
    parser.add_argument("--skip-sort-comparison", action="store_true")
    parser.add_argument(
        "--include-scrambled",
        action="store_true",
        help="also measure a deliberately unsorted copy of each block, which forces "
        "the cuSPARSE device-side sort and shows what unsorted indices really cost",
    )
    parser.add_argument(
        "--max-host-gb",
        type=float,
        default=None,
        help="skip data sets whose estimated host memory exceeds this",
    )
    parser.add_argument(
        "--max-device-gb",
        type=float,
        default=None,
        help="skip data sets whose estimated device memory exceeds this, before paying "
        "for the load; also the budget the 'fit' column of the sweep table is judged against",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="only list the sweep and the estimated memory requirements",
    )
    parser.add_argument(
        "--order",
        default="nnz",
        choices=["nnz", "nnz-desc", "name", "random"],
        help="order the data sets are processed in.  'nnz' is smallest first, 'nnz-desc' "
        "largest first (so anything that does not fit fails immediately rather than after "
        "an hour).  'random' decorrelates any drift over the run (GPU clock state, "
        "thermals) from matrix size, so such drift shows up as scatter instead of a "
        "spurious size trend",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="seed for --order random, so the order is reproducible"
    )
    return parser.parse_args(argv)


RUNTIME_FIELDS = [
    "dataset",
    "config",
    "status",
    "error",
    "doseGridRes",
    "bixelWidth",
    "m",
    "n",
    "nnz",
    "rows_c",
    "rows_q",
    "rows_sup",
    "nnz_gpu",
    "indices_sorted_used",
    "iters",
    "t_read",
    "t_tocsr",
    "t_slice",
    "t_gpu_transfer",
    "t_build",
    "t_solve",
    "t_per_iter",
    "est_device_gb",
    "blocks_gpu_gb",
    "peak_gpu_gb",
    "total_device_gb",
    "device_used_gb",
    "dummy_peak_gpu_gb",
    "dummy_status",
    "warmup_s",
    "warmup_runs",
    "sm_clock_before",
    "sm_clock_after",
    "gpu_temp_before",
    "gpu_temp_after",
    "gpu_power_after",
    "throttle",
    "objective_final",
    "prox_c_final",
    "prox_q_final",
]

CONVERSION_FIELDS = [
    "dataset",
    "block",
    "nnz",
    "nnz_block",
    "variant",
    "flag_sorted_before",
    "actually_sorted_before",
    "t_prep",
    "t_transfer",
    "t_first_spmv",
    "t_total",
    "peak_gpu_gb",
    "device_used_gb",
    "status",
    "error",
]


def print_sweep_table(metas: list, data_dir: str, budget_gb: float | None = None) -> None:
    """Print the metadata table of the sweep and the memory estimates.

    The ``fit`` column judges the *sorted* device estimate against the memory
    budget: ``ok`` fits with room to spare, ``tight`` lands within 85 % of the
    budget, ``OVER`` is expected to run out of memory.

    Parameters
    ----------
    metas : list
        Metadata dicts from :func:`read_meta`.
    data_dir : str
        Directory the data sets were found in.
    budget_gb : float, optional
        Device memory budget the ``fit`` column is judged against.  Defaults to
        the currently free device memory.
    """
    free_gb = device_free_gb()
    budget = free_gb if budget_gb is None else budget_gb
    print(
        f"GPU: {cp.cuda.runtime.getDeviceProperties(0)['name'].decode()}  "
        f"({free_gb:.1f} GiB free; budget {budget:.1f} GiB)"
    )
    print(f"{len(metas)} data set(s) in {data_dir}\n")
    header = (
        f"{'name':<22}{'res':>5}{'bix':>5}{'voxels':>12}{'bixels':>9}"
        f"{'nnz':>14}{'file GB':>9}{'host GB':>9}{'GPU GB':>9}{'unsort':>9}{'fit':>7}"
    )
    print(header)
    print("-" * len(header))
    for m in metas:
        estimate = m["est_device_gb"]
        if estimate > budget:
            fit = "OVER"
        elif estimate > 0.85 * budget:
            fit = "tight"
        else:
            fit = "ok"
        print(
            f"{m['name']:<22}{m['doseGridRes']:>5.1f}{m['bixelWidth']:>5.0f}"
            f"{int(m['m']):>12d}{int(m['n']):>9d}{int(m['nnz']):>14d}"
            f"{m['file_gb']:>9.2f}{m['est_host_gb']:>9.2f}{estimate:>9.2f}"
            f"{m['est_device_unsorted_gb']:>9.2f}{fit:>7}"
        )
    print(
        "\n'GPU GB' is the C/Q/BODY blocks with sorted column indices; 'unsort' is what the\n"
        "same blocks cost when cuSPARSE has to sort them on the device instead.\n"
    )


def run_sort_comparison(
    name: str, blocks: dict, meta: dict, conversion_rows: list, variants: list
) -> dict:
    """Convert every block to the GPU once per index-ordering variant.

    ``"sorted"`` mutates the blocks in place and is therefore always applied
    last.

    Parameters
    ----------
    name : str
        Data set name.
    blocks : dict
        Host CSR blocks, as they come out of the row slicing.
    meta : dict
        Data set metadata.
    conversion_rows : list
        Result rows are appended here.
    variants : list
        Ordering variants to measure, e.g. ``["as_sliced", "scrambled", "sorted"]``.

    Returns
    -------
    dict
        Mapping ``variant -> totals`` over all blocks.
    """
    print("  index-ordering comparison (prepare + transfer + first SpMV):")
    variant_totals = {}
    for variant in variants:
        totals = {"t_total": 0.0, "peak_gpu_gb": 0.0, "status": "ok", "error": ""}
        for key, block in blocks.items():
            prepared, t_prep = prepare_variant(block, variant)
            gpu_block, record = to_gpu_measured(prepared, variant, t_prep)
            record.update(
                dataset=name, block=key, nnz=int(meta["nnz"]), nnz_block=int(prepared.nnz)
            )
            record["t_total"] = record["t_prep"] + record["t_transfer"] + record["t_first_spmv"]
            conversion_rows.append(record)
            if record["status"] == "ok":
                totals["t_total"] += record["t_total"]
                totals["peak_gpu_gb"] = max(totals["peak_gpu_gb"], record["peak_gpu_gb"])
            else:
                totals["status"] = record["status"]
                totals["error"] = record["error"]
            print(
                f"    {variant:<10} {key:<4} "
                f"sorted_before={record['actually_sorted_before']!s:<5} "
                f"prep={record['t_prep']:6.2f}s transfer={record['t_transfer']:6.2f}s "
                f"spmv={record['t_first_spmv']:6.3f}s "
                f"peak={record['peak_gpu_gb']:5.2f} GiB  {record['status']}"
            )
            del gpu_block
            if prepared is not block:
                del prepared
            gc.collect()
            gpu_free_all()
        totals.update(dataset=name, block="all", nnz=int(meta["nnz"]), variant=variant)
        conversion_rows.append(totals)
        variant_totals[variant] = totals
    return variant_totals


def process_dataset(
    meta: dict, args: argparse.Namespace, runtime_rows: list, conversion_rows: list
) -> None:
    """Run the full pipeline for one data set and append the result rows.

    Parameters
    ----------
    meta : dict
        Data set metadata from :func:`read_meta`.
    args : argparse.Namespace
        Parsed command line.
    runtime_rows : list
        Runtime result rows are appended here.
    conversion_rows : list
        Conversion result rows are appended here.
    """
    name = meta["name"]
    print(
        f"\n{'=' * 78}\n{name}   nnz={int(meta['nnz']):,}   "
        f"voxels={int(meta['m']):,}   bixels={int(meta['n']):,}\n{'=' * 78}"
    )

    for limit, key, flag in (
        (args.max_host_gb, "est_host_gb", "--max-host-gb"),
        (args.max_device_gb, "est_device_gb", "--max-device-gb"),
    ):
        if limit is not None and meta[key] > limit:
            where = "host" if "host" in key else "device"
            print(f"  skipped: estimated {meta[key]:.1f} GiB {where} memory > {flag} {limit}")
            runtime_rows.append(
                {
                    "dataset": name,
                    "config": "-",
                    "status": "skipped",
                    "error": f"{where} memory estimate exceeds {flag}",
                    "nnz": int(meta["nnz"]),
                }
            )
            return

    frac = args.frac if args.frac is not None else meta["numOfFractions"]
    try:
        A, labels, idxs, load_times = load_dataset(meta["file"])
    except (MemoryError, OSError, ValueError) as exc:
        print(f"  load failed: {type(exc).__name__}: {exc}")
        runtime_rows.append(
            {
                "dataset": name,
                "config": "-",
                "status": "load_failed",
                "error": f"{type(exc).__name__}: {exc}",
                "nnz": int(meta["nnz"]),
            }
        )
        gc.collect()
        return

    idxs_map = dict(zip(labels, idxs))
    print(
        f"  loaded in {load_times['t_read']:.1f} s "
        f"(+{load_times['t_tocsr']:.1f} s CSC->CSR); structures: "
        + ", ".join(f"{lab} ({len(idx):,})" for lab, idx in zip(labels, idxs))
    )

    blocks, bounds, t_slice = row_blocks(A, idxs_map)
    print(
        f"  sliced blocks in {t_slice:.1f} s: "
        + ", ".join(f"{k}={v.shape[0]}x{v.shape[1]} ({v.nnz:,} nnz)" for k, v in blocks.items())
    )

    variant_totals = {}
    if not args.skip_sort_comparison:
        # "sorted" mutates the blocks in place, so it has to come last.
        variants = ["as_sliced"] + (["scrambled"] if args.include_scrambled else []) + ["sorted"]
        variant_totals = run_sort_comparison(name, blocks, meta, conversion_rows, variants)

    if args.use == "unsorted":
        use_sorted = False
    elif args.use == "sorted":
        use_sorted = True
    else:  # auto: prefer sorted indices unless that variant failed
        use_sorted = variant_totals.get("sorted", {"status": "ok"})["status"] == "ok"
    if use_sorted:
        for block in blocks.values():
            block.sort_indices()
    print(f"  timed runs use {'sorted' if use_sorted else 'as-sliced'} column indices")

    gpu_blocks, t_gpu_transfer, transfer_failed = {}, 0.0, None
    blocks_watch = PoolWatch()
    try:
        with blocks_watch:
            t0 = time.perf_counter()
            for key, block in blocks.items():
                gpu_blocks[key] = cp.sparse.csr_matrix(block)
                probe = gpu_blocks[key] @ cp.ones(gpu_blocks[key].shape[1])
                del probe
            cp.cuda.Stream.null.synchronize()
            t_gpu_transfer = time.perf_counter() - t0
    except OOM_ERRORS as exc:
        transfer_failed = f"{type(exc).__name__}: {exc}"
        gpu_blocks = {}
        gc.collect()
        gpu_free_all()
    # Resident size of the three blocks.  run_config's own watch starts after
    # this, so its peak is the solve's *working* memory only - the two have to
    # be added to get the total device footprint.
    blocks_gpu_gb = blocks_watch.peak_gb

    base = {
        "dataset": name,
        "doseGridRes": meta["doseGridRes"],
        "bixelWidth": meta["bixelWidth"],
        "m": int(meta["m"]),
        "n": int(meta["n"]),
        "nnz": int(meta["nnz"]),
        "rows_c": blocks["c"].shape[0],
        "rows_q": blocks["q"].shape[0],
        "rows_sup": blocks["sup"].shape[0],
        "nnz_gpu": int(sum(b.nnz for b in blocks.values())),
        "indices_sorted_used": use_sorted,
        "iters": args.iters,
        "t_read": load_times["t_read"],
        "t_tocsr": load_times["t_tocsr"],
        "t_slice": t_slice,
        "t_gpu_transfer": t_gpu_transfer,
        "blocks_gpu_gb": blocks_gpu_gb,
        "est_device_gb": meta["est_device_gb"],
    }

    if transfer_failed is not None:
        print(f"  GPU transfer failed: {transfer_failed}")
        for config in args.configs:
            runtime_rows.append(
                {**base, "config": config, "status": "oom", "error": transfer_failed}
            )
        del blocks, A
        gc.collect()
        gpu_free_all()
        return

    print(
        f"  blocks on GPU in {t_gpu_transfer:.2f} s: {blocks_gpu_gb:.2f} GiB resident "
        f"(estimate was {meta['est_device_gb']:.2f} GiB), "
        f"{device_free_gb():.2f} GiB device memory free"
    )

    x0 = starting_point(gpu_blocks, frac, args.start)

    print(f"  dummy runs ({args.dummy_iters} iterations, GPU memory probe + warm-up):")
    dummy = {}
    for config in args.configs:
        res = run_config(config, gpu_blocks, bounds, frac, x0, args.dummy_iters, 0, timed=False)
        dummy[config] = res
        print(
            f"    {config:<24} {res['status']:<6} peak={res['peak_gpu_gb']:5.2f} GiB "
            f"({res['t_solve']:.2f} s)" + (f"  {res['error']}" if res["error"] else "")
        )

    print(f"  timed runs ({args.iters} iterations, early stopping disabled):")
    solutions, prox_traces = {}, {}
    for config in args.configs:
        if dummy[config]["status"] != "ok":
            runtime_rows.append(
                {
                    **base,
                    "config": config,
                    "status": dummy[config]["status"],
                    "error": dummy[config]["error"],
                    "dummy_status": dummy[config]["status"],
                    "dummy_peak_gpu_gb": dummy[config]["peak_gpu_gb"],
                }
            )
            print(f"    {config:<24} skipped ({dummy[config]['status']} in the dummy run)")
            continue
        # Drive the device to its sustained clock before timing, so every
        # configuration on every data set is measured in the same thermal state.
        warm = warm_up_gpu(
            config, gpu_blocks, bounds, frac, x0, args.warmup_seconds, args.warmup_iters
        )
        res = run_config(
            config, gpu_blocks, bounds, frac, x0, args.iters, args.store_every, timed=True
        )
        after = gpu_telemetry()
        runtime_rows.append(
            {
                **base,
                "config": config,
                "warmup_s": warm["warmup_s"],
                "warmup_runs": warm["warmup_runs"],
                "sm_clock_before": warm["sm_clock_mhz"],
                "sm_clock_after": after["sm_clock_mhz"],
                "gpu_temp_before": warm["gpu_temp_c"],
                "gpu_temp_after": after["gpu_temp_c"],
                "gpu_power_after": after["gpu_power_w"],
                "throttle": after["throttle"],
                "status": res["status"],
                "error": res["error"],
                "t_build": res["t_build"],
                "t_solve": res["t_solve"],
                "t_per_iter": res["t_per_iter"],
                "peak_gpu_gb": res["peak_gpu_gb"],
                # The pool high-water mark (peak_gpu_gb) counts allocations that
                # were served from memory the pool already held, so adding it to
                # the resident blocks overstates the true peak.  The driver-side
                # delta does not double count, so use that for the total.
                "total_device_gb": blocks_gpu_gb + res["device_used_gb"],
                "device_used_gb": res["device_used_gb"],
                "dummy_status": dummy[config]["status"],
                "dummy_peak_gpu_gb": dummy[config]["peak_gpu_gb"],
                "objective_final": res["objective_final"],
                "prox_c_final": res["prox_c_final"],
                "prox_q_final": res["prox_q_final"],
            }
        )
        print(
            f"    {config:<24} {res['status']:<6} {res['t_solve']:8.2f} s "
            f"({res['t_per_iter'] * 1e3:7.2f} ms/iter)  "
            f"device={blocks_gpu_gb + res['device_used_gb']:5.2f} GiB  "
            f"clk={warm['sm_clock_mhz']:.0f}->{after['sm_clock_mhz']:.0f} MHz "
            f"{after['gpu_temp_c']:.0f}C  "
            f"obj={res['objective_final']:.4g}  prox_Q={res['prox_q_final']:.4g}"
        )
        if res["status"] == "ok":
            solutions[config] = res
            prox_traces[config] = res["prox_trace"]

    if solutions:
        dvhs = {}
        for config, res in solutions.items():
            curves, grid = calc_dvh(A @ res["x"], idxs)
            dvhs[config] = (curves, grid)
        plot_dvh(name, dvhs, labels, frac, os.path.join(args.out_dir, f"dvh_{name}.png"))
        plot_proximity(name, prox_traces, os.path.join(args.out_dir, f"proximity_{name}.png"))
        np.savez_compressed(
            os.path.join(args.out_dir, f"result_{name}.npz"),
            labels=np.array(labels, dtype=object),
            configs=np.array(list(dvhs), dtype=object),
            dose_grid=np.stack([dvhs[c][1] for c in dvhs]),
            dvh=np.stack([np.asarray(dvhs[c][0]) for c in dvhs]),
            **{f"w_{c}": solutions[c]["x"] for c in solutions},
            **{f"prox_{c}": prox_traces[c] for c in prox_traces},
            **{f"iter_times_{c}": solutions[c]["iter_times"] for c in solutions},
        )
        print(f"  wrote dvh_{name}.png, proximity_{name}.png, result_{name}.npz")

    del gpu_blocks, blocks, A, x0, solutions, prox_traces
    gc.collect()
    gpu_free_all()


def main(argv=None) -> int:
    """Run the sweep."""
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    files = sorted(
        os.path.join(args.data_dir, f)
        for f in os.listdir(args.data_dir)
        if f.lower().endswith(".mat")
    )
    metas = [read_meta(f) for f in files]
    if args.datasets:
        metas = [m for m in metas if any(fnmatch.fnmatch(m["name"], p) for p in args.datasets)]
    if args.order == "random":
        random.Random(args.seed).shuffle(metas)
    elif args.order == "name":
        metas.sort(key=lambda m: m["name"])
    else:
        metas.sort(key=lambda m: m["nnz"], reverse=args.order == "nnz-desc")

    print_sweep_table(metas, args.data_dir, args.max_device_gb)
    if args.order != "nnz":
        label = f"random, seed {args.seed}" if args.order == "random" else args.order
        print(f"processing order: {label}")
        print("  " + " -> ".join(m["name"] for m in metas) + "\n")
    if args.dry_run:
        return 0

    warm_up_cuda()

    runtime_rows, conversion_rows = [], []
    runtime_csv = os.path.join(args.out_dir, "runtime_summary.csv")
    conversion_csv = os.path.join(args.out_dir, "conversion_summary.csv")

    for meta in metas:
        process_dataset(meta, args, runtime_rows, conversion_rows)
        # Written after every data set so an abort keeps everything before it.
        write_csv(runtime_csv, runtime_rows, RUNTIME_FIELDS)
        if conversion_rows:
            write_csv(conversion_csv, conversion_rows, CONVERSION_FIELDS)

    plot_runtime(runtime_rows, args.out_dir)
    if conversion_rows:
        plot_conversion(conversion_rows, args.out_dir)
    with open(os.path.join(args.out_dir, "run_config.json"), "w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, indent=2)

    print(f"\nDone. Results in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
