"""
Comparison table for all reconstruction methods on the LoDoPaB-CT test file
``000``.

Evaluates the FBP baselines and the iterative results from ``ct_slice_study.py``
over all 128 slices, and writes the per-slice metrics plus a
LaTeX table.

Metrics follow the evaluation practice of the LoDoPaB-CT dataset paper
(Leuschner et al., Sci Data 8:109, 2021, p. 8): PSNR and SSIM use a peak value of
``max(x) - min(x)`` **per image** rather than the nominal 1.0, and SSIM uses a
7x7 window.

The FBP baselines are:

``Ram-Lak (ASTRA default)``
    No options set at all, i.e. the unapodised ramp at full bandwidth.
``Ram-Lak (d=0.4)``
    One cut-off for the whole dataset, from the sweep in ``fbp_all_slices.py``.
``Hann (d=0.641)``
    The configuration of the LoDoPaB-CT dataset paper itself (p. 7).

Outputs
-------
``results_comparison_metrics.csv``
    Per-slice relative error, PSNR and SSIM for every method.
This script was set up with the help of Claude Code.
"""

import argparse
import os
import time
from pathlib import Path

import astra
import h5py
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

HERE = Path(__file__).resolve().parent

# Location of observation_test/ and ground_truth_test/. Defaults to this directory;
# override with --data-dir or the LODOPAB_DIR environment variable.
DATA_DIR = Path(os.environ.get("LODOPAB_DIR", HERE))
OBSERVATION_FILE = DATA_DIR / "observation_test" / "observation_test_000.hdf5"
GROUND_TRUTH_FILE = DATA_DIR / "ground_truth_test" / "ground_truth_test_000.hdf5"
ITERATIVE_DIR = HERE / "results_slice_study"
METRICS_FILE = HERE / "results_comparison_metrics.csv"

# Geometry, from get_impl.py (in this folder)
N = 362
N_ANGLES, N_DET = 1000, 513
MIN_PT, MAX_PT = -0.13, 0.13
PIXEL_SIZE = (MAX_PT - MIN_PT) / N
RHO = np.hypot(MAX_PT, MAX_PT)
DET_SPACING = (2 * RHO / N_DET) / PIXEL_SIZE

FBP_VARIANTS = [
    ("FBP, Ram-Lak (ASTRA default)", "ram-lak", 1.0),
    ("FBP, Ram-Lak ($d=0.4$)", "ram-lak", 0.4),
    ("FBP, Hann ($d=0.641$)", "hann", 0.641),
]
ITERATIVE_VARIANTS = [
    ("Feasibility seeking", "feasibility", "stop"),
    ("\\quad \\emph{best possible}", "feasibility", "min"),
    ("Superiorized (TV)", "superiorization", "stop"),
    ("\\quad \\emph{best possible}", "superiorization", "min"),
]
HIGHLIGHT = "Superiorized (TV)"


def build_geometry():
    """
    Build the ASTRA projector matching the ODL geometry of ``CT.npz``.

    Returns
    -------
    vol_geom, proj_geom, projector_id
        Volume geometry, projection geometry and projector handle.
    """
    # odl's uniform_partition is cell-centred, and the angles run opposite to ASTRA's default
    angles = -(np.linspace(0, np.pi, N_ANGLES, endpoint=False) + np.pi / (2 * N_ANGLES))
    vol_geom = astra.create_vol_geom(N, N)
    proj_geom = astra.create_proj_geom("parallel", DET_SPACING, N_DET, angles)
    return vol_geom, proj_geom, astra.create_projector("cuda", proj_geom, vol_geom)


def fbp(sinogram, filter_type, cutoff, vol_geom, proj_geom, projector_id):
    """
    Reconstruct one slice by filtered back-projection.

    Parameters
    ----------
    sinogram : np.ndarray
        Measured sinogram, shape ``(N_ANGLES, N_DET)``, in the units of ``CT.npz``.
    filter_type : str
        ASTRA filter name, e.g. ``"ram-lak"`` or ``"hann"``.
    cutoff : float
        Frequency cut-off as a fraction of the Nyquist frequency (ASTRA's ``FilterD``).
    vol_geom, proj_geom, projector_id
        Output of :func:`build_geometry`.

    Returns
    -------
    np.ndarray
        The reconstruction, shape ``(N, N)``, in the ground truth's orientation.
    """
    sino_id = astra.data2d.create("-sino", proj_geom, sinogram / PIXEL_SIZE)
    recon_id = astra.data2d.create("-vol", vol_geom, 0)
    cfg = astra.astra_dict("FBP_CUDA")
    cfg["ProjectorId"] = projector_id
    cfg["ProjectionDataId"] = sino_id
    cfg["ReconstructionDataId"] = recon_id
    cfg["option"] = {"FilterType": filter_type, "FilterD": cutoff}
    alg_id = astra.algorithm.create(cfg)
    astra.algorithm.run(alg_id)
    reconstruction = astra.data2d.get(recon_id).T
    astra.algorithm.delete(alg_id)
    astra.data2d.delete(sino_id)
    astra.data2d.delete(recon_id)
    return reconstruction


def metrics(reconstruction, truth):
    """
    Relative error, PSNR and SSIM for one slice, in the LoDoPaB convention.

    Parameters
    ----------
    reconstruction, truth : np.ndarray
        Square images of identical shape.

    Returns
    -------
    dict
        ``{"rel_error": ..., "psnr": ..., "ssim": ...}``.
    """
    data_range = truth.max() - truth.min()
    return {
        "rel_error": np.linalg.norm(reconstruction - truth) / np.linalg.norm(truth),
        "psnr": peak_signal_noise_ratio(truth, reconstruction, data_range=data_range),
        "ssim": structural_similarity(truth, reconstruction, data_range=data_range),
    }


def evaluate():
    """
    Evaluate every method on every slice.

    Returns
    -------
    pd.DataFrame
        Long-format table with one row per (method, slice).
    """
    vol_geom, proj_geom, projector_id = build_geometry()
    with h5py.File(GROUND_TRUTH_FILE, "r") as handle:
        truth = handle["data"][:].astype(np.float64)
    with h5py.File(OBSERVATION_FILE, "r") as handle:
        sinograms = handle["data"][:].astype(np.float64)
    n_slices = truth.shape[0]

    records = []
    for label, filter_type, cutoff in FBP_VARIANTS:
        for s in range(n_slices):
            image = fbp(sinograms[s], filter_type, cutoff, vol_geom, proj_geom, projector_id)
            records.append({"method": label, "slice": s, **metrics(image, truth[s])})
        print(f"  {label}", flush=True)
    astra.projector.delete(projector_id)

    for label, arm, kind in ITERATIVE_VARIANTS:
        name = f"{label} [{arm}]" if label.startswith("\\quad") else label
        for s in range(n_slices):
            with np.load(ITERATIVE_DIR / f"slice_{s:03d}.npz") as stored:
                image = stored[f"img_{kind}_{arm}"].reshape(N, N).astype(np.float64)
            records.append({"method": name, "slice": s, **metrics(image, truth[s])})
        print(f"  {name}", flush=True)

    return pd.DataFrame(records)


def paired_comparisons(frame):
    """
    Print paired comparisons of the superiorized arm against each baseline.

    Parameters
    ----------
    frame : pd.DataFrame
        Output of :func:`evaluate`.
    """
    pivot = frame.pivot(index="slice", columns="method")
    reference = pivot.xs(HIGHLIGHT, level="method", axis=1)
    print("\nSuperiorized (TV) against each baseline, paired over slices")
    for name in frame["method"].unique():
        if name == HIGHLIGHT:
            continue
        other = pivot.xs(name, level="method", axis=1)
        parts = []
        for column, sign in (("rel_error", -1), ("psnr", 1), ("ssim", 1)):
            delta = sign * (reference[column] - other[column])  # positive: superiorization better
            parts.append(
                f"{column}: {int((delta > 0).sum()):3d}/{len(delta)} "
                f"({np.median(delta):+.4f}, p={wilcoxon(delta).pvalue:.0e})"
            )
        pretty = (
            name.replace("\quad \emph{best possible}", "best possible")
            .replace(" [", " (")
            .replace("]", ")")
        )
        print(f"  vs {pretty:<40} " + "  ".join(parts))


def set_data_dir(path):
    """Point the module at a different copy of the LoDoPaB-CT data."""
    global DATA_DIR, OBSERVATION_FILE, GROUND_TRUTH_FILE
    DATA_DIR = Path(path).resolve()
    OBSERVATION_FILE = DATA_DIR / "observation_test" / "observation_test_000.hdf5"
    GROUND_TRUTH_FILE = DATA_DIR / "ground_truth_test" / "ground_truth_test_000.hdf5"


def main():
    """Evaluate every method, then write the metrics and the LaTeX table."""
    parser = argparse.ArgumentParser(description=__doc__.strip().split(chr(10))[0])
    parser.add_argument("--data-dir", default=None, help="where the HDF5 files live")
    parser.add_argument(
        "--results-dir",
        default=None,
        help="output of ct_slice_study.py (default: ./results_slice_study)",
    )
    args = parser.parse_args()

    if args.data_dir is not None:
        set_data_dir(args.data_dir)
    if args.results_dir is not None:
        global ITERATIVE_DIR
        ITERATIVE_DIR = Path(args.results_dir).resolve()

    for required in (OBSERVATION_FILE, GROUND_TRUTH_FILE):
        if not required.exists():
            raise SystemExit(f"missing {required} -- use --data-dir to point at the data")
    if not ITERATIVE_DIR.is_dir() or not any(ITERATIVE_DIR.glob("slice_*.npz")):
        raise SystemExit(
            f"no slice results in {ITERATIVE_DIR} -- run ct_slice_study.py first, "
            "or pass --results-dir"
        )

    t_start = time.time()
    frame = evaluate()
    frame.to_csv(METRICS_FILE, index=False)

    summary = (
        frame.drop(columns="slice").groupby("method", sort=False).agg(["mean", "std"]).round(4)
    )
    print(f"\n{summary.to_string()}")
    paired_comparisons(frame)

    print(f"\n{time.time() - t_start:.0f} s")
    print(f"written: {METRICS_FILE.name} ")


if __name__ == "__main__":
    main()
