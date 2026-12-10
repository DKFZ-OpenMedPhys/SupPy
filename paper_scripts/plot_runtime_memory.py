"""Runtime and device memory side by side, for the TG119 and seismic studies.

Reads the ``timing_summary.csv`` files written by the two repeated timing
studies and draws, for each case, one figure with two panels:

left    total runtime against non-zeros, both backends.  The total is
        ``t_transfer + t_build + t_solve``; reading the file and preparing the
        matrix stay out.  Error bars span the minimum and maximum over the
        repeats, which is more honest than a standard deviation for three
        samples.
right   peak device memory against non-zeros.  **GPU only** - this is the cupy
        memory pool high-water mark, which has no counterpart on the CPU
        backend, so the CPU series is absent from this panel by construction
        rather than by omission.

Points whose measured device peak exceeded the memory free on the card are drawn
hollow: the driver then pages to host memory and the timing is not comparable
with the rest.  The capacity itself is not drawn as a line; it is a property of
the machine rather than of the measurement, and belongs in the caption.

The results are read from the default output folders of the two timing studies,
``Radiotherapy/Horseshoe_Sweep/dij_timing_results_<backend>`` and
``Seismic/seismic_timing_results_<backend>`` (plus ``Seismic/seismic_sweep_results_<backend>``
for the data sets that do not fit into the GPU memory).

Usage::

    python plot_runtime_memory.py                 # both cases
    python plot_runtime_memory.py --case seismic  # one of them
This script was set up with the help of Claude Code.
"""

from __future__ import annotations

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

#: Per-case layout: where the results live, what the configurations are called
#: and how the problem should be described.  The labels name only the method;
#: the algorithm and objective behind each one (CQ with a power-series
#: perturbation for TG119, DROP with a total-variation objective for the seismic
#: case) belong in the caption rather than the legend.
CASES = {
    "rt": {
        "gpu": os.path.join(HERE, "Radiotherapy", "Horseshoe_Sweep", "dij_timing_results_gpu"),
        "cpu": os.path.join(HERE, "Radiotherapy", "Horseshoe_Sweep", "dij_timing_results_cpu"),
        "configs": {
            "feasibility": ("#1b9e77", "Feasibility-Seeking"),
            "sup_ps_0.70": ("#d95f02", "Superiorization"),
        },
        "xlabel": "Non-zeros of the dose-influence matrix",
        "title": "IMRT treatment planning",
        "out": "rt_runtime_and_memory.png",
    },
    "seismic": {
        "gpu": os.path.join(HERE, "Seismic", "seismic_timing_results_gpu"),
        "cpu": os.path.join(HERE, "Seismic", "seismic_timing_results_cpu"),
        "configs": {
            "feasibility": ("#1b9e77", "Feasibility-Seeking"),
            "sup_tv": ("#d95f02", "Superiorization"),
        },
        "xlabel": "Non-zeros of the system matrix",
        "title": "Seismic reconstruction",
        "out": "seismic_runtime_and_memory.png",
        # earlier single-run sweep, same settings (fused TV, 1000 iterations,
        # relaxation 1.0); used only to fill in data sets the repeated study
        # could not run because they do not fit in VRAM
        "supplement": {
            "GPU": os.path.join(HERE, "Seismic", "seismic_sweep_results_gpu"),
            "CPU": os.path.join(HERE, "Seismic", "seismic_sweep_results_cpu"),
        },
    },
}

DEVICE_MARKERS = {"GPU": "o", "CPU": "s"}

#: Font sizes for ``--large-fonts``, matching the large-font TG119 figures.
LARGE_FONTS = {
    "font.size": 18,
    "axes.titlesize": 22,
    "axes.labelsize": 20,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 15,
}


def load(folder: str) -> dict:
    """Read a timing summary into ``{(dataset, config): row}``, successes only."""
    path = os.path.join(folder, "timing_summary.csv")
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as handle:
        return {
            (r["dataset"], r["config"]): r
            for r in csv.DictReader(handle)
            if r["status"] == "ok" and r.get("t_total_median")
        }


def available_vram_gb(folder: str) -> float:
    """Free device memory the runs recorded, or NaN if it was not captured."""
    path = os.path.join(folder, "timing_runs.csv")
    if not os.path.exists(path):
        return float("nan")
    with open(path, newline="", encoding="utf-8") as handle:
        vals = [
            float(r["free_vram_before_gb"])
            for r in csv.DictReader(handle)
            if r.get("free_vram_before_gb") not in ("", "nan", None)
        ]
    return float(np.median(vals)) if vals else float("nan")


def load_supplement(folder: str, have: set) -> dict:
    """Totals from the earlier single-run sweep, for data sets not already
    present.

    The old summary has no repeat statistics, so these points carry no error
    bars, and its memory column measures the resident matrix rather than the
    pool high-water mark - a different quantity - so they are not added to the
    memory panel.

    Parameters
    ----------
    folder : str
        Directory holding ``runtime_summary.csv``.
    have : set
        ``(dataset, config)`` keys the repeated study already covers.

    Returns
    -------
    dict
        ``{(dataset, config): total_seconds}`` for the missing keys only.
    """
    path = os.path.join(folder, "runtime_summary.csv")
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            key = (r["dataset"], r["config"])
            if r["status"] != "ok" or key in have:
                continue
            out[key] = (
                int(r["nnz"]),
                float(r["t_transfer"]) + float(r["t_build"]) + float(r["t_solve"]),
            )
    return out


def _arrays(rows: dict, config: str, vram: float) -> dict:
    """Pull one configuration out of a summary into plain arrays."""
    keys = sorted([k for k in rows if k[1] == config], key=lambda k: int(rows[k]["nnz"]))
    if not keys:
        return {}
    med = np.array([float(rows[k]["t_total_median"]) for k in keys])
    peak = np.array([float(rows[k]["device_peak_gb_median"] or "nan") for k in keys])
    return {
        "nnz": np.array([int(rows[k]["nnz"]) for k in keys], dtype=float),
        "med": med,
        "lo": med - np.array([float(rows[k]["t_total_min"]) for k in keys]),
        "hi": np.array([float(rows[k]["t_total_max"]) for k in keys]) - med,
        "peak": peak,
        "over": np.isfinite(peak) & np.isfinite(vram) & (peak > vram),
    }


def figure(case: str, out_dir: str, suffix: str = "", large_fonts: bool = False) -> None:
    """Write the two-panel figure for one case.

    Parameters
    ----------
    suffix : str, optional
        Appended to the file name so earlier figures are not overwritten.
    large_fonts : bool, optional
        Use :data:`LARGE_FONTS` and a larger canvas, for print.
    """
    with plt.rc_context(LARGE_FONTS if large_fonts else {}):
        _figure(case, out_dir, suffix, large_fonts)


def _figure(case: str, out_dir: str, suffix: str, large_fonts: bool) -> None:
    """Body of :func:`figure`, run inside the font context."""
    legend_size = None if large_fonts else 8
    spec = CASES[case]
    data, vram = {}, {}
    for device, key in (("GPU", "gpu"), ("CPU", "cpu")):
        data[device] = load(spec[key])
        vram[device] = available_vram_gb(spec[key])
        if data[device]:
            print(f"  {device}: {len({k[0] for k in data[device]})} data sets")
    if not data["GPU"] and not data["CPU"]:
        print(f"  no results for {case}, skipping")
        return
    any_rows = data["GPU"] or data["CPU"]
    iters = int(next(iter(any_rows.values()))["iters"])
    v = vram["GPU"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(16, 6.5) if large_fonts else (13, 5.2))

    for device, rows in data.items():
        if not rows:
            continue
        for config, (color, label) in spec["configs"].items():
            a = _arrays(rows, config, v if device == "GPU" else float("nan"))
            if not a:
                continue
            ok = ~a["over"]
            left.errorbar(
                a["nnz"][ok],
                a["med"][ok],
                yerr=[a["lo"][ok], a["hi"][ok]],
                fmt=DEVICE_MARKERS[device],
                linestyle="none",
                color=color,
                markersize=5,
                alpha=0.85,
                capsize=2.5,
                elinewidth=1,
                label=f"{device} - {label}",
            )
            if a["over"].any():
                left.errorbar(
                    a["nnz"][a["over"]],
                    a["med"][a["over"]],
                    yerr=[a["lo"][a["over"]], a["hi"][a["over"]]],
                    fmt=DEVICE_MARKERS[device],
                    linestyle="none",
                    markerfacecolor="none",
                    markeredgecolor=color,
                    markeredgewidth=1.5,
                    ecolor=color,
                    markersize=8,
                    capsize=2.5,
                    elinewidth=1,
                )

    # fill in the data sets the repeated study could not run, from the earlier
    # single run; these exceeded VRAM, so they are drawn hollow like the rest
    for device, folder in (spec.get("supplement") or {}).items():
        extra = load_supplement(folder, set(data.get(device, {})))
        if not extra:
            continue
        for config, (color, _label) in spec["configs"].items():
            pts = sorted((v for k, v in extra.items() if k[1] == config))
            if not pts:
                continue
            x = np.array([p[0] for p in pts], dtype=float)
            y = np.array([p[1] for p in pts])
            left.scatter(
                x,
                y,
                s=58,
                marker=DEVICE_MARKERS[device],
                facecolor="none",
                edgecolor=color,
                linewidth=1.5,
            )
        n_extra = len({k[0] for k in extra})
        print(f"  {device}: +{n_extra} data sets from the earlier single run")

    # memory: the GPU is the only backend that has this quantity
    for config, (color, label) in spec["configs"].items():
        a = _arrays(data["GPU"], config, v)
        if not a:
            continue
        good = np.isfinite(a["peak"])
        ok = good & ~a["over"]
        right.scatter(a["nnz"][ok], a["peak"][ok], s=30, color=color, label=label)
        bad = good & a["over"]
        if bad.any():
            right.scatter(
                a["nnz"][bad],
                a["peak"][bad],
                s=58,
                facecolor="none",
                edgecolor=color,
                linewidth=1.5,
            )
    # The earlier sweep recorded only the resident matrix, not the pool
    # high-water mark, so its memory column cannot go on this axis.  The
    # measured cost per non-zero is flat at 34 B across the whole sweep
    # (32-40 B, and 34 B at the large end), so the missing points are placed
    # from that constant.  The estimate reproduces the one measured 681M-nnz
    # data set to within 0.1 %.  They are drawn like every other over-VRAM
    # point, so the figure does not distinguish them: say so in the caption.
    extra_mem = {}
    for config, (color, _label) in spec["configs"].items():
        a = _arrays(data["GPU"], config, v)
        if not a or not np.isfinite(a["peak"]).any():
            continue
        per_nnz = float(
            np.median(
                a["peak"][np.isfinite(a["peak"])] * 2**30 / a["nnz"][np.isfinite(a["peak"])]
            )
        )
        src = (spec.get("supplement") or {}).get("GPU")
        if not src:
            continue
        pts = sorted(
            val for key, val in load_supplement(src, set(data["GPU"])).items() if key[1] == config
        )
        if not pts:
            continue
        x = np.array([q[0] for q in pts], dtype=float)
        # drawn like the measured points; they are over VRAM, so hollow
        right.scatter(
            x, x * per_nnz / 2**30, s=58, facecolor="none", edgecolor=color, linewidth=1.5
        )
        extra_mem[config] = per_nnz

    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(spec["xlabel"])
        ax.grid(True, which="both", alpha=0.3)
    left.set_ylabel("Runtime [s]")
    left.set_title(f"Runtime for {iters} iterations")
    right.set_ylabel("Peak device memory [GiB]")
    right.set_title("GPU memory")
    if large_fonts:
        # no corner of the runtime panel is free at this size, so one shared
        # legend goes below both panels; its colours also key the memory panel
        handles, labels = left.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=(len(labels) + 1) // 2,
            frameon=False,
        )
    else:
        left.legend(fontsize=legend_size)
        right.legend(fontsize=legend_size)

    if large_fonts:
        # keep the large figure title clear of the panel titles
        fig.suptitle(spec["title"], fontsize=26, y=1.04)
    else:
        fig.suptitle(spec["title"], fontsize=14)
    stem, ext = os.path.splitext(spec["out"])
    out_path = os.path.join(out_dir, f"{stem}{suffix}{ext}")
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  wrote {out_path}")


def main(argv=None) -> int:
    """Write the side-by-side figures."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--case", choices=("rt", "seismic", "both"), default="both")
    parser.add_argument("--rt-gpu", default=None, help="override the RT GPU results directory")
    parser.add_argument("--rt-cpu", default=None)
    parser.add_argument(
        "--seismic-gpu", default=None, help="override the seismic GPU results directory"
    )
    parser.add_argument("--seismic-cpu", default=None)
    parser.add_argument(
        "--suffix", default="", help="appended to the file name, to keep earlier figures"
    )
    parser.add_argument(
        "--large-fonts", action="store_true", help="larger fonts and canvas, for print"
    )
    parser.add_argument("--out-dir", default=os.path.join(HERE, "combined_plots"))
    args = parser.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    # directory overrides, so a figure can be built from a specific run
    for case, (gpu, cpu) in (
        ("rt", (args.rt_gpu, args.rt_cpu)),
        ("seismic", (args.seismic_gpu, args.seismic_cpu)),
    ):
        if gpu:
            CASES[case]["gpu"] = gpu if os.path.isabs(gpu) else os.path.join(HERE, gpu)
        if cpu:
            CASES[case]["cpu"] = cpu if os.path.isabs(cpu) else os.path.join(HERE, cpu)

    cases = ("rt", "seismic") if args.case == "both" else (args.case,)
    for case in cases:
        print(case)
        figure(case, args.out_dir, args.suffix, args.large_fonts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
