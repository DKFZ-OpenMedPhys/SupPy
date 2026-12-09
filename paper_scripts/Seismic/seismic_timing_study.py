"""Repeated timing study of the seismic sweep, matching the TG119 measurement.
This script was set up with the help of claude code.
"""

from __future__ import annotations

import os
import sys


def _preset_threads() -> None:
    """Pin the BLAS thread count before numpy is imported.

    The thread-pool environment variables are read when numpy and scipy load
    their backends, so this has to run before they are imported.
    """
    if "--threads" not in sys.argv:
        return
    value = sys.argv[sys.argv.index("--threads") + 1]
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[name] = value


_preset_threads()

import argparse  # noqa: E402
import csv  # noqa: E402
import fnmatch  # noqa: E402
import gc  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import random  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import seismic_sweep_runtime_study as S  # noqa: E402
from suppy.feasibility._hyperplanes._variants import DROPHyperplane  # noqa: E402
from suppy.perturbations import PowerSeriesGradientPerturbation  # noqa: E402
from suppy.projections import BoxProjection, SequentialProjection  # noqa: E402
from suppy.superiorization import Superiorization  # noqa: E402

#: Columns of ``timing_runs.csv``.
RUN_FIELDS = [
    "dataset",
    "backend",
    "config",
    "repeat",
    "status",
    "error",
    "grid_n",
    "sources",
    "receivers",
    "m",
    "n",
    "nnz",
    "density",
    "iters",
    "relaxation",
    "threads",
    "tv_impl",
    "t_read",
    "t_tocsr",
    "t_transfer",
    "t_build",
    "t_solve",
    "t_total",
    "t_solve_per_iter",
    "device_peak_gb",
    "free_vram_before_gb",
    "vram_spill_risk",
    "sm_clock_before",
    "sm_clock_after",
    "gpu_temp_after",
    "gpu_power_after",
    "throttle",
]

#: Columns of ``timing_summary.csv``; the statistics are over the repeats.
SUMMARY_FIELDS = [
    "dataset",
    "backend",
    "config",
    "repeats",
    "status",
    "grid_n",
    "sources",
    "receivers",
    "m",
    "n",
    "nnz",
    "density",
    "iters",
    "relaxation",
    "threads",
    "tv_impl",
    "vram_spill_risk",
    "t_read",
    "t_tocsr",
    "t_transfer_median",
    "t_build_median",
    "t_solve_median",
    "t_solve_min",
    "t_solve_max",
    "t_solve_std",
    "t_total_median",
    "t_total_min",
    "t_total_max",
    "t_total_std",
    "t_total_rsd_pct",
    "t_solve_per_iter_median",
    "device_peak_gb_median",
]


def free_device(backend: str) -> None:
    """Release device memory between repeats."""
    gc.collect()
    if backend == "gpu":
        S.gpu_free_all()


def device_peak_gb(backend: str) -> float:
    """Device memory high-water mark in GiB, or NaN on the CPU backend."""
    if backend != "gpu":
        return float("nan")
    return S.cp.get_default_memory_pool().total_bytes() / 2**30


def free_vram_gb(backend: str) -> float:
    """Free device memory in GiB, or NaN on the CPU backend."""
    if backend != "gpu":
        return float("nan")
    try:
        return S.device_free_gb()
    except Exception:  # pragma: no cover - best effort
        return float("nan")


def telemetry(backend: str) -> dict:
    """GPU clock and power readings, empty on the CPU backend."""
    if backend != "gpu":
        return {}
    try:
        return S.gpu_telemetry()
    except Exception:  # pragma: no cover - telemetry is best effort
        return {}


def build_solver(A_dev, b_dev, meta: dict, spec: dict, relaxation: float, tv_impl: str) -> tuple:
    """Assemble the feasibility algorithm and, if asked for, the perturbation.

    Returns
    -------
    tuple
        ``(solver, basic)``.
    """
    drop = DROPHyperplane(A_dev, b_dev, algorithmic_relaxation=relaxation)
    basic = SequentialProjection([drop, BoxProjection(0, 1)])
    if spec["objective"] is None:
        return basic, basic
    func, grad = S.make_objective(spec["objective"], meta["grid_n"], tv_impl)
    perturbation = PowerSeriesGradientPerturbation(func, grad, **S.PERTURBATION)
    return Superiorization(basic, perturbation), basic


def measure_once(A_host, b_host, meta: dict, spec: dict, args: argparse.Namespace) -> dict:
    """Run transfer, build and solve once, timing each stage."""
    backend = args.backend
    free_device(backend)
    before = telemetry(backend)

    S.sync(backend)
    t0 = time.perf_counter()
    A_dev, b_dev, _ = S.to_backend(A_host, b_host, b_host, backend)
    S.sync(backend)
    t_transfer = time.perf_counter() - t0

    S.sync(backend)
    t0 = time.perf_counter()
    solver, _ = build_solver(A_dev, b_dev, meta, spec, args.relaxation, args.tv_impl)
    x0 = S.cp.zeros(A_dev.shape[1]) if backend == "gpu" else np.zeros(A_dev.shape[1])
    S.sync(backend)
    t_build = time.perf_counter() - t0

    S.sync(backend)
    t0 = time.perf_counter()
    solver.solve(
        x0.copy(), max_iter=args.iters, storage=False, alternative_stopping_criterion=S.never_stop
    )
    S.sync(backend)
    t_solve = time.perf_counter() - t0

    after = telemetry(backend)
    result = {
        "t_transfer": t_transfer,
        "t_build": t_build,
        "t_solve": t_solve,
        "t_total": t_transfer + t_build + t_solve,
        "t_solve_per_iter": t_solve / max(1, args.iters),
        "device_peak_gb": device_peak_gb(backend),
        "free_vram_before_gb": free_vram_gb(backend),
        "sm_clock_before": before.get("sm_clock_mhz", ""),
        "sm_clock_after": after.get("sm_clock_mhz", ""),
        "gpu_temp_after": after.get("gpu_temp_c", ""),
        "gpu_power_after": after.get("gpu_power_w", ""),
        "throttle": after.get("throttle", ""),
    }
    del solver, x0, A_dev, b_dev
    free_device(backend)
    return result


def summarise(rows: list) -> dict:
    """Collapse the repeats of one configuration into one summary row."""
    ok = [r for r in rows if r["status"] == "ok"]
    base = rows[0]
    out = {
        k: base.get(k, "")
        for k in (
            "dataset",
            "backend",
            "config",
            "grid_n",
            "sources",
            "receivers",
            "m",
            "n",
            "nnz",
            "density",
            "iters",
            "relaxation",
            "threads",
            "tv_impl",
            "vram_spill_risk",
            "t_read",
            "t_tocsr",
        )
    }
    out["repeats"] = len(ok)
    out["status"] = "ok" if ok else base["status"]
    if not ok:
        return out

    def stats(key):
        return [float(r[key]) for r in ok]

    totals, solves = stats("t_total"), stats("t_solve")
    out["t_transfer_median"] = statistics.median(stats("t_transfer"))
    out["t_build_median"] = statistics.median(stats("t_build"))
    out["t_solve_median"] = statistics.median(solves)
    out["t_solve_min"], out["t_solve_max"] = min(solves), max(solves)
    out["t_solve_std"] = statistics.stdev(solves) if len(solves) > 1 else 0.0
    out["t_total_median"] = statistics.median(totals)
    out["t_total_min"], out["t_total_max"] = min(totals), max(totals)
    out["t_total_std"] = statistics.stdev(totals) if len(totals) > 1 else 0.0
    out["t_total_rsd_pct"] = (
        100 * out["t_total_std"] / out["t_total_median"] if out["t_total_median"] else float("nan")
    )
    out["t_solve_per_iter_median"] = statistics.median(stats("t_solve_per_iter"))
    peaks = [float(r["device_peak_gb"]) for r in ok if r["device_peak_gb"] == r["device_peak_gb"]]
    out["device_peak_gb_median"] = statistics.median(peaks) if peaks else float("nan")
    return out


def write_csv(path: str, rows: list, fields: list) -> None:
    """Write *rows* to *path*, ignoring keys outside *fields*."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def process_dataset(meta: dict, args: argparse.Namespace) -> tuple:
    """Measure every configuration on one data set."""
    name = meta.get("dataset") or meta.get("name")
    print(
        f"\n{'=' * 78}\n{name}   nnz={int(meta['nnz']):,}   "
        f"{int(meta['m'])}x{int(meta['n'])}   N={meta['grid_n']}\n{'=' * 78}"
    )

    est = meta.get("est_device_gb", float("nan"))
    if args.max_device_gb is not None and args.backend == "gpu" and est > args.max_device_gb:
        print(f"  skipped: estimated {est:.1f} GiB > --max-device-gb {args.max_device_gb}")
        return [
            {
                "dataset": name,
                "backend": args.backend,
                "config": "-",
                "repeat": 0,
                "status": "skipped",
                "error": "device estimate exceeds limit",
                "nnz": int(meta["nnz"]),
            }
        ], []

    try:
        A, b, _b_noise, _x_true, load_times = S.load_dataset(meta["path"])
    except (MemoryError, OSError, ValueError) as exc:
        print(f"  load failed: {type(exc).__name__}: {exc}")
        return [
            {
                "dataset": name,
                "backend": args.backend,
                "config": "-",
                "repeat": 0,
                "status": "load_failed",
                "error": f"{type(exc).__name__}: {exc}",
                "nnz": int(meta["nnz"]),
            }
        ], []
    print(f"  read {load_times['t_read']:.1f} s (+{load_times['t_tocsr']:.1f} s CSC->CSR)")

    free_before = S.device_free_gb() if args.backend == "gpu" else float("nan")
    spill = (
        "yes"
        if (
            args.backend == "gpu"
            and est == est
            and free_before == free_before
            and est > free_before
        )
        else "no"
    )
    if spill == "yes":
        print(
            f"  WARNING: {est:.1f} GiB needed but {free_before:.1f} GiB free; "
            f"the driver will page to host memory and the timings are not comparable"
        )

    common = {
        "dataset": name,
        "backend": args.backend,
        "grid_n": meta["grid_n"],
        "sources": meta.get("sources", ""),
        "receivers": meta.get("receivers", ""),
        "m": int(meta["m"]),
        "n": int(meta["n"]),
        "nnz": int(meta["nnz"]),
        "density": meta.get("density", ""),
        "iters": args.iters,
        "relaxation": args.relaxation,
        "threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        "tv_impl": args.tv_impl,
        "vram_spill_risk": spill,
        "t_read": load_times["t_read"],
        "t_tocsr": load_times["t_tocsr"],
    }

    run_rows, summary_rows = [], []
    for config in args.configs:
        spec = S.CONFIGS[config]
        print(f"  {config}: ", end="", flush=True)
        try:  # untimed dummy solve, to warm the driver and the memory pool
            A_dev, b_dev, _ = S.to_backend(A, b, b, args.backend)
            # bind both returns: a throwaway name would keep the algorithm - and
            # through it the device matrix - alive past the del below, so the
            # pool could not release it and every timed repeat would allocate a
            # second copy of the matrix
            warm, warm_basic = build_solver(
                A_dev, b_dev, meta, spec, args.relaxation, args.tv_impl
            )
            x0 = S.cp.zeros(A_dev.shape[1]) if args.backend == "gpu" else np.zeros(A_dev.shape[1])
            warm.solve(
                x0,
                max_iter=args.warmup_iters,
                storage=False,
                alternative_stopping_criterion=S.never_stop,
            )
            del warm, warm_basic, x0, A_dev, b_dev
            free_device(args.backend)
        except Exception as exc:  # noqa: BLE001 - the repeats record the failure
            print(f"warm-up failed: {type(exc).__name__}: {exc} ", end="", flush=True)

        rows = []
        for repeat in range(args.repeats):
            row = dict(common, config=config, repeat=repeat, status="ok", error="")
            try:
                row.update(measure_once(A, b, meta, spec, args))
                print(f"{row['t_total']:.1f}s ", end="", flush=True)
            except Exception as exc:  # noqa: BLE001 - keep going with the next repeat
                row["status"] = type(exc).__name__
                row["error"] = str(exc)[:300]
                print(f"FAILED({type(exc).__name__}) ", end="", flush=True)
                if args.traceback:
                    traceback.print_exc()
                free_device(args.backend)
            rows.append(row)
        run_rows.extend(rows)
        summary = summarise(rows)
        summary_rows.append(summary)
        if summary.get("t_total_median"):
            print(
                f"-> median {summary['t_total_median']:.1f} s "
                f"(solve {summary['t_solve_median']:.1f} s, "
                f"+-{summary['t_total_rsd_pct']:.1f}%)"
            )
        else:
            print()

    del A, b
    gc.collect()
    free_device(args.backend)
    return run_rows, summary_rows


def parse_args(argv=None) -> argparse.Namespace:
    """Parse the command line."""
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--data-dir", default=os.path.join(here, "seismic_data"))
    parser.add_argument(
        "--out-dir", default=None, help="default: seismic_timing_results_<backend>"
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="glob patterns selecting data set names, e.g. '*N128*'",
    )
    parser.add_argument(
        "--configs", nargs="*", default=None, help="default: the sweep's DEFAULT_CONFIGS"
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=1000,
        help="iterations per run; early stopping is disabled (default 1000)",
    )
    parser.add_argument(
        "--repeats", type=int, default=3, help="timed repeats per configuration (default 3)"
    )
    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=5,
        help="untimed iterations before the repeats (default 5)",
    )
    parser.add_argument("--relaxation", type=float, default=1.0)
    parser.add_argument("--tv-impl", default="fused", choices=list(S.TV_IMPLEMENTATIONS))
    parser.add_argument(
        "--threads",
        type=str,
        default=None,
        help="BLAS threads, applied before numpy is imported (CPU backend)",
    )
    parser.add_argument(
        "--max-device-gb",
        type=float,
        default=None,
        help="skip data sets whose device estimate exceeds this",
    )
    parser.add_argument("--order", choices=("nnz", "nnz-desc", "name", "random"), default="nnz")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--traceback", action="store_true")
    args = parser.parse_args(argv)
    if args.out_dir is None:
        args.out_dir = os.path.join(here, f"seismic_timing_results_{args.backend}")
    return args


def main(argv=None) -> int:
    """Run the repeated timing study."""
    args = parse_args(argv)
    if args.configs is None:
        args.configs = list(S.DEFAULT_CONFIGS)
    unknown = [c for c in args.configs if c not in S.CONFIGS]
    if unknown:
        print(f"unknown configurations: {', '.join(unknown)}")
        print(f"available: {', '.join(S.CONFIGS)}")
        return 2

    paths = sorted(glob.glob(os.path.join(args.data_dir, "*.mat")))
    if not paths:
        print(f"no .mat files in {args.data_dir}")
        return 1
    metas = []
    for path in paths:
        try:
            meta = S.read_meta(path)
            meta.setdefault("path", path)
            metas.append(meta)
        except Exception as exc:  # noqa: BLE001 - an unreadable file must not stop the sweep
            print(f"skipping {os.path.basename(path)}: {type(exc).__name__}: {exc}")
    if args.datasets:
        metas = [
            m
            for m in metas
            if any(
                fnmatch.fnmatch(m.get("dataset") or m.get("name"), pat) for pat in args.datasets
            )
        ]
    if args.order == "nnz":
        metas.sort(key=lambda m: m["nnz"])
    elif args.order == "nnz-desc":
        metas.sort(key=lambda m: -m["nnz"])
    elif args.order == "name":
        metas.sort(key=lambda m: m.get("dataset") or m.get("name"))
    else:
        random.Random(args.seed).shuffle(metas)

    print(
        f"{len(metas)} data sets x {len(args.configs)} configurations "
        f"x {args.repeats} repeats x {args.iters} iterations, backend {args.backend}"
    )
    if args.dry_run:
        print(f"\n{'dataset':<28}{'nnz':>16}{'est device GB':>15}")
        for m in metas:
            print(
                f"{(m.get('dataset') or m.get('name')):<28}{int(m['nnz']):>16,}"
                f"{m.get('est_device_gb', float('nan')):>15.2f}"
            )
        return 0

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "run_config.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "argv": sys.argv,
                "args": vars(args),
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": np.__version__,
                "threads_env": {
                    k: os.environ.get(k)
                    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
                },
            },
            handle,
            indent=2,
            default=str,
        )

    run_rows, summary_rows = [], []
    runs_path = os.path.join(args.out_dir, "timing_runs.csv")
    summary_path = os.path.join(args.out_dir, "timing_summary.csv")
    for meta in metas:
        try:
            runs, summaries = process_dataset(meta, args)
        except Exception as exc:  # noqa: BLE001 - one bad data set must not end the sweep
            print(f"  data set failed: {type(exc).__name__}: {exc}")
            if args.traceback:
                traceback.print_exc()
            runs = [
                {
                    "dataset": meta.get("dataset") or meta.get("name"),
                    "backend": args.backend,
                    "config": "-",
                    "repeat": 0,
                    "status": type(exc).__name__,
                    "error": str(exc)[:300],
                    "nnz": int(meta["nnz"]),
                }
            ]
            summaries = []
        run_rows.extend(runs)
        summary_rows.extend(summaries)
        write_csv(runs_path, run_rows, RUN_FIELDS)  # written incrementally,
        write_csv(summary_path, summary_rows, SUMMARY_FIELDS)  # so a stop loses nothing

    print(f"\nwrote {runs_path}\nwrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
