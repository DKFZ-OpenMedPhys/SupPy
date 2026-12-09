"""Repeated timing study of the TG119 sweep, matching the seismic measurement.

This file was set up with the help of Claude Code.
"""

from __future__ import annotations

import os
import sys


def _preset_threads() -> None:
    """Pin the BLAS thread count before numpy is imported.

    The thread-pool environment variables are read when numpy and scipy load
    their backends, so this has to run before any of them is imported - which is
    why it sits above the rest of the imports.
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

#: Stages whose sum is the reported total.
TOTAL_STAGES = ("t_transfer", "t_build", "t_solve")

#: Columns of ``timing_runs.csv``.
RUN_FIELDS = [
    "dataset",
    "backend",
    "config",
    "repeat",
    "status",
    "error",
    "bixel_width",
    "dose_grid_res",
    "m",
    "n",
    "nnz",
    "density",
    "frac",
    "iters",
    "threads",
    "t_read",
    "t_tocsr",
    "t_slice",
    "t_transfer",
    "t_build",
    "t_solve",
    "t_total",
    "t_solve_per_iter",
    "device_peak_gb",
    "free_vram_before_gb",
    "sm_clock_before",
    "sm_clock_after",
    "gpu_temp_after",
    "gpu_power_after",
    "throttle",
    "objective_final",
    "prox_c_final",
    "prox_q_final",
]

#: Columns of ``timing_summary.csv``; the statistics are over the repeats.
SUMMARY_FIELDS = [
    "dataset",
    "backend",
    "config",
    "repeats",
    "status",
    "bixel_width",
    "dose_grid_res",
    "m",
    "n",
    "nnz",
    "density",
    "frac",
    "iters",
    "threads",
    "t_read",
    "t_tocsr",
    "t_slice",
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


def import_backend(backend: str):
    """Import the sweep module that builds the inputs for *backend*.

    Both modules expose the same construction API, so everything below is
    written against whichever one is returned.

    Parameters
    ----------
    backend : {"gpu", "cpu"}
        Which backend to measure.

    Returns
    -------
    module
        ``dij_sweep_runtime_study`` or ``dij_sweep_runtime_study_cpu``.
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if backend == "gpu":
        import dij_sweep_runtime_study as module
    else:
        import dij_sweep_runtime_study_cpu as module
    return module


def transfer_blocks(blocks: dict, backend: str, rt) -> tuple:
    """Put the row blocks where the solver will use them, and time it.

    On the GPU each block is copied and then multiplied once, because that first
    product is where cuSPARSE sorts column indices and allocates the memory that
    goes with it.  On the CPU the blocks are already in place, so the stage costs
    nothing and is reported as zero.

    Parameters
    ----------
    blocks : dict
        Host CSR blocks from ``row_blocks``.
    backend : {"gpu", "cpu"}
        Which backend to prepare for.
    rt : module
        The imported backend module.

    Returns
    -------
    tuple
        ``(blocks_for_solver, seconds)``.
    """
    if backend == "cpu":
        return blocks, 0.0

    cp = rt.cp
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    out = {}
    for key, block in blocks.items():
        out[key] = cp.sparse.csr_matrix(block)
        probe = out[key] @ cp.ones(out[key].shape[1])
        del probe
    cp.cuda.Stream.null.synchronize()
    return out, time.perf_counter() - t0


def sync(backend: str, rt) -> None:
    """Wait for the device to finish, so a timing boundary means something."""
    if backend == "gpu":
        rt.cp.cuda.Stream.null.synchronize()


def free_device(backend: str, rt) -> None:
    """Release device memory between repeats."""
    gc.collect()
    if backend == "gpu":
        rt.cp.get_default_memory_pool().free_all_blocks()
        rt.cp.get_default_pinned_memory_pool().free_all_blocks()


def device_peak_gb(backend: str, rt) -> float:
    """Device memory high-water mark in GiB, or NaN on the CPU backend."""
    if backend != "gpu":
        return float("nan")
    return rt.cp.get_default_memory_pool().total_bytes() / 2**30


def free_vram_gb(backend: str, rt=None) -> float:
    """Free device memory in GiB, or NaN on the CPU backend."""
    if backend != "gpu" or rt is None:
        return float("nan")
    try:
        return rt.device_free_gb()
    except Exception:  # pragma: no cover - best effort
        return float("nan")


def telemetry(backend: str, rt) -> dict:
    """GPU clock and power readings, empty on the CPU backend."""
    if backend != "gpu" or not hasattr(rt, "gpu_telemetry"):
        return {}
    try:
        return rt.gpu_telemetry()
    except Exception:  # pragma: no cover - telemetry is best effort
        return {}


def final_proximities(basic, backend: str, rt) -> tuple:
    """Last recorded C and Q proximity, as plain floats.

    ``proximities`` is a list for some algorithms and a device array for others,
    so it is converted rather than tested for truth.  This is bookkeeping, not
    measurement, so any failure here yields NaN instead of losing the run.

    Returns
    -------
    tuple
        ``(prox_c, prox_q)``; entries are NaN when unavailable.
    """
    try:
        prox = getattr(basic, "proximities", None)
        if prox is None or len(prox) == 0:
            return float("nan"), float("nan")
        last = prox[-1]
        if backend == "gpu" and isinstance(last, rt.cp.ndarray):
            last = last.get()
        flat = np.ravel(np.asarray(last, dtype=float))
        return (
            float(flat[0]) if flat.size else float("nan"),
            float(flat[1]) if flat.size > 1 else float("nan"),
        )
    except Exception:  # noqa: BLE001 - never fail a run over a reported extra
        return float("nan"), float("nan")


def measure_once(
    blocks: dict, bounds: dict, frac: float, spec: dict, iters: int, backend: str, rt
) -> dict:
    """Run transfer, build and solve once, timing each stage.

    Parameters
    ----------
    blocks : dict
        Host CSR blocks.
    bounds : dict
        Per-organ row ranges inside each block.
    frac : float
        Number of fractions.
    spec : dict
        Entry of ``CONFIGS`` describing the configuration.
    iters : int
        Iterations to perform; early stopping is disabled.
    backend : {"gpu", "cpu"}
        Which backend to measure.
    rt : module
        The imported backend module.

    Returns
    -------
    dict
        Stage timings, the final objective and proximities, and the device peak.
    """
    free_device(backend, rt)
    before = telemetry(backend, rt)

    solver_blocks, t_transfer = transfer_blocks(blocks, backend, rt)

    sync(backend, rt)
    t0 = time.perf_counter()
    basic = rt.build_basic_algorithm(solver_blocks, bounds, frac)
    objective = rt.build_objective(solver_blocks, bounds)
    if spec["perturbation"] is None:
        solver = basic
    else:
        perturbation = rt.PowerSeriesGradientPerturbation(
            objective.objective_value, objective.objective_gradient, **spec["perturbation"]
        )
        solver = rt.SplitSuperiorization(basic, input_perturbation_scheme=perturbation)
    x0 = rt.starting_point(solver_blocks, frac, "scaled")
    sync(backend, rt)
    t_build = time.perf_counter() - t0

    sync(backend, rt)
    t0 = time.perf_counter()
    x = solver.solve(x0.copy(), max_iter=iters, alternative_stopping_criterion=rt.never_stop)
    sync(backend, rt)
    t_solve = time.perf_counter() - t0

    after = telemetry(backend, rt)
    result = {
        "t_transfer": t_transfer,
        "t_build": t_build,
        "t_solve": t_solve,
        "t_total": t_transfer + t_build + t_solve,
        "t_solve_per_iter": t_solve / max(1, iters),
        "device_peak_gb": device_peak_gb(backend, rt),
        "objective_final": float(objective.objective_value(x)),
        "sm_clock_before": before.get("sm_clock_mhz", ""),
        "sm_clock_after": after.get("sm_clock_mhz", ""),
        "gpu_temp_after": after.get("gpu_temp_c", ""),
        "gpu_power_after": after.get("gpu_power_w", ""),
        "throttle": after.get("throttle", ""),
        "free_vram_before_gb": free_vram_gb(backend, rt),
    }
    result["prox_c_final"], result["prox_q_final"] = final_proximities(basic, backend, rt)

    del solver, basic, objective, x, x0, solver_blocks
    free_device(backend, rt)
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
            "bixel_width",
            "dose_grid_res",
            "m",
            "n",
            "nnz",
            "density",
            "frac",
            "iters",
            "threads",
            "t_read",
            "t_tocsr",
            "t_slice",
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


def process_dataset(meta: dict, args: argparse.Namespace, rt) -> tuple:
    """Measure every configuration on one data set.

    Returns
    -------
    tuple
        ``(run_rows, summary_rows)``.
    """
    name = meta["name"]
    print(
        f"\n{'=' * 78}\n{name}   nnz={int(meta['nnz']):,}   "
        f"voxels={int(meta['m']):,}   bixels={int(meta['n']):,}\n{'=' * 78}"
    )

    limit_key = "est_device_gb" if args.backend == "gpu" else "est_host_gb"
    limit = args.max_device_gb if args.backend == "gpu" else args.max_host_gb
    if limit is not None and meta[limit_key] > limit:
        print(f"  skipped: estimated {meta[limit_key]:.1f} GiB > limit {limit}")
        return [
            {
                "dataset": name,
                "backend": args.backend,
                "config": "-",
                "repeat": 0,
                "status": "skipped",
                "error": f"{limit_key} exceeds limit",
                "nnz": int(meta["nnz"]),
            }
        ], []

    frac = args.frac if args.frac is not None else meta["numOfFractions"]
    try:
        A, labels, idxs, load_times = rt.load_dataset(meta["file"])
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

    blocks, bounds, t_slice = rt.row_blocks(A, dict(zip(labels, idxs)))
    del A
    gc.collect()
    for block in blocks.values():
        block.sort_indices()
    print(
        f"  read {load_times['t_read']:.1f} s (+{load_times['t_tocsr']:.1f} s CSC->CSR), "
        f"sliced {t_slice:.1f} s, blocks sorted"
    )

    common = {
        "dataset": name,
        "backend": args.backend,
        "bixel_width": meta.get("bixelWidth", ""),
        "dose_grid_res": meta.get("doseGridRes", ""),
        "m": int(meta["m"]),
        "n": int(meta["n"]),
        "nnz": int(meta["nnz"]),
        "density": meta.get("density", ""),
        "frac": frac,
        "iters": args.iters,
        "threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        "t_read": load_times["t_read"],
        "t_tocsr": load_times["t_tocsr"],
        "t_slice": t_slice,
    }

    run_rows, summary_rows = [], []
    for config in args.configs:
        spec = rt.CONFIGS[config]
        print(f"  {config}: ", end="", flush=True)
        try:  # untimed dummy solve, to warm the driver and the memory pool
            warm_blocks, _ = transfer_blocks(blocks, args.backend, rt)
            warm_basic = rt.build_basic_algorithm(warm_blocks, bounds, frac)
            warm_obj = rt.build_objective(warm_blocks, bounds)
            warm_solver = (
                warm_basic
                if spec["perturbation"] is None
                else rt.SplitSuperiorization(
                    warm_basic,
                    input_perturbation_scheme=rt.PowerSeriesGradientPerturbation(
                        warm_obj.objective_value,
                        warm_obj.objective_gradient,
                        **spec["perturbation"],
                    ),
                )
            )
            warm_solver.solve(
                rt.starting_point(warm_blocks, frac, "scaled"),
                max_iter=args.warmup_iters,
                alternative_stopping_criterion=rt.never_stop,
            )
            del warm_solver, warm_basic, warm_obj, warm_blocks
            free_device(args.backend, rt)
        except Exception as exc:  # noqa: BLE001 - the repeats record the failure
            print(f"warm-up failed: {type(exc).__name__}: {exc}")

        rows = []
        for repeat in range(args.repeats):
            row = dict(common, config=config, repeat=repeat, status="ok", error="")
            try:
                row.update(measure_once(blocks, bounds, frac, spec, args.iters, args.backend, rt))
                print(f"{row['t_total']:.1f}s ", end="", flush=True)
            except Exception as exc:  # noqa: BLE001 - keep going with the next repeat
                row["status"] = type(exc).__name__
                row["error"] = str(exc)[:300]
                print(f"FAILED({type(exc).__name__}) ", end="", flush=True)
                if args.traceback:
                    traceback.print_exc()
                free_device(args.backend, rt)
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

    del blocks
    gc.collect()
    free_device(args.backend, rt)
    return run_rows, summary_rows


def parse_args(argv=None) -> argparse.Namespace:
    """Parse the command line."""
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--data-dir", default=os.path.join(here, "dij_sweep"))
    parser.add_argument("--out-dir", default=None, help="default: dij_timing_results_<backend>")
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="glob patterns selecting data set names, e.g. '*bix5*'",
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
    parser.add_argument(
        "--frac", type=float, default=None, help="override the number of fractions"
    )
    parser.add_argument(
        "--threads",
        type=str,
        default=None,
        help="BLAS threads, applied before numpy is imported (CPU backend)",
    )
    parser.add_argument("--max-device-gb", type=float, default=None)
    parser.add_argument("--max-host-gb", type=float, default=None)
    parser.add_argument("--order", choices=("nnz", "nnz-desc", "name", "random"), default="nnz")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="list the data sets and the planned work, run nothing",
    )
    parser.add_argument("--traceback", action="store_true")
    args = parser.parse_args(argv)
    if args.out_dir is None:
        args.out_dir = os.path.join(here, f"dij_timing_results_{args.backend}")
    return args


def main(argv=None) -> int:
    """Run the repeated timing study."""
    args = parse_args(argv)
    rt = import_backend(args.backend)
    if args.configs is None:
        args.configs = list(rt.DEFAULT_CONFIGS)
    unknown = [c for c in args.configs if c not in rt.CONFIGS]
    if unknown:
        print(f"unknown configurations: {', '.join(unknown)}")
        print(f"available: {', '.join(rt.CONFIGS)}")
        return 2

    paths = sorted(glob.glob(os.path.join(args.data_dir, "*.mat")))
    if not paths:
        print(f"no .mat files in {args.data_dir}")
        return 1
    metas = [rt.read_meta(p) for p in paths]
    if args.datasets:
        metas = [m for m in metas if any(fnmatch.fnmatch(m["name"], pat) for pat in args.datasets)]
    if args.order == "nnz":
        metas.sort(key=lambda m: m["nnz"])
    elif args.order == "nnz-desc":
        metas.sort(key=lambda m: -m["nnz"])
    elif args.order == "name":
        metas.sort(key=lambda m: m["name"])
    else:
        random.Random(args.seed).shuffle(metas)

    print(
        f"{len(metas)} data sets x {len(args.configs)} configurations "
        f"x {args.repeats} repeats x {args.iters} iterations, backend {args.backend}"
    )
    if args.dry_run:
        print(f"\n{'dataset':<26}{'nnz':>16}{'est device GB':>15}{'est host GB':>13}")
        for m in metas:
            print(
                f"{m['name']:<26}{int(m['nnz']):>16,}"
                f"{m['est_device_gb']:>15.2f}{m['est_host_gb']:>13.2f}"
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
            runs, summaries = process_dataset(meta, args, rt)
        except Exception as exc:  # noqa: BLE001 - one bad data set must not end the sweep
            print(f"  data set failed: {type(exc).__name__}: {exc}")
            if args.traceback:
                traceback.print_exc()
            runs = [
                {
                    "dataset": meta["name"],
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
