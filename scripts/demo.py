#!/usr/bin/env python3
"""End-to-end demo: build a boundary, relax it, export mesh + metrics, and (if
matplotlib is available) save a before/after figure.

Outputs (mesh .obj, metrics .csv, before/after plot) are written by default to
    ~/Desktop/PlateauLab_Exports/<name>_<solver>/
Pass --outdir to override the base folder.

Usage:
    python scripts/demo.py                       # circle, gradient descent
    python scripts/demo.py --name saddle --solver mean_curvature_flow
    python scripts/demo.py --name two_rings --separation 1.2 --outdir ~/plateau
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from solver import export_dir, make_example, solve, write_metrics_csv, write_obj  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description="PlateauLab demo pipeline")
    p.add_argument("--name", default="circle")
    p.add_argument("--solver", default="gradient_descent",
                   choices=["gradient_descent", "mean_curvature_flow", "lbfgsb"])
    p.add_argument("--resolution", type=int, default=48)
    p.add_argument("--max-iters", type=int, default=500)
    p.add_argument("--separation", type=float, default=None,
                   help="ring separation for two_rings")
    p.add_argument("--outdir", default=None,
                   help="override the base output folder "
                        "(default: ~/Desktop/PlateauLab_Exports)")
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args(argv)

    # Each run gets its own subfolder so files stay grouped, e.g.
    # ~/Desktop/PlateauLab_Exports/saddle_mean_curvature_flow/
    run_dir = export_dir(args.outdir, subdir=f"{args.name}_{args.solver}")
    kwargs = {}
    if args.separation is not None:
        kwargs["separation"] = args.separation

    mesh, meta = make_example(args.name, resolution=args.resolution, **kwargs)
    mesh0 = mesh.copy()
    print(f"boundary: {meta.name} | {meta.description}")
    print(f"expected: {meta.expected}")

    res = solve(mesh, mode=args.solver, max_iters=args.max_iters)
    print(f"solver={args.solver} status={res.status} ({res.reason})")
    print(f"initial area={res.initial_area:.6f} final area={res.final_area:.6f} "
          f"decrease={res.relative_area_decrease * 100:.3f}%")
    if res.history:
        last = res.history[-1]
        print(f"final |H|={last.curvature_norm:.4e} quality={last.quality_score:.3f} "
              f"degenerate faces={last.n_degenerate}")
    if not res.converged and res.status == "failed":
        print("WARNING: optimization FAILED -- see status above.")

    obj_path = run_dir / f"{args.name}.obj"
    csv_path = run_dir / f"{args.name}_metrics.csv"
    write_obj(res.mesh, str(obj_path))
    write_metrics_csv(res.history, str(csv_path))

    saved = [obj_path, csv_path]
    if not args.no_plot:
        try:
            sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                            "..", "examples"))
            from _common import plot_before_after
            fig_path = run_dir / f"{args.name}_before_after.png"
            plot_before_after(mesh0, res, f"{meta.name} ({args.solver})",
                              save=str(fig_path))
            saved.append(fig_path)
        except Exception as exc:  # pragma: no cover
            print(f"[plot skipped: {exc}]")

    print(f"\nSaved to {run_dir}:")
    for path in saved:
        print(f"  {path}")


if __name__ == "__main__":
    main()
