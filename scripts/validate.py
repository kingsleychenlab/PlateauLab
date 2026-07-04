#!/usr/bin/env python3
"""Run the known-surface validation suite and print a pass/fail report.

Usage:
    python scripts/validate.py                 # all examples, gradient descent
    python scripts/validate.py --solver lbfgsb
    python scripts/validate.py --name circle --resolution 64
    python scripts/validate.py --examples circle square two_rings

For each example it prints: initial area, final area, relative area decrease,
mean-curvature norm, relative error against the known analytic area (when one
exists), and PASS/FAIL. Nothing is hardcoded -- every number comes from actually
running the solver.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from solver.validation import validate_example  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description="PlateauLab validation suite")
    p.add_argument("--solver", default="gradient_descent",
                   choices=["gradient_descent", "mean_curvature_flow", "lbfgsb"])
    p.add_argument("--resolution", type=int, default=40)
    p.add_argument("--max-iters", type=int, default=600)
    p.add_argument("--name", default=None,
                   help="validate a single example by name")
    p.add_argument("--examples", nargs="*", default=None,
                   help="explicit list of examples to validate")
    args = p.parse_args(argv)

    if args.name:
        names = [args.name]
    elif args.examples:
        names = args.examples
    else:
        names = ["circle", "square", "two_rings", "twisted_loop", "saddle"]

    reports = []
    for name in names:
        try:
            r = validate_example(name, solver=args.solver,
                                 resolution=args.resolution,
                                 max_iters=args.max_iters)
        except Exception as exc:
            print(f"[FAIL] {name}: solver raised {exc!r}")
            reports.append(None)
            continue
        print(r.summary())
        print()
        reports.append(r)

    ok = [r for r in reports if r is not None and r.passed]
    total = len(reports)
    print(f"=== {len(ok)}/{total} examples PASSED "
          f"(solver={args.solver}, resolution={args.resolution}) ===")
    # Non-zero exit code if anything failed -- useful for CI.
    return 0 if len(ok) == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
