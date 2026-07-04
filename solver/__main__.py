"""``python -m solver --validate`` : run the known-surface validation suite.

Also supports ``python -m solver --demo NAME`` for a quick single-example run.
This mirrors scripts/validate.py so the suite is reachable without the scripts
directory on the path.
"""
from __future__ import annotations

import argparse

from .validation import validate_example


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m solver")
    p.add_argument("--validate", action="store_true",
                   help="run the known-surface validation suite")
    p.add_argument("--solver", default="gradient_descent")
    p.add_argument("--resolution", type=int, default=40)
    args = p.parse_args(argv)

    if not args.validate:
        p.print_help()
        return 0

    names = ["circle", "square", "two_rings", "twisted_loop", "saddle"]
    passed = 0
    for name in names:
        r = validate_example(name, solver=args.solver, resolution=args.resolution)
        print(r.summary())
        print()
        passed += int(r.passed)
    print(f"=== {passed}/{len(names)} PASSED ===")
    return 0 if passed == len(names) else 1


if __name__ == "__main__":
    raise SystemExit(main())
