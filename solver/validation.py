"""Known-surface validation: run a built-in example and check it against what
mathematics predicts.

The philosophy here is *no faking*: we never hardcode a final surface or a
"nice" number. We run the actual solver on the actual mesh and then measure

* how much area the solver removed,
* the residual discrete mean-curvature norm,
* for cases with an analytic answer (circle -> pi r^2, square -> side^2) the
  relative error of the final area,
* for the circle/square, how planar the relaxed interior became (a flat disk /
  flat square is the true minimal surface of a planar boundary).

A check ``pass``es only if the measured numbers meet stated thresholds. Failures
are reported, not swallowed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .boundaries import make_example
from .mesh import Mesh
from .optimizers import solve


@dataclass
class ValidationReport:
    name: str
    solver: str
    initial_area: float
    final_area: float
    relative_area_decrease: float
    curvature_norm: float
    converged: bool
    status: str
    analytic_area: Optional[float] = None
    relative_area_error: Optional[float] = None   # vs analytic, when available
    planarity: Optional[float] = None             # max |signed distance| / scale
    passed: bool = False
    notes: str = ""

    def summary(self) -> str:
        lines = [
            f"[{'PASS' if self.passed else 'FAIL'}] {self.name}  (solver={self.solver})",
            f"    initial area      : {self.initial_area:.6f}",
            f"    final area        : {self.final_area:.6f}",
            f"    rel. area decrease: {self.relative_area_decrease * 100:.3f}%",
            f"    curvature norm    : {self.curvature_norm:.4e}",
            f"    convergence       : {self.status} (converged={self.converged})",
        ]
        if self.analytic_area is not None:
            lines.append(f"    analytic area     : {self.analytic_area:.6f}")
            lines.append(f"    rel. area error   : {self.relative_area_error * 100:.3f}%")
        if self.planarity is not None:
            lines.append(f"    planarity residual: {self.planarity:.4e}")
        if self.notes:
            lines.append(f"    note              : {self.notes}")
        return "\n".join(lines)


def planarity_residual(mesh: Mesh) -> float:
    """Max distance of any interior vertex from the best-fit plane through *all*
    vertices, normalised by the mesh's bounding-box diagonal. ~0 means planar."""
    V = mesh.vertices
    centroid = V.mean(axis=0)
    _, _, vt = np.linalg.svd(V - centroid, full_matrices=False)
    normal = vt[-1]
    dist = np.abs((V[mesh.interior_indices] - centroid) @ normal)
    scale = np.linalg.norm(V.max(axis=0) - V.min(axis=0))
    scale = scale if scale > 1e-12 else 1.0
    return float(dist.max() / scale)


def validate_example(
    name: str,
    solver: str = "gradient_descent",
    resolution: int = 40,
    max_iters: int = 600,
    area_error_tol: float = 0.05,
    planarity_tol: float = 1e-3,
    **example_kwargs,
) -> ValidationReport:
    """Run ``name`` through ``solver`` and produce a pass/fail report."""
    mesh, meta = make_example(name, resolution=resolution, **example_kwargs)
    res = solve(mesh, mode=solver, max_iters=max_iters)

    report = ValidationReport(
        name=name, solver=solver,
        initial_area=res.initial_area, final_area=res.final_area,
        relative_area_decrease=res.relative_area_decrease,
        curvature_norm=res.history[-1].curvature_norm if res.history else float("nan"),
        converged=res.converged, status=res.status,
        analytic_area=meta.analytic_area,
    )

    checks = []
    # Area must not have increased (allow tiny numerical slack).
    checks.append(res.relative_area_decrease > -1e-6)

    if meta.analytic_area is not None:
        err = abs(res.final_area - meta.analytic_area) / meta.analytic_area
        report.relative_area_error = err
        checks.append(err < area_error_tol)

    if name in ("circle", "square"):
        report.planarity = planarity_residual(res.mesh)
        checks.append(report.planarity < planarity_tol)
        report.notes = "planar boundary: expect flat minimal surface"
    elif name in ("two_rings", "catenoid", "rings"):
        report.notes = ("catenoid-LIKE; not claimed exact. "
                        "Check area shrank and shape stayed symmetric.")
        if res.mesh.has_degenerate():
            report.notes += " WARNING: degenerate triangles -> possible collapse."
            checks.append(False)
    else:
        report.notes = "qualitative example; only checks area did not increase."

    report.passed = all(checks)
    return report


def validate_all(solver: str = "gradient_descent", resolution: int = 36):
    """Validate the analytic + qualitative examples and return a list of
    reports. Used by scripts/validate.py and the --validate CLI."""
    names = ["circle", "square", "two_rings", "twisted_loop", "saddle"]
    return [validate_example(n, solver=solver, resolution=resolution) for n in names]
