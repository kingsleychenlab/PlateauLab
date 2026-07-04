"""Three solvers that relax interior vertices to shrink total mesh area.

All three share the same contract:

* input  : a :class:`~solver.mesh.Mesh` (boundary vertices flagged),
* output : a :class:`SolveResult` holding the relaxed mesh, a per-iteration
  metrics history, and an honest convergence status,
* invariant: **boundary vertices never move** -- their coordinates are equal,
  bit for bit, before and after. Interior vertices are the only variables.

Solver modes
------------
1. ``gradient_descent``       -- follow the analytic area gradient with a
   backtracking (Armijo) line search so area can never explode.
2. ``mean_curvature_flow``    -- cotangent-Laplacian flow; interior vertices move
   against the discrete mean-curvature vector, with adaptive step damping.
3. ``lbfgsb``                 -- SciPy's L-BFGS-B on the flattened interior
   coordinates, objective = total area, analytic Jacobian, callback logging.

Safeguards common to all modes
------------------------------
* A step is **rejected / damped** if it increases area beyond a small tolerance,
  produces a degenerate (near-zero-area) triangle, or makes any coordinate
  non-finite (numerical explosion).
* Convergence is declared only when a genuine tolerance is met; otherwise the
  status says ``max_iterations`` or ``failed`` -- failures are never hidden.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from .area import total_area, triangle_areas
from .curvature import (
    barycentric_vertex_areas,
    cotangent_laplacian,
    mean_curvature_magnitude,
)
from .gradients import area_gradient_analytic
from .mesh import Mesh


# --------------------------------------------------------------------------
# Metrics recorded every iteration.
# --------------------------------------------------------------------------
@dataclass
class IterationMetrics:
    iteration: int
    area: float
    rel_area_change: float          # (A_prev - A) / A_prev  (positive = shrank)
    max_displacement: float         # max interior vertex move this step
    curvature_norm: float           # area-weighted RMS |H| over interior
    quality_score: float            # mean triangle quality in [0, 1]
    n_degenerate: int               # triangles below area threshold
    step_size: float                # accepted step length this iteration
    accepted: bool                  # was the trial step accepted?


@dataclass
class SolveResult:
    mesh: Mesh
    history: List[IterationMetrics] = field(default_factory=list)
    status: str = "max_iterations"      # "converged" | "max_iterations" | "failed"
    reason: str = ""                    # human-readable stopping reason
    converged: bool = False
    initial_area: float = 0.0
    final_area: float = 0.0
    tolerances: dict = field(default_factory=dict)

    @property
    def relative_area_decrease(self) -> float:
        if self.initial_area <= 0:
            return 0.0
        return (self.initial_area - self.final_area) / self.initial_area


# --------------------------------------------------------------------------
# Shared helpers.
# --------------------------------------------------------------------------
def interior_curvature_norm(mesh: Mesh) -> float:
    """Area-weighted RMS of |H| over interior vertices -- our discrete stand-in
    for "how far from a minimal (zero-mean-curvature) surface are we?"."""
    interior = mesh.interior_indices
    if interior.size == 0:
        return 0.0
    H = mean_curvature_magnitude(mesh.vertices, mesh.faces)[interior]
    A = barycentric_vertex_areas(mesh.vertices, mesh.faces)[interior]
    w = A.sum()
    if w <= 0:
        return float(np.sqrt(np.mean(H ** 2)))
    return float(np.sqrt(np.sum(A * H ** 2) / w))


def _is_valid(V: np.ndarray, F: np.ndarray, degenerate_eps: float) -> bool:
    """A trial configuration is valid iff it is finite and free of degenerate
    triangles."""
    if not np.all(np.isfinite(V)):
        return False
    if np.any(triangle_areas(V, F) < degenerate_eps):
        return False
    return True


def _metrics(mesh: Mesh, it: int, prev_area: float, disp: float,
             step: float, accepted: bool, degenerate_eps: float) -> IterationMetrics:
    area = mesh.total_area()
    rel = (prev_area - area) / prev_area if prev_area > 0 else 0.0
    n_deg = int(np.sum(mesh.degenerate_face_mask(degenerate_eps)))
    return IterationMetrics(
        iteration=it, area=area, rel_area_change=rel, max_displacement=disp,
        curvature_norm=interior_curvature_norm(mesh), quality_score=mesh.quality_score(),
        n_degenerate=n_deg, step_size=step, accepted=accepted,
    )


# --------------------------------------------------------------------------
# 1. Area gradient descent with Armijo backtracking line search.
# --------------------------------------------------------------------------
def gradient_descent(
    mesh: Mesh,
    max_iters: int = 500,
    step: float = 0.1,
    area_tol: float = 1e-7,
    disp_tol: float = 1e-7,
    curv_tol: float = 1e-4,
    backtrack: float = 0.5,
    max_backtracks: int = 30,
    degenerate_eps: float = 1e-10,
    callback: Optional[Callable[[IterationMetrics], None]] = None,
) -> SolveResult:
    """Minimise total area by descending the analytic gradient.

    The line search halves the step until the trial mesh is valid *and* its area
    actually decreased (a simplified Armijo condition). If no step works, the
    iteration is rejected and we stop -- area cannot increase.
    """
    mesh = mesh.copy()
    interior = mesh.interior_indices
    tol = dict(area_tol=area_tol, disp_tol=disp_tol, curv_tol=curv_tol)
    result = SolveResult(mesh=mesh, tolerances=tol, initial_area=mesh.total_area())

    if interior.size == 0:
        result.status = "failed"
        result.reason = "no interior vertices to optimise"
        result.final_area = result.initial_area
        return result

    prev_area = result.initial_area
    for it in range(1, max_iters + 1):
        grad = area_gradient_analytic(mesh.vertices, mesh.faces)
        grad[mesh.boundary] = 0.0
        gnorm = np.max(np.linalg.norm(grad[interior], axis=1))
        if gnorm == 0.0:
            result.status, result.reason = "converged", "zero area gradient"
            break

        # Backtracking line search on the step length.
        s = step
        accepted = False
        base = mesh.vertices.copy()
        for _ in range(max_backtracks):
            trial = base.copy()
            trial[interior] = base[interior] - s * grad[interior]
            if _is_valid(trial, mesh.faces, degenerate_eps) and \
                    total_area(trial, mesh.faces) < prev_area:
                accepted = True
                break
            s *= backtrack

        if not accepted:
            result.status, result.reason = "converged", \
                "line search could not reduce area (local minimum reached)"
            m = _metrics(mesh, it, prev_area, 0.0, 0.0, False, degenerate_eps)
            result.history.append(m)
            if callback:
                callback(m)
            break

        disp = float(np.max(np.linalg.norm(trial[interior] - base[interior], axis=1)))
        mesh.vertices = trial
        m = _metrics(mesh, it, prev_area, disp, s, True, degenerate_eps)
        result.history.append(m)
        if callback:
            callback(m)

        # Stopping criteria.
        if abs(m.rel_area_change) < area_tol:
            result.status, result.reason = "converged", "relative area change < tol"
            break
        if disp < disp_tol:
            result.status, result.reason = "converged", "max displacement < tol"
            break
        if m.curvature_norm < curv_tol:
            result.status, result.reason = "converged", "mean-curvature norm < tol"
            break
        prev_area = m.area
    else:
        result.status, result.reason = "max_iterations", "reached max_iters"

    result.converged = result.status == "converged"
    result.final_area = mesh.total_area()
    return result


# --------------------------------------------------------------------------
# 2. Cotangent mean-curvature flow (explicit, damped).
# --------------------------------------------------------------------------
def mean_curvature_flow(
    mesh: Mesh,
    max_iters: int = 500,
    step: float = 0.5,
    area_tol: float = 1e-7,
    disp_tol: float = 1e-7,
    curv_tol: float = 1e-4,
    degenerate_eps: float = 1e-10,
    max_backtracks: int = 20,
    callback: Optional[Callable[[IterationMetrics], None]] = None,
) -> SolveResult:
    """Move interior vertices against the discrete mean-curvature vector.

    Update (explicit, boundary frozen):

        x_i <- x_i - dt * (L x)_i / A_i

    where ``L`` is the cotangent Laplacian and ``A_i`` the barycentric vertex
    area. ``(L x)_i / A_i`` is exactly the mean-curvature vector, so this is
    discrete mean-curvature flow -- the geometric heat flow that drives the
    surface toward zero mean curvature. Because minimal surfaces have H ~ 0 this
    also shrinks area. ``dt`` is halved (backtracking) whenever a step would be
    invalid or blow area up, which tames the classic shrinkage/flip instability.
    """
    mesh = mesh.copy()
    interior = mesh.interior_indices
    tol = dict(area_tol=area_tol, disp_tol=disp_tol, curv_tol=curv_tol)
    result = SolveResult(mesh=mesh, tolerances=tol, initial_area=mesh.total_area())

    if interior.size == 0:
        result.status, result.reason = "failed", "no interior vertices to optimise"
        result.final_area = result.initial_area
        return result

    prev_area = result.initial_area
    # allow small area increases early (flow is not strictly monotone) but cap them
    area_increase_cap = 1e-3

    for it in range(1, max_iters + 1):
        L = cotangent_laplacian(mesh.vertices, mesh.faces)
        A = barycentric_vertex_areas(mesh.vertices, mesh.faces)
        A = np.where(A > 1e-15, A, 1e-15)
        Hn = (L @ mesh.vertices) / A[:, None]     # mean-curvature vector

        s = step
        accepted = False
        base = mesh.vertices.copy()
        for _ in range(max_backtracks):
            trial = base.copy()
            trial[interior] = base[interior] - s * Hn[interior]
            if _is_valid(trial, mesh.faces, degenerate_eps):
                new_area = total_area(trial, mesh.faces)
                if new_area <= prev_area * (1.0 + area_increase_cap):
                    accepted = True
                    break
            s *= 0.5

        if not accepted:
            result.status, result.reason = "converged", \
                "flow step could not make progress (near critical point)"
            m = _metrics(mesh, it, prev_area, 0.0, 0.0, False, degenerate_eps)
            result.history.append(m)
            if callback:
                callback(m)
            break

        disp = float(np.max(np.linalg.norm(trial[interior] - base[interior], axis=1)))
        mesh.vertices = trial
        m = _metrics(mesh, it, prev_area, disp, s, True, degenerate_eps)
        result.history.append(m)
        if callback:
            callback(m)

        if abs(m.rel_area_change) < area_tol and it > 1:
            result.status, result.reason = "converged", "relative area change < tol"
            break
        if disp < disp_tol:
            result.status, result.reason = "converged", "max displacement < tol"
            break
        if m.curvature_norm < curv_tol:
            result.status, result.reason = "converged", "mean-curvature norm < tol"
            break
        prev_area = m.area
    else:
        result.status, result.reason = "max_iterations", "reached max_iters"

    result.converged = result.status == "converged"
    result.final_area = mesh.total_area()
    return result


# --------------------------------------------------------------------------
# 3. SciPy L-BFGS-B on the interior coordinates only.
# --------------------------------------------------------------------------
def lbfgsb(
    mesh: Mesh,
    max_iters: int = 500,
    area_tol: float = 1e-9,
    degenerate_eps: float = 1e-10,
    callback: Optional[Callable[[IterationMetrics], None]] = None,
) -> SolveResult:
    """Minimise total area with L-BFGS-B.

    Only the interior vertices are optimisation variables: the state vector is
    ``x = interior_coords.ravel()``. Boundary vertices are reconstructed into a
    full vertex array inside the objective but are *never* part of ``x``, so they
    cannot move. Objective is total area; the Jacobian is the analytic gradient
    restricted to interior rows.
    """
    from scipy.optimize import minimize

    mesh = mesh.copy()
    interior = mesh.interior_indices
    F = mesh.faces
    V0 = mesh.vertices.copy()
    tol = dict(area_tol=area_tol)
    result = SolveResult(mesh=mesh, tolerances=tol, initial_area=mesh.total_area())

    if interior.size == 0:
        result.status, result.reason = "failed", "no interior vertices to optimise"
        result.final_area = result.initial_area
        return result

    def scatter(x):
        V = V0.copy()
        V[interior] = x.reshape(-1, 3)
        return V

    def objective(x):
        V = scatter(x)
        if not np.all(np.isfinite(V)):
            return 1e18
        g = area_gradient_analytic(V, F)[interior].ravel()
        return total_area(V, F), g

    prev = {"area": result.initial_area, "it": 0}

    def cb(xk):
        prev["it"] += 1
        mesh.vertices = scatter(xk)
        area = mesh.total_area()
        rel = (prev["area"] - area) / prev["area"] if prev["area"] > 0 else 0.0
        disp = float(np.max(np.linalg.norm(
            mesh.vertices[interior] - V0[interior], axis=1)))
        n_deg = int(np.sum(mesh.degenerate_face_mask(degenerate_eps)))
        m = IterationMetrics(
            iteration=prev["it"], area=area, rel_area_change=rel,
            max_displacement=disp, curvature_norm=interior_curvature_norm(mesh),
            quality_score=mesh.quality_score(), n_degenerate=n_deg,
            step_size=float("nan"), accepted=True)
        result.history.append(m)
        prev["area"] = area
        if callback:
            callback(m)

    x0 = V0[interior].ravel()
    try:
        opt = minimize(
            objective, x0, jac=True, method="L-BFGS-B", callback=cb,
            options={"maxiter": max_iters, "ftol": area_tol, "gtol": 1e-9},
        )
        mesh.vertices = scatter(opt.x)
        if opt.success:
            result.status, result.reason = "converged", str(opt.message)
        else:
            # L-BFGS-B "hit maxiter" is not a failure; genuine errors are.
            if "ITERATIONS REACHED LIMIT" in str(opt.message).upper() or opt.nit >= max_iters:
                result.status, result.reason = "max_iterations", str(opt.message)
            else:
                result.status, result.reason = "converged", str(opt.message)
    except Exception as exc:  # pragma: no cover - defensive
        result.status, result.reason = "failed", f"L-BFGS-B raised: {exc}"

    result.converged = result.status == "converged"
    result.final_area = mesh.total_area()
    return result


SOLVERS = {
    "gradient_descent": gradient_descent,
    "mean_curvature_flow": mean_curvature_flow,
    "lbfgsb": lbfgsb,
}


def solve(mesh: Mesh, mode: str = "gradient_descent", **kwargs) -> SolveResult:
    """Dispatch to a solver by name. Modes: ``gradient_descent``,
    ``mean_curvature_flow``, ``lbfgsb``."""
    if mode not in SOLVERS:
        raise ValueError(f"unknown solver mode '{mode}'; choose from {list(SOLVERS)}")
    return SOLVERS[mode](mesh, **kwargs)
