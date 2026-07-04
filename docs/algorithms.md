# Algorithms & Solver Modes

PlateauLab ships three solvers. All optimise **only interior vertices**, keep the
boundary pinned, record per-iteration metrics, and refuse steps that would
increase area too much, create degenerate triangles, or produce non-finite
coordinates.

Shared per-iteration metrics (see `solver/optimizers.py::IterationMetrics`):
`area`, `rel_area_change`, `max_displacement`, `curvature_norm`,
`quality_score`, `n_degenerate`, `step_size`, `accepted`.

---

## 1. Area gradient descent (`gradient_descent`)

Follows the exact analytic area gradient with an **Armijo backtracking line
search**.

```
for each iteration:
    g = ∇E(V)                         # analytic, from cross products
    g[boundary] = 0                   # boundary is frozen
    s = step
    repeat up to max_backtracks:
        V_trial = V ; V_trial[interior] -= s * g[interior]
        if V_trial is valid and area(V_trial) < area(V):
            accept ; break
        s *= 0.5                       # halve the step and retry
    if no step reduced area: stop (local minimum)
```

*Validity* = all coordinates finite **and** no triangle below the degenerate
area threshold. Because a step is accepted only when area strictly decreases,
**area is monotonically non-increasing** — verified by
`test_gradient_descent_never_increases_area_on_accepted_steps`.

Best for: robust, guaranteed-descent relaxation; the default.

---

## 2. Cotangent mean-curvature flow (`mean_curvature_flow`)

Moves interior vertices against the discrete mean-curvature vector:

```
x_i ← x_i − dt · (L x)_i / A_i
```

with `L` the cotangent Laplacian and `A_i` the barycentric vertex area — i.e.
discrete geometric heat flow toward zero mean curvature. `dt` is halved
(backtracking) whenever a step would be invalid or increase area beyond a small
cap, which tames the classic shrinkage/flip instability of explicit
mean-curvature flow.

Best for: smoothing bumpy surfaces quickly and reaching the catenoid-like shape
of the two-ring example. It allows *tiny* transient area increases (flow is not
strictly monotone), so use gradient descent when you need guaranteed monotone
area.

---

## 3. SciPy L-BFGS-B (`lbfgsb`)

Hands the problem to a quasi-Newton optimiser.

- **Variables:** the flattened interior coordinates `x = interior_coords.ravel()`
  only. Boundary vertices are scattered back into a full vertex array inside the
  objective but are **never** optimisation variables — they cannot move.
- **Objective:** total mesh area.
- **Jacobian:** the analytic area gradient restricted to interior rows.
- **Callback:** logs the same metrics each iteration.

Best for: fastest convergence on well-behaved boundaries (circle, square). A
maxiter stop reports `max_iterations`, not `failed`; genuine solver exceptions
report `failed`.

---

## Initial mesh construction

See `solver/boundaries.py`.

- **Disk topology** (single boundary loop): a 2D unit-disk template is built once
  — boundary points on the unit circle, interior points on concentric rings,
  triangulated by Delaunay. The template's boundary is mapped onto the 3D curve,
  and interior vertices get a **harmonic initial guess** (solve the uniform graph
  Laplacian so each interior vertex is the average of its neighbours). Harmonic
  initialisation yields a smooth, non-self-intersecting starting surface.

- **Annulus topology** (two boundary loops, the two-ring / catenoid case): a
  structured cylinder of intermediate rings connects the two boundary rings, the
  rings linearly interpolated as the initial guess. End rings are fixed; the
  intermediate rings are interior.

## Numerical safeguards summary

| Risk | Guard |
|------|-------|
| Bad learning rate / area explosion | Backtracking line search; reject steps that raise area. |
| Degenerate (sliver) triangles | Reject any trial with a triangle below the area threshold. |
| Flipped / badly-conditioned triangles | Triangle-quality score tracked; degenerate detection; damping. |
| Exploding vertices (NaN/Inf) | Reject any non-finite trial configuration. |
| Silent failure | Status is `converged` / `max_iterations` / `failed`, always reported. |
| Two-ring collapse | Warn on degenerate faces / large area loss (neck pinch). |
