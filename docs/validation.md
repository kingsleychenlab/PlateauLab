# Validation: How Mathematical Accuracy Is Checked

PlateauLab's correctness rests on two pillars: **unit tests** (small, exact,
deterministic checks of the primitives and invariants) and **known-surface
validation** (running the real solver on boundaries whose answer mathematics
predicts, and measuring the error). Nothing is hardcoded — every reported number
comes from actually running the code.

## Running the checks

```bash
python -m pytest tests/ -q            # unit + integration tests
python -m solver --validate           # known-surface validation suite
python scripts/validate.py --solver lbfgsb --resolution 64   # richer report
```

## 1. Unit tests (`tests/`)

| Test file | What it proves |
|-----------|----------------|
| `test_area.py` | Right triangle (3,4)→area 6; unit triangle→0.5; unit square split into two triangles→1.0; area is orientation-independent; **analytic area gradient matches finite differences** (~1e-6). |
| `test_boundary_lock.py` | Boundary vertices are **bit-for-bit unchanged** after every solver (`gradient_descent`, `mean_curvature_flow`, `lbfgsb`); interior vertices *do* move; boundary count is correct. |
| `test_optimization_decreases_area.py` | A perturbed (bumpy) disk relaxes to smaller area; **accepted gradient-descent steps never increase area**; mean-curvature flow reduces the curvature norm; an already-flat disk is recognised as (near) minimal. |
| `test_degenerate_triangles.py` | Collinear triangles are detected as degenerate; healthy ones are not; the `Mesh.has_degenerate` flag works; the solver never creates degenerate triangles. |
| `test_export.py` | OBJ export **preserves vertex and face counts**; vertices round-trip; metrics CSV has one row per iteration. |
| `test_validation.py` | L-BFGS-B objective decreases on a simple boundary; circle→disk and square→square area/planarity checks; two-ring area shrinks without collapse. |

## 2. Known-surface validation (`solver/validation.py`)

Each example runs the solver, then compares against theory.

### Circle boundary → flat disk

- Expected minimal surface: a flat disk of area **πr²**.
- Checks: relative area error vs `πr²` below tolerance (5%); **planarity
  residual** (max out-of-plane distance of interior vertices, normalised) below
  `1e-3`.
- Note: the finite polygonal boundary makes the discrete area slightly *less*
  than `πr²`; this discretization error shrinks as resolution rises
  (e.g. ~0.4% at resolution 40).

### Square boundary → flat square

- Expected minimal surface: the flat square of area **side²**.
- Checks: relative area error vs `side²`; planarity residual — both small.

### Two parallel rings → catenoid-**like**

- Expected behaviour: a catenoid-like neck when the ring separation is within the
  stable range. We **do not** claim the exact analytic catenoid — the boundary
  sampling and cylinder parameterization only approximate that setup.
- Checks: area shrank; no degenerate triangles (no collapse). If the separation
  is too large the neck pinches; the report emits a **warning** and marks the
  case failed rather than pretending it converged to a catenoid.

### Twisted loop / saddle / helicoid-like / random spline

- **Qualitative only.** No analytic reference is asserted. The check is simply
  that area did not increase and the solver stayed numerically healthy.

## 3. What the `--validate` report prints

For each example: initial area, final area, relative area decrease, curvature
norm, relative error against the known analytic area (when available), planarity
(circle/square), convergence status, and **PASS/FAIL**. The process exits
non-zero if any example fails, so it can gate CI.

## Known limitations

- Discretization error is inherent: reported areas are polygonal approximations.
- Local minima: a different initialisation can converge to a different discrete
  surface.
- The two-ring case has a genuine stability threshold (~1.33·radius separation
  for the analytic catenoid); beyond it no stable spanning catenoid exists and
  the discrete flow reflects that by pinching.
- Knot-like boundaries are unknotted look-alikes; true knots cannot bound an
  embedded disk and are not attempted.
