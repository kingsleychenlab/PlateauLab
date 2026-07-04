# PlateauLab

**PlateauLab is an interactive numerical solver for approximating minimal
surfaces spanning arbitrary 3D boundary curves using triangle-mesh optimisation,
area minimisation, and discrete differential geometry.**

Give it a closed 3D boundary (a circle, a square, two rings, a twisted loop, a
random spline…). PlateauLab builds a spanning triangle mesh, **locks the boundary
vertices**, and iteratively relaxes only the interior vertices to minimise total
surface area — the discrete version of the classic *Plateau problem* (the soap
film on a wire loop).

<p align="center">
  <img src="docs/images/two_rings_before_after.png" width="90%"
       alt="Two rings relaxing into a catenoid-like surface"><br>
  <em>Two coaxial rings: an initial cylinder (left) relaxes into a
  catenoid-like neck (right) as interior vertices minimise area.</em>
</p>

> ⚠️ **What this is and isn't.** PlateauLab computes a **discrete approximation**
> of a minimal surface, *not* an exact analytic solution. Triangle areas and the
> total area are computed exactly; the "minimal" surface, the mean curvature and
> convergence are discrete approximations whose accuracy depends on mesh
> resolution, initialisation, step size and boundary geometry. See
> [Mathematical Accuracy](#mathematical-accuracy).

---

## Why it's interesting

A smooth minimal surface is a critical point of area, which is equivalent to
having **mean curvature H ≈ 0 everywhere**. PlateauLab exploits the exact
identity that the *gradient of total area* equals the *cotangent Laplacian*
applied to vertex positions (which is also the discrete mean-curvature vector).
So "minimise area" and "flow to zero curvature" are the same motion — and both
are offered as solver modes that agree at convergence.

---

## Quickstart (Python solver — start here)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # numpy + scipy are enough for the core

# 1. Run the known-surface validation suite (prints PASS/FAIL per example)
python -m solver --validate

# 2. Full demo pipeline: relax a boundary, export .obj + .csv, save a figure
#    -> saved to ~/Desktop/PlateauLab_Exports/<name>_<solver>/
python scripts/demo.py --name circle
python scripts/demo.py --name saddle --solver mean_curvature_flow
python scripts/demo.py --name two_rings --separation 1.2
python scripts/demo.py --name saddle --outdir ~/plateau   # override the folder

# 3. Individual annotated examples (save before/after PNGs to the export folder)
python examples/circle.py
python examples/catenoid_boundary.py

# 4. Tests
python -m pytest tests/ -q
```

Minimal API:

```python
from solver import make_example, solve, write_obj

mesh, meta = make_example("circle", resolution=48)   # build spanning mesh
result = solve(mesh, mode="gradient_descent", max_iters=500)

print(result.status, result.final_area)              # 'converged' 3.1287...
for m in result.history:                             # per-iteration metrics
    print(m.iteration, m.area, m.curvature_norm)
write_obj(result.mesh, "disk.obj")
```

---

## Solver modes

| Mode | Idea | Notes |
|------|------|-------|
| `gradient_descent` | Descend the exact analytic area gradient with Armijo backtracking line search. | Default. **Area monotonically non-increasing.** |
| `mean_curvature_flow` | Move interior vertices against the cotangent-Laplacian mean-curvature vector. | Fast smoothing; tiny transient area increases allowed. |
| `lbfgsb` | SciPy L-BFGS-B on flattened **interior** coordinates only. | Quasi-Newton; fastest on well-behaved boundaries. |

All three keep boundary vertices fixed, log per-iteration metrics, and reject
steps that explode area, degenerate triangles, or produce NaNs. See
[docs/algorithms.md](docs/algorithms.md).

## Built-in boundaries

`circle` (→ flat disk), `square` (→ flat square), `two_rings` (→ catenoid-like),
`twisted_loop`, `saddle`, `helicoid_like`, `random_spline`, `knot_like`
(qualitative). See `solver/boundaries.py`.

## Live metrics recorded every iteration

total surface area · relative area change · max vertex displacement · approximate
mean-curvature norm (area-weighted RMS of |H| over interior) · mesh-quality score
· degenerate-triangle count · convergence status. Export to CSV with
`write_metrics_csv`, mesh to OBJ with `write_obj`.

---

## Mathematical Accuracy

**Computed exactly**

- Each triangle area `A = ½‖(b−a)×(c−a)‖` (vector cross product).
- Total mesh area `E = Σ A_t` (the energy minimised).
- The analytic area gradient (validated against finite differences to ~1e-6).

**Approximated discretely**

- The *minimal* surface itself (piecewise-flat mesh, interior vertices relaxed).
- Mean curvature, via the cotangent Laplacian normalised by vertex area. We never
  claim "zero curvature" — only *approximately near-zero mean curvature under the
  discrete mesh approximation*.

**Validation used** (see [docs/validation.md](docs/validation.md))

- Circle → area vs `πr²` and interior planarity.
- Square → area vs `side²` and planarity.
- Two rings → area shrinks, no collapse; catenoid-**like**, not claimed exact.
- Unit tests for area, boundary-lock, monotone descent, degenerate detection,
  OBJ/CSV export, and L-BFGS-B decrease.

**Known limitations**

- Discretization error: polygonal boundaries make areas approximate.
- Local minima: initialisation can change the discrete surface reached.
- Two-ring separation has a real stability threshold (~1.33·radius); beyond it no
  stable catenoid exists and the flow pinches — PlateauLab warns instead of
  faking a result.
- Results depend on **mesh resolution, initialisation, step size and boundary
  geometry**.

Full derivations: [docs/math.md](docs/math.md).

---

## Interactive web app (optional)

A React + Vite + TypeScript + Three.js frontend with a FastAPI backend gives a
3D viewer (rotate/zoom/pan), solver controls (start/pause/step/reset, mode, step
size, iterations), live metrics, a convergence graph, a curvature heatmap toggle,
wireframe toggle, and OBJ/CSV export.

```bash
# backend
pip install fastapi uvicorn
uvicorn backend.app:app --reload --port 8000

# frontend
cd frontend && npm install && npm run dev
```

See [frontend/README.md](frontend/README.md). The frontend calls the same solver
package — **no fake data, no hardcoded surfaces, no placeholder buttons**.

---

## Project layout

```
solver/       core: mesh, boundaries, area, gradients, curvature, optimizers, export, validation
examples/     annotated per-boundary demo scripts (save before/after figures)
scripts/      validate.py (known-surface suite) · demo.py (full pipeline)
tests/        pytest suite (area, boundary lock, area decrease, degenerate, export, validation)
docs/         math.md · algorithms.md · validation.md · references.md · images/
backend/      FastAPI service exposing the solver to the frontend
frontend/     React + Vite + TypeScript + Three.js viewer & controls
```

## Output location

By default every export from the Python scripts — meshes (`.obj`), metrics
(`.csv`), and before/after plots/screenshots — is written to:

```text
~/Desktop/PlateauLab_Exports/
```

The folder is created automatically (derived from `Path.home()`, so no username
or machine path is hardcoded). `scripts/demo.py` groups each run in a subfolder
named `<boundary>_<solver>`, e.g.

```text
~/Desktop/PlateauLab_Exports/saddle_mean_curvature_flow/
    saddle.obj
    saddle_metrics.csv
    saddle_before_after.png
```

Each run prints the exact saved paths when it finishes. Pass `--outdir` to any
script to override the base folder (`--outdir ~/plateau` writes to
`~/plateau/<boundary>_<solver>/`). In the web app, `.obj`/`.csv` are downloaded
through the browser, so they land wherever your browser saves downloads.

## Screenshots / demo

The example and demo scripts save before/after PNGs to the export folder above
(a few committed samples live in `docs/images/`). To record a GIF of a live
relaxation, capture the frontend viewer while a solve runs, or stitch
per-iteration frames with e.g. `convert -delay 8 frame_*.png relax.gif`
(ImageMagick).

## References & attribution

Built from scratch using standard discrete-differential-geometry results; no code
copied from the reference repositories. Full citations and attribution policy in
[docs/references.md](docs/references.md).

## License

MIT (see `LICENSE`).
