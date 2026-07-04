# PlateauLab frontend

React + Vite + TypeScript + Three.js viewer for the PlateauLab solver. It is a
**thin client**: every vertex position, metric and curvature value it shows comes
from the FastAPI backend calling the real `solver` package. There is no fake
data, no hardcoded surface, and no placeholder control.

## Run

Start the backend first (from the repo root):

```bash
pip install fastapi uvicorn
uvicorn backend.app:app --reload --port 8000
```

Then the frontend:

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173  (proxies /api -> :8000)
```

`npm run build` type-checks (strict) and produces a production bundle in `dist/`.

## What you get

- **3D viewer** — rotate (drag), zoom (wheel), pan (right-drag) via OrbitControls.
- **Boundary** drawn as a bold crimson loop of points + edges (the pinned
  vertices); the **film** is a translucent blue surface with an optional hairline
  wireframe.
- **Solver controls** — pick a boundary and resolution, build the spanning mesh,
  choose a mode (area gradient descent / mean-curvature flow / L-BFGS-B), set the
  step size and iterations-per-update, then Start / Pause / Step once / Reset.
- **Live telemetry** — total area, area decrease, relative area change, max
  displacement, mean-curvature norm ‖H‖, mesh quality, iteration count, and
  (for circle/square) relative error vs the analytic area.
- **Convergence graph** — total area vs iteration, drawn as an SVG trace.
- **Curvature heatmap** toggle — per-vertex |H| coloured cool→warm.
- **Warnings** — degenerate-triangle count and solver status (converged /
  max_iterations / failed) are always shown; failures are never hidden.
- **Export** — download the current mesh as `.obj` and the metrics as `.csv`.

## Structure

```
src/
  api/client.ts          typed fetch wrappers matching the backend payloads
  viewer/MeshViewer.ts    Three.js scene (surface, wireframe, boundary, heatmap)
  components/
    ConvergenceGraph.tsx  SVG area-vs-iteration trace
  App.tsx                 console layout, controls, stepping loop, telemetry
  styles.css              light "lab instrument / blueprint" theme
```
