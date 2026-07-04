"""FastAPI service that drives the PlateauLab solver interactively.

The frontend is a thin client: it never computes geometry itself. Every vertex
position, metric and curvature value it displays comes from this service calling
the real ``solver`` package -- there is **no fake data and no hardcoded surface**.

Interaction model
-----------------
The solver runs *incrementally*. A session holds the current mesh; each ``/step``
call advances the optimisation by ``n_steps`` iterations from wherever the mesh
currently is, so the client can start / pause / single-step / reset naturally.

Endpoints
---------
- ``GET  /api/examples``            list built-in boundaries.
- ``POST /api/session``            create a session for an example (returns mesh).
- ``POST /api/session/{id}/step``   advance the solver; returns new vertices +
  metrics + per-vertex mean curvature (for the heatmap).
- ``POST /api/session/{id}/reset``  reset to the initial mesh.
- ``GET  /api/session/{id}/obj``    download the current mesh as OBJ.
- ``GET  /api/session/{id}/csv``    download the metrics history as CSV.
"""
from __future__ import annotations

import io
import os
import sys
import uuid
from dataclasses import asdict
from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from solver import EXAMPLE_NAMES, make_example, write_obj  # noqa: E402
from solver.curvature import mean_curvature_magnitude  # noqa: E402
from solver.optimizers import IterationMetrics, solve  # noqa: E402

app = FastAPI(title="PlateauLab", version="0.1.0")

# Dev CORS: the Vite dev server runs on a different port.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Session:
    def __init__(self, name: str, resolution: int, params: dict):
        self.name = name
        self.resolution = resolution
        self.params = params
        self.mesh, self.meta = make_example(name, resolution=resolution, **params)
        self.initial = self.mesh.copy()
        self.history: List[IterationMetrics] = []
        self.iter_offset = 0
        self.status = "ready"
        self.reason = ""

    def reset(self):
        self.mesh = self.initial.copy()
        self.history = []
        self.iter_offset = 0
        self.status = "ready"
        self.reason = ""


SESSIONS: Dict[str, Session] = {}


# ----------------------------- payloads --------------------------------
class CreateReq(BaseModel):
    name: str
    resolution: int = 40
    separation: Optional[float] = None
    seed: Optional[int] = None


class StepReq(BaseModel):
    mode: str = "gradient_descent"
    n_steps: int = 20
    step_size: Optional[float] = None


def _mesh_payload(session: Session, include_topology: bool):
    mesh = session.mesh
    curv = mean_curvature_magnitude(mesh.vertices, mesh.faces)
    # zero-out boundary curvature (its one-ring is open and meaningless)
    curv = curv.copy()
    curv[mesh.boundary] = 0.0
    payload = {
        "vertices": mesh.vertices.astype(float).ravel().tolist(),
        "curvature": curv.astype(float).tolist(),
        "area": mesh.total_area(),
        "quality": mesh.quality_score(),
        "n_degenerate": int(np.sum(mesh.degenerate_face_mask())),
    }
    if include_topology:
        payload["faces"] = mesh.faces.astype(int).ravel().tolist()
        payload["boundary"] = mesh.boundary.astype(bool).tolist()
        payload["n_vertices"] = mesh.n_vertices
        payload["n_faces"] = mesh.n_faces
        payload["meta"] = {
            "name": session.meta.name,
            "description": session.meta.description,
            "expected": session.meta.expected,
            "analytic_area": session.meta.analytic_area,
            "topology": session.meta.topology,
        }
    return payload


# ----------------------------- routes ----------------------------------
@app.get("/api/examples")
def list_examples():
    return {"examples": EXAMPLE_NAMES}


@app.post("/api/session")
def create_session(req: CreateReq):
    if req.name not in EXAMPLE_NAMES:
        raise HTTPException(400, f"unknown example '{req.name}'")
    params = {}
    if req.separation is not None:
        params["separation"] = req.separation
    if req.seed is not None:
        params["seed"] = req.seed
    try:
        session = Session(req.name, req.resolution, params)
    except Exception as exc:
        raise HTTPException(500, f"failed to build mesh: {exc}")
    sid = uuid.uuid4().hex[:12]
    SESSIONS[sid] = session
    payload = _mesh_payload(session, include_topology=True)
    payload["session"] = sid
    return payload


def _get(sid: str) -> Session:
    if sid not in SESSIONS:
        raise HTTPException(404, "session not found")
    return SESSIONS[sid]


@app.post("/api/session/{sid}/step")
def step(sid: str, req: StepReq):
    session = _get(sid)
    kwargs = {"max_iters": max(1, req.n_steps)}
    if req.step_size is not None:
        # both gradient descent and MCF accept `step`
        kwargs["step"] = req.step_size
    try:
        res = solve(session.mesh, mode=req.mode, **kwargs)
    except Exception as exc:
        session.status, session.reason = "failed", str(exc)
        raise HTTPException(500, f"solver failed: {exc}")

    session.mesh = res.mesh
    # renumber iterations so history is continuous across step calls
    new_metrics = []
    for m in res.history:
        d = asdict(m)
        d["iteration"] = session.iter_offset + m.iteration
        new_metrics.append(d)
    session.iter_offset += len(res.history)
    session.history.extend(IterationMetrics(**d) for d in new_metrics)
    session.status = res.status
    session.reason = res.reason

    payload = _mesh_payload(session, include_topology=False)
    payload["metrics"] = new_metrics
    payload["status"] = res.status
    payload["reason"] = res.reason
    payload["converged"] = res.converged
    payload["total_iterations"] = session.iter_offset
    return payload


@app.post("/api/session/{sid}/reset")
def reset(sid: str):
    session = _get(sid)
    session.reset()
    payload = _mesh_payload(session, include_topology=True)
    payload["session"] = sid
    return payload


@app.get("/api/session/{sid}/obj", response_class=PlainTextResponse)
def download_obj(sid: str):
    session = _get(sid)
    buf = io.StringIO()
    # reuse the exact same writer as the CLI
    tmp = f"/tmp/plateaulab_{sid}.obj"
    write_obj(session.mesh, tmp)
    with open(tmp) as fh:
        return fh.read()


@app.get("/api/session/{sid}/csv", response_class=PlainTextResponse)
def download_csv(sid: str):
    session = _get(sid)
    fields = ["iteration", "area", "rel_area_change", "max_displacement",
              "curvature_norm", "quality_score", "n_degenerate", "step_size",
              "accepted"]
    lines = [",".join(fields)]
    for m in session.history:
        d = asdict(m)
        lines.append(",".join(str(d[k]) for k in fields))
    return "\n".join(lines)


@app.get("/api/health")
def health():
    return {"status": "ok", "sessions": len(SESSIONS)}
