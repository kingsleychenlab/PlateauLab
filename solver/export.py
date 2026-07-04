"""Mesh and metrics export (.obj and .csv).

The OBJ writer is intentionally hand-rolled (no third-party dependency) so it is
trivial to prove it preserves vertex and face counts exactly -- a property the
test-suite checks. ``trimesh`` / ``meshio`` are optional and only used for
importing/round-tripping if a caller wants them.
"""

from __future__ import annotations

import csv
from dataclasses import asdict
from typing import Iterable

import numpy as np

from .mesh import Mesh


def write_obj(mesh: Mesh, path: str) -> None:
    """Write ``mesh`` to a Wavefront ``.obj`` file.

    Vertices are written as ``v x y z`` and faces as ``f i j k`` with **1-based**
    indices (the OBJ convention). The number of ``v`` and ``f`` lines equals the
    mesh's vertex and face counts exactly.
    """
    V = mesh.vertices
    F = mesh.faces
    with open(path, "w") as fh:
        fh.write("# PlateauLab mesh export\n")
        fh.write(f"# vertices: {V.shape[0]} faces: {F.shape[0]}\n")
        for x, y, z in V:
            fh.write(f"v {x:.10g} {y:.10g} {z:.10g}\n")
        for a, b, c in F:
            fh.write(f"f {a + 1} {b + 1} {c + 1}\n")


def read_obj_counts(path: str):
    """Return ``(n_vertices, n_faces)`` counted from an OBJ file -- used by the
    export test to confirm counts survive a write."""
    nv = nf = 0
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                nv += 1
            elif line.startswith("f "):
                nf += 1
    return nv, nf


def write_metrics_csv(history: Iterable, path: str) -> None:
    """Write a list of :class:`~solver.optimizers.IterationMetrics` to CSV.

    One row per iteration, one column per metric, in iteration order.
    """
    history = list(history)
    fields = [
        "iteration", "area", "rel_area_change", "max_displacement",
        "curvature_norm", "quality_score", "n_degenerate", "step_size", "accepted",
    ]
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for m in history:
            row = asdict(m) if not isinstance(m, dict) else m
            writer.writerow({k: row[k] for k in fields})
