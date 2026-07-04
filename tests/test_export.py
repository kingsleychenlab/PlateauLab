"""OBJ export preserves vertex/face counts; CSV export writes one row/iteration."""
import csv

import numpy as np

from solver import make_example, solve, write_metrics_csv, write_obj
from solver.export import read_obj_counts


def test_obj_preserves_counts(tmp_path):
    mesh, _ = make_example("twisted_loop", resolution=24)
    path = tmp_path / "mesh.obj"
    write_obj(mesh, str(path))
    nv, nf = read_obj_counts(str(path))
    assert nv == mesh.n_vertices
    assert nf == mesh.n_faces


def test_obj_roundtrip_vertices(tmp_path):
    mesh, _ = make_example("circle", resolution=16)
    path = tmp_path / "c.obj"
    write_obj(mesh, str(path))
    # Parse vertices back and confirm they match within float print precision.
    verts = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
    verts = np.array(verts)
    assert verts.shape == mesh.vertices.shape
    assert np.allclose(verts, mesh.vertices, atol=1e-6)


def test_metrics_csv(tmp_path):
    mesh, _ = make_example("circle", resolution=16)
    interior = mesh.interior_indices
    mesh.vertices[interior, 2] += 0.2
    res = solve(mesh, mode="gradient_descent", max_iters=30)
    path = tmp_path / "metrics.csv"
    write_metrics_csv(res.history, str(path))
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(res.history)
    assert "area" in rows[0] and "curvature_norm" in rows[0]
