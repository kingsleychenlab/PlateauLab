"""Degenerate (near-zero-area) triangle detection and solver safeguards."""
import numpy as np

from solver.area import degenerate_face_mask, triangle_areas
from solver.mesh import Mesh
from solver import make_example, solve


def test_collinear_triangle_is_degenerate():
    # Three collinear points -> zero area -> degenerate.
    V = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=float)
    F = np.array([[0, 1, 2]])
    assert triangle_areas(V, F)[0] < 1e-12
    assert degenerate_face_mask(V, F)[0]


def test_healthy_triangle_is_not_degenerate():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    F = np.array([[0, 1, 2]])
    assert not degenerate_face_mask(V, F)[0]


def test_mesh_has_degenerate_flag():
    V = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0]], dtype=float)
    F = np.array([[0, 1, 2], [0, 1, 3]])  # first face collinear
    mesh = Mesh(V, F, boundary=np.ones(4, bool))
    assert mesh.has_degenerate()


def test_solver_does_not_create_degenerate_triangles():
    # Even under many iterations the safeguards keep the mesh non-degenerate.
    mesh, _ = make_example("saddle", resolution=28)
    res = solve(mesh, mode="gradient_descent", max_iters=300)
    assert not res.mesh.has_degenerate()
    assert all(m.n_degenerate == 0 for m in res.history)
