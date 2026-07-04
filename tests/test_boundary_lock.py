"""Boundary vertices must be identical (bit for bit) before and after every
solver, and interior vertices must actually be free to move."""
import numpy as np
import pytest

from solver import make_example, solve

MODES = ["gradient_descent", "mean_curvature_flow", "lbfgsb"]


@pytest.mark.parametrize("mode", MODES)
def test_boundary_vertices_do_not_move(mode):
    mesh, _ = make_example("saddle", resolution=24)
    b_idx = mesh.boundary_indices
    before = mesh.vertices[b_idx].copy()
    res = solve(mesh, mode=mode, max_iters=50)
    after = res.mesh.vertices[b_idx]
    # Exact equality: the boundary is never written by the optimizer.
    assert np.array_equal(before, after)


@pytest.mark.parametrize("mode", MODES)
def test_interior_vertices_move(mode):
    # Start from a perturbed circle so there is genuine work to do.
    mesh, _ = make_example("circle", resolution=24)
    interior = mesh.interior_indices
    rng = np.random.default_rng(0)
    mesh.vertices[interior, 2] += 0.25 * rng.standard_normal(interior.size)
    before = mesh.vertices[interior].copy()
    res = solve(mesh, mode=mode, max_iters=200)
    moved = np.max(np.linalg.norm(res.mesh.vertices[interior] - before, axis=1))
    assert moved > 1e-6


def test_boundary_count_matches_example():
    mesh, _ = make_example("circle", resolution=32)
    # Exactly the 32 boundary samples are locked.
    assert mesh.boundary.sum() == 32
    assert mesh.interior_indices.size == mesh.n_vertices - 32
