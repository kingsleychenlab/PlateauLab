"""L-BFGS-B objective decrease and known-surface (circle/square/rings) checks."""
import numpy as np
import pytest

from solver import make_example, solve
from solver.validation import planarity_residual, validate_example


def test_lbfgsb_objective_decreases_on_simple_boundary():
    scipy_opt = pytest.importorskip("scipy.optimize")
    mesh, _ = make_example("circle", resolution=24)
    interior = mesh.interior_indices
    rng = np.random.default_rng(2)
    mesh.vertices[interior, 2] += 0.3 * rng.standard_normal(interior.size)
    res = solve(mesh, mode="lbfgsb", max_iters=300)
    assert res.final_area < res.initial_area


def test_circle_relaxes_to_flat_disk():
    report = validate_example("circle", resolution=40, max_iters=400)
    # Final area close to pi r^2 (discretization error only) and nearly planar.
    assert report.relative_area_error < 0.05
    assert report.planarity < 1e-3
    assert report.passed


def test_square_relaxes_to_planar_square():
    report = validate_example("square", resolution=40, max_iters=400)
    assert report.relative_area_error < 0.05
    assert report.planarity < 1e-3
    assert report.passed


def test_two_rings_area_shrinks_without_collapse():
    report = validate_example("two_rings", resolution=36, max_iters=400,
                              separation=1.0)
    # Catenoid-LIKE: we only assert area shrank and the mesh did not collapse.
    assert report.relative_area_decrease > 0.0
    assert report.passed
    assert not np.isnan(report.curvature_norm)


def test_planarity_residual_zero_for_flat_mesh():
    mesh, _ = make_example("circle", resolution=20)
    # Untouched harmonic init of a planar circle is already flat.
    assert planarity_residual(mesh) < 1e-9
