"""Accepted optimization steps must not increase area, and on a genuinely
non-minimal start the solvers must decrease it."""
import numpy as np
import pytest

from solver import make_example, solve


def _perturbed_circle(resolution=28, amp=0.3, seed=0):
    mesh, _ = make_example("circle", resolution=resolution)
    interior = mesh.interior_indices
    rng = np.random.default_rng(seed)
    mesh.vertices[interior, 2] += amp * rng.standard_normal(interior.size)
    return mesh


@pytest.mark.parametrize("mode", ["gradient_descent", "lbfgsb"])
def test_area_decreases_on_perturbed_circle(mode):
    mesh = _perturbed_circle()
    res = solve(mesh, mode=mode, max_iters=500)
    # A bumpy disk must relax back toward the flat (smaller-area) disk.
    assert res.final_area < res.initial_area
    assert res.relative_area_decrease > 0.1


def test_gradient_descent_never_increases_area_on_accepted_steps():
    mesh = _perturbed_circle(amp=0.4, seed=3)
    res = solve(mesh, mode="gradient_descent", max_iters=500)
    areas = [m.area for m in res.history if m.accepted]
    # Every accepted step's area <= previous accepted area (monotone descent).
    for prev, nxt in zip(areas, areas[1:]):
        assert nxt <= prev + 1e-9


def test_mean_curvature_flow_reduces_curvature():
    mesh = _perturbed_circle(amp=0.3, seed=7)
    start_curv = solve(mesh.copy(), mode="gradient_descent",
                       max_iters=1).history[0].curvature_norm
    res = solve(mesh, mode="mean_curvature_flow", max_iters=400)
    assert res.history[-1].curvature_norm < start_curv


def test_flat_disk_is_already_minimal():
    # Unperturbed circle is (near) minimal; solver should barely move it.
    mesh, _ = make_example("circle", resolution=32)
    res = solve(mesh, mode="gradient_descent", max_iters=200)
    assert res.relative_area_decrease < 1e-4
    assert res.converged
