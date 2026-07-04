"""Area primitives: exact triangle area and total area of a known mesh."""
import numpy as np

from solver.area import total_area, triangle_area, triangle_areas
from solver.gradients import (
    area_gradient_analytic,
    area_gradient_finite_difference,
)


def test_right_triangle_area():
    # Legs 3 and 4 -> area 6 exactly.
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([3.0, 0.0, 0.0])
    c = np.array([0.0, 4.0, 0.0])
    assert triangle_area(a, b, c) == 6.0


def test_unit_triangle_area():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])
    assert np.isclose(triangle_area(a, b, c), 0.5)


def test_square_split_into_two_triangles():
    # Unit square in z=0 split along the diagonal -> total area 1.
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    F = np.array([[0, 1, 2], [0, 2, 3]])
    assert np.isclose(total_area(V, F), 1.0)
    # A 2x3 rectangle -> area 6.
    V2 = np.array([[0, 0, 0], [2, 0, 0], [2, 3, 0], [0, 3, 0]], dtype=float)
    assert np.isclose(total_area(V2, F), 6.0)


def test_area_independent_of_orientation():
    # Reversing winding must not change (unsigned) area.
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    F = np.array([[0, 1, 2]])
    Frev = np.array([[0, 2, 1]])
    assert np.isclose(total_area(V, F), total_area(V, Frev))


def test_analytic_gradient_matches_finite_difference():
    # A non-planar tent so the gradient is non-trivial.
    V = np.array([
        [0, 0, 0], [1, 0, 0], [2, 0, 0],
        [0, 1, 0], [1, 1, 0.5], [2, 1, 0],
    ], dtype=float)
    F = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]])
    ga = area_gradient_analytic(V, F)
    gf = area_gradient_finite_difference(V, F, eps=1e-6)
    assert np.max(np.abs(ga - gf)) < 1e-6
