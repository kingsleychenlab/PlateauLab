"""Gradient of total mesh area with respect to vertex positions.

Analytic gradient (derivation)
------------------------------
For one triangle with vertices ``a, b, c`` let ``u = b - a``, ``v = c - a``,
``n = u x v`` and unit normal ``n_hat = n / ||n||``. The area is
``A = 0.5 ||n||`` and

    dA/da = 0.5 * n_hat . dn/da .

Because ``dn/da_k = e_k x (b - c)`` one gets the compact result

    grad_a A = 0.5 * (b - c) x n_hat
    grad_b A = 0.5 * (c - a) x n_hat
    grad_c A = 0.5 * (a - b) x n_hat .

Geometrically each vertex gradient points in the triangle's plane, perpendicular
to the *opposite* edge, with magnitude equal to half that edge's length -- i.e.
moving a vertex perpendicular to the opposite edge changes area fastest. Summing
these per-face contributions over all triangles gives the gradient of the total
area energy. (This equals ``L @ V`` with the cotangent Laplacian of
``curvature.py`` -- see docs/math.md -- but the direct cross-product form here
is used so the two derivations can be cross-checked against each other.)

The finite-difference gradient is provided purely as an independent oracle for
the unit tests; the analytic gradient is what the optimizers use.
"""

from __future__ import annotations

import numpy as np

from .area import face_normals, total_area


def area_gradient_analytic(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Exact gradient of total area, shape ``(n, 3)``.

    Boundary handling is *not* done here -- callers zero out boundary rows -- so
    this function has a single, testable responsibility.
    """
    V = np.asarray(V, dtype=float)
    F = np.asarray(F, dtype=int)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n_hat = face_normals(V, F, normalize=True)

    ga = 0.5 * np.cross(b - c, n_hat)
    gb = 0.5 * np.cross(c - a, n_hat)
    gc = 0.5 * np.cross(a - b, n_hat)

    grad = np.zeros_like(V)
    np.add.at(grad, F[:, 0], ga)
    np.add.at(grad, F[:, 1], gb)
    np.add.at(grad, F[:, 2], gc)
    return grad


def area_gradient_finite_difference(
    V: np.ndarray, F: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    """Central-difference gradient of total area. O(n) area evaluations, so this
    is for validation only, not production use."""
    V = np.asarray(V, dtype=float)
    grad = np.zeros_like(V)
    for i in range(V.shape[0]):
        for d in range(3):
            Vp = V.copy()
            Vm = V.copy()
            Vp[i, d] += eps
            Vm[i, d] -= eps
            grad[i, d] = (total_area(Vp, F) - total_area(Vm, F)) / (2.0 * eps)
    return grad


def interior_area_gradient(
    V: np.ndarray, F: np.ndarray, boundary: np.ndarray
) -> np.ndarray:
    """Analytic area gradient with boundary rows zeroed -- the descent direction
    the optimizers actually follow. ``boundary`` is a bool mask."""
    grad = area_gradient_analytic(V, F)
    grad[np.asarray(boundary, dtype=bool)] = 0.0
    return grad
