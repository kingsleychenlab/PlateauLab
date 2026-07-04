"""Exact triangle-mesh area primitives.

Everything downstream (energy, gradients, curvature, validation) is built on the
functions in this module, so they are kept deliberately small, dependency-light
and *exact* in the sense that they implement the closed-form geometric formulas
with no approximation beyond floating-point arithmetic.

The area of a triangle with vertices ``a``, ``b``, ``c`` is

    A = 0.5 * || (b - a) x (c - a) ||

where ``x`` is the vector cross product. The total area of a mesh is simply the
sum of its triangle areas. This is the quantity PlateauLab minimises.
"""

from __future__ import annotations

import numpy as np


def triangle_area(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Exact area of a single triangle via the cross-product formula.

    ``a``, ``b``, ``c`` are length-3 vectors. Returns a non-negative scalar.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)
    return 0.5 * float(np.linalg.norm(np.cross(b - a, c - a)))


def face_cross_products(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Return the raw cross products ``(b - a) x (c - a)`` for every face.

    The returned array has shape ``(num_faces, 3)``. Its per-row norm equals
    twice the triangle area, and its direction is the (unnormalised) face
    normal following the vertex winding order.
    """
    V = np.asarray(V, dtype=float)
    F = np.asarray(F, dtype=int)
    a = V[F[:, 0]]
    b = V[F[:, 1]]
    c = V[F[:, 2]]
    return np.cross(b - a, c - a)


def triangle_areas(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Vectorised areas for all faces. Shape ``(num_faces,)``."""
    return 0.5 * np.linalg.norm(face_cross_products(V, F), axis=1)


def total_area(V: np.ndarray, F: np.ndarray) -> float:
    """Total mesh area = sum of triangle areas (the energy we minimise)."""
    return float(np.sum(triangle_areas(V, F)))


def face_normals(V: np.ndarray, F: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Face normals. When ``normalize`` is True, degenerate faces get a zero
    normal instead of a division-by-zero NaN."""
    n = face_cross_products(V, F)
    if not normalize:
        return n
    lengths = np.linalg.norm(n, axis=1, keepdims=True)
    safe = np.where(lengths > 0.0, lengths, 1.0)
    unit = n / safe
    unit[lengths[:, 0] == 0.0] = 0.0
    return unit


def degenerate_face_mask(V: np.ndarray, F: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Boolean mask marking triangles whose area is below ``eps``.

    Near-zero-area triangles are "degenerate": their normal is undefined and
    cotangent weights blow up, so callers use this to detect trouble.
    """
    return triangle_areas(V, F) < eps
