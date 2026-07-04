"""Discrete differential geometry: cotangent Laplacian and mean curvature.

Why this matters for minimal surfaces
--------------------------------------
A *smooth* minimal surface is a critical point of surface area. A classical
theorem of the calculus of variations says these critical points are exactly
the surfaces whose **mean curvature H is zero everywhere**. So "minimise area"
and "drive mean curvature to zero" are two views of the same problem.

On a triangle mesh we cannot have *exactly* zero curvature (the surface is
piecewise flat with all the curvature concentrated at vertices), so PlateauLab
only ever claims **approximately near-zero mean curvature under the discrete
mesh approximation**.

The discrete mean-curvature vector at an interior vertex i is

    H(i) * n(i) = 1/(2 * A_i) * sum_j (cot a_ij + cot b_ij) * (x_i - x_j)

where the sum is over the one-ring neighbours j of i, ``a_ij`` and ``b_ij`` are
the two angles opposite the edge (i, j) in the two triangles sharing it, and
``A_i`` is the vertex's (barycentric or Voronoi) area. The operator

    L_ij = -(cot a_ij + cot b_ij) / 2 ,   L_ii = -sum_{j} L_ij

is the **cotangent Laplacian**. It is the same operator that appears in the
gradient of total area (see ``gradients.py``), which is why area-descent and
mean-curvature flow are so closely related.

References (see docs/references.md): Pinkall & Polthier 1993; Meyer, Desbrun,
Schroeder & Barr 2003; libigl and Alec Jacobson's geometry-processing notes;
Deep-MI/LaPy for a Python Laplace-Beltrami implementation.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from .area import triangle_areas


def _cotangent(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Cotangent of the angle between edge vectors ``u`` and ``v`` (row-wise).

    cot(theta) = cos/sin = (u . v) / ||u x v||. The cross-product norm is used
    for the sine so the result is numerically stable for small angles and never
    divides by a raw ``sin`` that could be signed.
    """
    dot = np.einsum("ij,ij->i", u, v)
    cross = np.linalg.norm(np.cross(u, v), axis=1)
    cross = np.where(cross > 1e-15, cross, 1e-15)
    return dot / cross


def cotangent_laplacian(V: np.ndarray, F: np.ndarray) -> csr_matrix:
    """Sparse cotangent Laplacian ``L`` (n x n), with the sign convention

        (L x)_i = sum_j w_ij (x_i - x_j),   w_ij = (cot a_ij + cot b_ij) / 2.

    With this convention ``L`` is positive semi-definite and ``L @ V`` yields
    the *area-gradient* flow direction (also 2 * A_i * H_i * n_i). Rows sum to
    zero. Contributions from both triangles adjacent to an edge accumulate.
    """
    V = np.asarray(V, dtype=float)
    F = np.asarray(F, dtype=int)
    n = V.shape[0]

    i0, i1, i2 = F[:, 0], F[:, 1], F[:, 2]
    v0, v1, v2 = V[i0], V[i1], V[i2]

    # For each corner, the cotangent of the angle at that corner is the weight
    # of the *opposite* edge.
    cot0 = _cotangent(v1 - v0, v2 - v0)  # weight for edge (i1, i2)
    cot1 = _cotangent(v2 - v1, v0 - v1)  # weight for edge (i2, i0)
    cot2 = _cotangent(v0 - v2, v1 - v2)  # weight for edge (i0, i1)

    # Off-diagonal entries L_ij = -w_ij (each edge collects cot/2 from up to two
    # triangles). We add symmetric pairs.
    rows = np.concatenate([i1, i2, i2, i0, i0, i1])
    cols = np.concatenate([i2, i1, i0, i2, i1, i0])
    half = 0.5 * np.concatenate([cot0, cot0, cot1, cot1, cot2, cot2])
    off = csr_matrix((-half, (rows, cols)), shape=(n, n))

    # Diagonal makes every row sum to zero (L = D - W).
    diag = np.asarray(-off.sum(axis=1)).ravel()
    L = off + csr_matrix((diag, (np.arange(n), np.arange(n))), shape=(n, n))
    return L.tocsr()


def barycentric_vertex_areas(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Lumped ("barycentric") vertex areas: one third of each incident face
    area. Shape ``(n,)``. This is the diagonal lumped mass matrix used to turn
    the Laplacian into a mean-curvature operator. It is robust for obtuse
    triangles where the true Voronoi area would be negative."""
    V = np.asarray(V, dtype=float)
    F = np.asarray(F, dtype=int)
    fa = triangle_areas(V, F)
    areas = np.zeros(V.shape[0])
    for k in range(3):
        np.add.at(areas, F[:, k], fa / 3.0)
    return areas


def mean_curvature_vector(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Discrete mean-curvature vector ``H * n`` per vertex, shape ``(n, 3)``.

        H(i) n(i) = (L x)_i / A_i

    where ``A_i`` is the barycentric vertex area. Boundary vertices are included
    but their values are not meaningful (the one-ring is open); callers should
    restrict curvature metrics to interior vertices.
    """
    L = cotangent_laplacian(V, F)
    Lx = L @ V
    A = barycentric_vertex_areas(V, F)
    A = np.where(A > 1e-15, A, 1e-15)
    return Lx / A[:, None]


def mean_curvature_magnitude(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Per-vertex mean-curvature magnitude ``|H|`` = half the norm of the
    mean-curvature vector. Shape ``(n,)``."""
    return 0.5 * np.linalg.norm(mean_curvature_vector(V, F), axis=1)
