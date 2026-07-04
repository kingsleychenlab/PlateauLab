"""The :class:`Mesh` container and mesh-quality diagnostics.

A :class:`Mesh` bundles

* ``vertices`` : ``(n, 3)`` float array of vertex positions,
* ``faces``    : ``(m, 3)`` int array of triangle vertex indices,
* ``boundary`` : ``(n,)`` bool mask; ``True`` for vertices that are pinned.

The boundary mask is the mechanism that enforces the Plateau problem's
constraint: boundary vertices never move, only interior vertices are optimised.
Every optimizer zeroes out motion on ``boundary_indices`` and asserts, via
tests, that those coordinates are byte-for-byte unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import area as _area


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    boundary: np.ndarray = field(default=None)

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=float).reshape(-1, 3)
        self.faces = np.asarray(self.faces, dtype=int).reshape(-1, 3)
        if self.boundary is None:
            self.boundary = np.zeros(self.n_vertices, dtype=bool)
        else:
            self.boundary = np.asarray(self.boundary, dtype=bool).reshape(-1)
        if self.boundary.shape[0] != self.n_vertices:
            raise ValueError("boundary mask length must equal number of vertices")

    # -- basic sizes -----------------------------------------------------
    @property
    def n_vertices(self) -> int:
        return self.vertices.shape[0]

    @property
    def n_faces(self) -> int:
        return self.faces.shape[0]

    @property
    def interior_indices(self) -> np.ndarray:
        return np.nonzero(~self.boundary)[0]

    @property
    def boundary_indices(self) -> np.ndarray:
        return np.nonzero(self.boundary)[0]

    # -- geometry --------------------------------------------------------
    def triangle_areas(self) -> np.ndarray:
        return _area.triangle_areas(self.vertices, self.faces)

    def total_area(self) -> float:
        return _area.total_area(self.vertices, self.faces)

    def copy(self) -> "Mesh":
        return Mesh(self.vertices.copy(), self.faces.copy(), self.boundary.copy())

    # -- quality diagnostics --------------------------------------------
    def degenerate_face_mask(self, eps: float = 1e-12) -> np.ndarray:
        return _area.degenerate_face_mask(self.vertices, self.faces, eps)

    def triangle_quality(self) -> np.ndarray:
        """Per-face quality in ``[0, 1]``, 1 = equilateral, ->0 = a sliver.

        Uses the normalised ratio ``q = 4*sqrt(3)*A / (l0^2 + l1^2 + l2^2)``
        where ``A`` is the area and ``l*`` the edge lengths. This is the
        standard "aspect-ratio" triangle quality and flags both needle and cap
        triangles that hurt the discrete curvature estimate.
        """
        V, F = self.vertices, self.faces
        e0 = V[F[:, 1]] - V[F[:, 2]]
        e1 = V[F[:, 2]] - V[F[:, 0]]
        e2 = V[F[:, 0]] - V[F[:, 1]]
        l2 = (
            np.einsum("ij,ij->i", e0, e0)
            + np.einsum("ij,ij->i", e1, e1)
            + np.einsum("ij,ij->i", e2, e2)
        )
        A = self.triangle_areas()
        l2 = np.where(l2 > 1e-15, l2, 1e-15)
        q = 4.0 * np.sqrt(3.0) * A / l2
        return np.clip(q, 0.0, 1.0)

    def quality_score(self) -> float:
        """Single scalar mesh-quality score = mean triangle quality."""
        return float(np.mean(self.triangle_quality()))

    def has_degenerate(self, eps: float = 1e-12) -> bool:
        return bool(np.any(self.degenerate_face_mask(eps)))
