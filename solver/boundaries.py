"""Closed 3D boundary curves and the initial spanning meshes that fill them.

Two mesh topologies are supported:

* **disk topology** -- a single closed boundary loop bounding one triangulated
  disk (circle, square, twisted loop, saddle, random spline, ...). The disk is
  built once as a 2D template (boundary on the unit circle, interior points on
  concentric rings, Delaunay-triangulated), then the template's boundary loop is
  mapped onto the 3D curve and the interior vertices are given a smooth
  **harmonic initial guess** (each interior vertex = average of its neighbours,
  solved as one sparse linear system). Harmonic initialisation gives a
  non-self-intersecting starting surface so the optimizer has an easy descent.

* **annulus topology** -- two boundary loops (the classic two-parallel-rings /
  catenoid setup). A structured cylinder of intermediate rings connects them; the
  end rings are the fixed boundary, the intermediate rings are interior.

Nothing here claims to produce the *minimal* surface -- these are only sane
*initial* meshes. The solver in ``optimizers.py`` does the minimisation.

Parametric boundary shapes are inspired by the benchmark surfaces referenced in
MFEM's minimal-surface miniapp and LucioAntonioRosi/MinimalSurface (catenoid,
helicoid, saddle/Enneper-like); see docs/references.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay

from .mesh import Mesh


# --------------------------------------------------------------------------
# Metadata attached to each built-in example.
# --------------------------------------------------------------------------
@dataclass
class ExampleMeta:
    name: str
    description: str
    topology: str  # "disk" or "annulus"
    # Optional analytic reference area for validation (None when unknown).
    analytic_area: Optional[float] = None
    # Optional predicate describing the expected qualitative result.
    expected: str = ""


# --------------------------------------------------------------------------
# Disk template (2D) -- shared by all single-loop boundaries.
# --------------------------------------------------------------------------
def disk_template(n_boundary: int, n_rings: int):
    """Return ``(pts2d, faces, boundary_loop)`` for a triangulated unit disk.

    * ``pts2d``         : ``(n, 2)`` points, boundary first (indices
      ``0 .. n_boundary-1``) placed counter-clockwise on the unit circle.
    * ``faces``         : Delaunay triangulation of the convex disk.
    * ``boundary_loop`` : ordered indices of the boundary vertices.
    """
    ang = np.linspace(0.0, 2.0 * np.pi, n_boundary, endpoint=False)
    boundary = np.column_stack([np.cos(ang), np.sin(ang)])

    interior = [np.zeros((1, 2))]  # centre point
    for k in range(1, n_rings):
        rho = k / n_rings
        count = max(6, int(round(n_boundary * rho)))
        a = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
        # rotate every other ring to avoid radial spokes -> nicer triangles
        a = a + (0.5 * (2.0 * np.pi / count) if k % 2 else 0.0)
        interior.append(rho * np.column_stack([np.cos(a), np.sin(a)]))
    interior = np.vstack(interior)

    pts2d = np.vstack([boundary, interior])
    tri = Delaunay(pts2d)
    faces = tri.simplices.astype(int)

    # Drop any sliver triangles that Delaunay may place with ~zero area.
    a, b, c = pts2d[faces[:, 0]], pts2d[faces[:, 1]], pts2d[faces[:, 2]]
    twice_area = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                        - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    faces = faces[twice_area > 1e-12]

    boundary_loop = np.arange(n_boundary)
    return pts2d, faces, boundary_loop


def _vertex_adjacency(n: int, faces: np.ndarray):
    """Return a list of neighbour-sets from a face array (undirected edges)."""
    adj = [set() for _ in range(n)]
    for f in faces:
        for x, y in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            adj[x].add(y)
            adj[y].add(x)
    return adj


def harmonic_interior_init(
    vertices: np.ndarray, faces: np.ndarray, boundary_mask: np.ndarray
) -> np.ndarray:
    """Solve the uniform (graph-Laplacian) Laplace equation so each interior
    vertex is the average of its neighbours, with boundary vertices fixed.

    This produces a smooth, self-intersection-free spanning surface as an
    initial guess. It is *not* the minimal surface -- it is harmonic under the
    uniform weights, which is a good, cheap starting point for the optimizer.
    """
    V = np.array(vertices, dtype=float)
    n = V.shape[0]
    boundary_mask = np.asarray(boundary_mask, dtype=bool)
    interior = np.nonzero(~boundary_mask)[0]
    if interior.size == 0:
        return V

    adj = _vertex_adjacency(n, faces)
    idx_of = {int(v): k for k, v in enumerate(interior)}

    rows, cols, data = [], [], []
    rhs = np.zeros((interior.size, 3))
    for k, i in enumerate(interior):
        neigh = adj[i]
        deg = len(neigh)
        rows.append(k)
        cols.append(k)
        data.append(float(deg))
        for j in neigh:
            if boundary_mask[j]:
                rhs[k] += V[j]
            else:
                rows.append(k)
                cols.append(idx_of[j])
                data.append(-1.0)
    A = csr_matrix((data, (rows, cols)), shape=(interior.size, interior.size))
    sol = np.column_stack([spsolve(A, rhs[:, d]) for d in range(3)])
    V[interior] = sol
    return V


def build_disk_mesh(boundary_points: np.ndarray, n_rings: int = 6) -> Mesh:
    """Build a disk-topology :class:`Mesh` spanning a single 3D boundary loop."""
    boundary_points = np.asarray(boundary_points, dtype=float)
    n_b = boundary_points.shape[0]
    pts2d, faces, boundary_loop = disk_template(n_b, n_rings)

    n = pts2d.shape[0]
    V = np.zeros((n, 3))
    # Interior template coordinates serve as an in-plane starting layout.
    V[:, :2] = pts2d
    boundary_mask = np.zeros(n, dtype=bool)
    boundary_mask[boundary_loop] = True
    V[boundary_loop] = boundary_points

    V = harmonic_interior_init(V, faces, boundary_mask)
    return Mesh(V, faces, boundary_mask)


def build_annulus_mesh(
    ring_a: np.ndarray, ring_b: np.ndarray, n_layers: int = 6
) -> Mesh:
    """Build an annulus/cylinder :class:`Mesh` between two boundary rings.

    ``ring_a`` and ``ring_b`` are ``(m, 3)`` arrays whose ``k``-th points
    correspond. ``n_layers`` intermediate rings (linearly interpolated as the
    initial guess) connect them. End rings are fixed; the rest are interior.
    """
    ring_a = np.asarray(ring_a, dtype=float)
    ring_b = np.asarray(ring_b, dtype=float)
    m = ring_a.shape[0]
    n_ring = n_layers + 1  # number of rings including both ends

    ts = np.linspace(0.0, 1.0, n_ring)
    rings = [(1 - t) * ring_a + t * ring_b for t in ts]
    V = np.vstack(rings)

    def vid(layer, k):
        return layer * m + (k % m)

    faces = []
    for layer in range(n_ring - 1):
        for k in range(m):
            v00 = vid(layer, k)
            v01 = vid(layer, k + 1)
            v10 = vid(layer + 1, k)
            v11 = vid(layer + 1, k + 1)
            faces.append((v00, v01, v11))
            faces.append((v00, v11, v10))
    faces = np.array(faces, dtype=int)

    boundary_mask = np.zeros(V.shape[0], dtype=bool)
    boundary_mask[:m] = True                    # first ring
    boundary_mask[(n_ring - 1) * m:] = True      # last ring
    return Mesh(V, faces, boundary_mask)


# --------------------------------------------------------------------------
# Boundary curves.
# --------------------------------------------------------------------------
def circle_boundary(n: int, radius: float = 1.0) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([radius * np.cos(t), radius * np.sin(t), np.zeros(n)])


def square_boundary(n: int, side: float = 2.0) -> np.ndarray:
    """``n`` points spread evenly (by arc length) around a square perimeter in
    the ``z = 0`` plane, centred at the origin."""
    half = side / 2.0
    # corners CCW
    corners = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    per_edge = np.linspace(0.0, 1.0, n // 4 + 1)[:-1] if n >= 4 else np.array([0.0])
    pts = []
    for e in range(4):
        p0 = corners[e]
        p1 = corners[(e + 1) % 4]
        for s in per_edge:
            pts.append((1 - s) * p0 + s * p1)
    pts = np.array(pts)
    # Guard against off-by-one from integer division: trim/pad to n.
    if pts.shape[0] > n:
        pts = pts[:n]
    z = np.zeros((pts.shape[0], 1))
    return np.hstack([pts, z])


def twisted_loop_boundary(n: int, radius: float = 1.0, amp: float = 0.6,
                          twists: int = 2) -> np.ndarray:
    """A circle lifted by a sinusoid in z -- a gently twisted closed loop."""
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([
        radius * np.cos(t),
        radius * np.sin(t),
        amp * np.sin(twists * t),
    ])


def saddle_boundary(n: int, radius: float = 1.0, amp: float = 0.8) -> np.ndarray:
    """z = amp * cos(2t): a saddle-shaped boundary whose spanning surface is a
    saddle (qualitatively Enneper/monkey-saddle-like)."""
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([
        radius * np.cos(t),
        radius * np.sin(t),
        amp * np.cos(2.0 * t),
    ])


def helicoid_like_boundary(n: int, radius: float = 1.0, pitch: float = 0.5) -> np.ndarray:
    """A closed loop with helicoid-flavoured vertical structure. Qualitative
    only -- it is *not* the exact analytic helicoid boundary."""
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([
        radius * np.cos(t),
        radius * np.sin(t),
        pitch * np.sin(t) * np.cos(t) * 2.0,
    ])


def random_spline_boundary(n: int, radius: float = 1.0, seed: int = 0,
                           n_harmonics: int = 4, amp: float = 0.4) -> np.ndarray:
    """A random but smooth closed 3D loop built from a few Fourier harmonics.
    Deterministic given ``seed`` so validation is reproducible."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    r = radius * np.ones_like(t)
    z = np.zeros_like(t)
    for k in range(1, n_harmonics + 1):
        r += amp / k * (rng.standard_normal() * np.cos(k * t)
                        + rng.standard_normal() * np.sin(k * t))
        z += amp / k * (rng.standard_normal() * np.cos(k * t)
                        + rng.standard_normal() * np.sin(k * t))
    r = np.clip(r, 0.3 * radius, None)
    return np.column_stack([r * np.cos(t), r * np.sin(t), z])


def knot_like_boundary(n: int, radius: float = 1.0, amp: float = 0.5) -> np.ndarray:
    """A wavy, knot-flavoured closed loop. NOTE: this is an *unknotted* loop that
    merely looks knotty; a true knot cannot bound an embedded disk and is
    numerically unstable, so we do not attempt one. Qualitative only."""
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([
        radius * np.cos(t) + amp * np.cos(3 * t),
        radius * np.sin(t) - amp * np.sin(3 * t),
        amp * np.sin(3 * t),
    ])


# --------------------------------------------------------------------------
# Example registry: name -> (Mesh builder, metadata).
# --------------------------------------------------------------------------
def make_example(name: str, resolution: int = 48, **kwargs):
    """Return ``(Mesh, ExampleMeta)`` for a named built-in boundary example.

    ``resolution`` controls the number of boundary samples (and, for the disk,
    scales the interior ring count).
    """
    name = name.lower()
    n = int(resolution)
    n_rings = max(4, n // 8)

    if name == "circle":
        r = kwargs.get("radius", 1.0)
        mesh = build_disk_mesh(circle_boundary(n, r), n_rings)
        meta = ExampleMeta("circle", "Flat circular boundary of radius r.",
                           "disk", analytic_area=np.pi * r * r,
                           expected="flat disk, area -> pi r^2")
        return mesh, meta

    if name == "square":
        side = kwargs.get("side", 2.0)
        mesh = build_disk_mesh(square_boundary(n, side), n_rings)
        meta = ExampleMeta("square", "Planar square boundary of given side.",
                           "disk", analytic_area=side * side,
                           expected="flat square, area -> side^2")
        return mesh, meta

    if name in ("two_rings", "rings", "catenoid"):
        r = kwargs.get("radius", 1.0)
        sep = kwargs.get("separation", 1.0)
        ring_a = circle_boundary(n, r) + np.array([0, 0, -sep / 2])
        ring_b = circle_boundary(n, r) + np.array([0, 0, sep / 2])
        mesh = build_annulus_mesh(ring_a, ring_b, n_layers=max(4, n // 8))
        meta = ExampleMeta("two_rings",
                           "Two coaxial circles -> catenoid-like surface.",
                           "annulus", analytic_area=None,
                           expected="catenoid-like when separation is small")
        return mesh, meta

    if name in ("twisted", "twisted_loop"):
        mesh = build_disk_mesh(twisted_loop_boundary(n), n_rings)
        meta = ExampleMeta("twisted_loop", "Sinusoidally twisted circular loop.",
                           "disk", expected="qualitative twisted minimal surface")
        return mesh, meta

    if name in ("saddle", "saddle_like"):
        mesh = build_disk_mesh(saddle_boundary(n), n_rings)
        meta = ExampleMeta("saddle", "Saddle-shaped boundary (z = a cos 2t).",
                           "disk", expected="qualitative saddle minimal surface")
        return mesh, meta

    if name in ("helicoid", "helicoid_like"):
        mesh = build_disk_mesh(helicoid_like_boundary(n), n_rings)
        meta = ExampleMeta("helicoid_like",
                           "Helicoid-flavoured loop (qualitative only).",
                           "disk", expected="qualitative helicoid-like surface")
        return mesh, meta

    if name in ("random", "random_spline"):
        seed = kwargs.get("seed", 0)
        mesh = build_disk_mesh(random_spline_boundary(n, seed=seed), n_rings)
        meta = ExampleMeta("random_spline",
                           "Random smooth closed 3D spline (seeded).",
                           "disk", expected="qualitative minimal surface")
        return mesh, meta

    if name in ("knot", "knot_like"):
        mesh = build_disk_mesh(knot_like_boundary(n), n_rings)
        meta = ExampleMeta("knot_like",
                           "Knot-flavoured (but unknotted) loop -- may be rough.",
                           "disk", expected="qualitative only; can be unstable")
        return mesh, meta

    raise ValueError(f"unknown example '{name}'")


EXAMPLE_NAMES = [
    "circle", "square", "two_rings", "twisted_loop",
    "saddle", "helicoid_like", "random_spline", "knot_like",
]
