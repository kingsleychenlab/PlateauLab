# The Mathematics of PlateauLab

This document explains what PlateauLab computes, precisely which parts are
**exact** and which are **discrete approximations**, and why the algorithms are
mathematically valid.

## 1. The Plateau problem

Given a closed curve Γ in ℝ³, the **Plateau problem** asks for the surface of
least area whose boundary is Γ (think of the soap film that forms on a wire
loop). Such an area-minimising surface is a **minimal surface**.

PlateauLab solves a **discrete** version: it represents a candidate surface as a
triangle mesh whose boundary vertices lie on Γ, and it moves the *interior*
vertices to reduce the total triangle area. The boundary vertices are pinned, so
the discrete surface always spans Γ.

> **Honesty statement.** PlateauLab computes a *discrete approximation* of a
> minimal surface, not an exact analytic solution. The quality of the
> approximation depends on mesh resolution, initialisation, step size and
> boundary geometry.

## 2. What is computed *exactly*

### Triangle area

For a triangle with vertices `a, b, c`,

```
A = 0.5 * || (b - a) × (c - a) ||
```

where `×` is the vector cross product. This is exact (up to floating point). See
`solver/area.py`.

### Total mesh area (the energy)

```
E(V) = Σ_t  A_t
```

the sum over all triangles. This is the scalar energy every solver minimises.

### Area gradient

The gradient of one triangle's area with respect to its vertex `a` is derived in
`solver/gradients.py`:

```
∂A/∂a = 0.5 * (b - c) × n̂ ,     n̂ = unit normal of the triangle.
```

Geometrically the gradient at a vertex is perpendicular to the *opposite* edge,
with magnitude equal to half that edge's length. Summing per-triangle
contributions gives the exact gradient ∇E(V) of the total area. The unit test
`test_analytic_gradient_matches_finite_difference` confirms it agrees with a
central finite difference to ~1e-6.

## 3. What is *approximated discretely*

### Mean curvature

A smooth minimal surface has **mean curvature H = 0 everywhere** — it is a
critical point of area. On a triangle mesh the surface is piecewise flat, so
curvature is not defined pointwise; instead we use the standard *discrete*
mean-curvature vector at an interior vertex `i`:

```
H(i) · n(i) = 1 / (2 A_i) · Σ_j (cot α_ij + cot β_ij) (x_i − x_j)
```

where the sum runs over one-ring neighbours `j`, `α_ij, β_ij` are the two angles
opposite edge `(i,j)`, and `A_i` is the vertex's barycentric area. This is the
**cotangent Laplacian** applied to the vertex positions, normalised by vertex
area. See `solver/curvature.py`.

Because this is a discrete estimate, PlateauLab never claims "zero curvature".
It reports an **area-weighted RMS of |H| over interior vertices** and speaks of
*approximately near-zero mean curvature under the discrete mesh approximation*.

### The key identity linking area and curvature

The gradient of total area and the cotangent Laplacian are the same operator:

```
∇_i E(V) = Σ_j (cot α_ij + cot β_ij)/2 · (x_i − x_j) = (L x)_i
         = A_i · H(i) · n(i).
```

So "descend the area gradient" and "flow against mean curvature" are two views
of the *same* motion — which is exactly why PlateauLab offers both as solver
modes and they agree at convergence. `solver/gradients.py` computes ∇E directly
from cross products; `solver/curvature.py` computes it via cotangent weights;
the two can be cross-checked against each other.

## 4. Convergence

At a discrete minimal surface the interior area gradient vanishes, equivalently
the discrete mean-curvature vector is ~0 at every interior vertex. PlateauLab
stops when any of these hold:

- **max iterations** reached,
- **relative area change** `(A_prev − A)/A_prev` below tolerance,
- **max interior vertex displacement** below tolerance,
- **mean-curvature norm** below tolerance.

The reported status is always one of `converged`, `max_iterations`, or `failed`
— failures are surfaced, never hidden.

## 5. Why results depend on the setup

- **Mesh resolution.** A polygonal boundary inscribed in a circle has area
  slightly less than `πr²`; finer boundaries reduce this discretization error.
- **Initialisation.** We use a harmonic initial guess (each interior vertex =
  average of its neighbours). A poor initialisation can settle into a different
  local minimum.
- **Step size.** Too large a step can flip or degenerate triangles; the line
  search / damping guards against this but can slow convergence.
- **Boundary geometry.** Some boundaries (very non-planar, or the two-ring case
  with large separation) admit unstable or non-existent smooth minimisers; the
  discrete flow then pinches or collapses. PlateauLab warns when this happens.
