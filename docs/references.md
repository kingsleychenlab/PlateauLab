# References & Attribution

PlateauLab was written from scratch. No source code was copied from the
repositories below; they were used as **mathematical and conceptual references**
for standard, well-known results in discrete differential geometry (the
cotangent Laplacian, discrete mean curvature, area gradients, mean-curvature
flow) and for benchmark minimal-surface examples. Where an idea maps to a
specific reference, it is cited in the relevant source file's docstring.

If any snippet is ever incorporated, its license and attribution will be added
here explicitly before use.

## Reference repositories

| Repo | What we referenced it for |
|------|---------------------------|
| [mybeli/Minimal-surfaces](https://github.com/mybeli/Minimal-surfaces) | Triangle-mesh area computation and area-gradient descent framing. |
| [LucioAntonioRosi/MinimalSurface](https://github.com/LucioAntonioRosi/MinimalSurface) | Parametric boundary examples and minimal-surface generation from boundaries. |
| [libigl/libigl](https://github.com/libigl/libigl) | Reference for the cotangent Laplacian, curvature, smoothing and mesh operations (used as a spec, not a dependency). |
| [Deep-MI/LaPy](https://github.com/Deep-MI/LaPy) | Python-friendly reference for Laplace–Beltrami operators and curvature flow. |
| [MFEM `minimal-surface.cpp`](https://github.com/mfem/mfem/blob/master/miniapps/meshing/minimal-surface.cpp) | Mathematical reference for benchmark surfaces (catenoid, helicoid, Scherk, Enneper, Costa). |
| [alecjacobson/geometry-processing-curvature](https://github.com/alecjacobson/geometry-processing-curvature) | Discrete mean curvature, cotangent/mass matrices, curvature visualisation. |
| [alecjacobson/geometry-processing-smoothing](https://github.com/alecjacobson/geometry-processing-smoothing) | Laplacian smoothing and energy-minimisation ideas. |
| [alecjacobson/geometry-processing-parameterization](https://github.com/alecjacobson/geometry-processing-parameterization) | Building disk-like initial meshes / parameterization. |

## Primary literature (standard results used)

- U. Pinkall and K. Polthier, *Computing Discrete Minimal Surfaces and Their
  Conjugates*, Experimental Mathematics, 1993. — the cotangent formula for the
  area gradient and discrete minimal surfaces.
- M. Meyer, M. Desbrun, P. Schröder, A. Barr, *Discrete Differential-Geometry
  Operators for Triangulated 2-Manifolds*, 2003. — discrete mean-curvature
  vector and Voronoi/barycentric mass.
- M. Desbrun, M. Meyer, P. Schröder, A. Barr, *Implicit Fairing of Irregular
  Meshes using Diffusion and Curvature Flow*, SIGGRAPH 1999. — mean-curvature
  flow.

## Libraries used as dependencies

- **NumPy**, **SciPy** — linear algebra, sparse solves, L-BFGS-B.
- **matplotlib** — optional before/after visualisation in the Python examples.
- **trimesh**, **meshio** — optional; only for interoperability. PlateauLab's
  own OBJ writer has no third-party dependency.
