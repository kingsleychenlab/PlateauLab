"""PlateauLab solver package.

An interactive numerical solver that approximates **minimal surfaces** spanning
arbitrary closed 3D boundary curves using triangle-mesh optimisation, area
minimisation and discrete differential geometry.

Important honesty note: PlateauLab computes a **discrete approximation** of a
minimal surface, not an exact analytic solution. What is computed *exactly* is
each triangle's area (via a vector cross product) and the total mesh area (their
sum). Everything else -- the "minimal" surface, the mean curvature, the
convergence -- is a discrete approximation whose accuracy depends on mesh
resolution, initialisation, step size and boundary geometry.
"""

from .area import total_area, triangle_area, triangle_areas
from .boundaries import EXAMPLE_NAMES, make_example
from .curvature import (
    cotangent_laplacian,
    mean_curvature_magnitude,
    mean_curvature_vector,
)
from .export import write_metrics_csv, write_obj
from .gradients import area_gradient_analytic, area_gradient_finite_difference
from .mesh import Mesh
from .optimizers import SOLVERS, SolveResult, solve
from .paths import DEFAULT_EXPORT_DIR, export_dir
from .validation import validate_all, validate_example

__all__ = [
    "Mesh", "make_example", "EXAMPLE_NAMES",
    "triangle_area", "triangle_areas", "total_area",
    "area_gradient_analytic", "area_gradient_finite_difference",
    "cotangent_laplacian", "mean_curvature_vector", "mean_curvature_magnitude",
    "solve", "SOLVERS", "SolveResult",
    "write_obj", "write_metrics_csv",
    "export_dir", "DEFAULT_EXPORT_DIR",
    "validate_example", "validate_all",
]

__version__ = "0.1.0"
