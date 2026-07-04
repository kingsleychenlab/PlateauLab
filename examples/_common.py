"""Shared helpers for the example scripts.

Adds the repo root to ``sys.path`` (so ``import solver`` works when running a
script directly) and offers a before/after matplotlib visualisation. matplotlib
is optional -- if it is not installed the examples still run and print metrics.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from solver import export_dir, make_example, solve  # noqa: E402


def run_and_report(name, mode="gradient_descent", resolution=40, max_iters=500,
                   print_every=25, **kwargs):
    """Build an example, solve it, print per-iteration area, return (mesh0, res)."""
    mesh, meta = make_example(name, resolution=resolution, **kwargs)
    mesh0 = mesh.copy()
    print(f"=== {meta.name} ===")
    print(f"  {meta.description}")
    print(f"  expected: {meta.expected}")
    print(f"  vertices={mesh.n_vertices} faces={mesh.n_faces} "
          f"boundary={int(mesh.boundary.sum())}")

    def cb(m):
        if m.iteration % print_every == 0 or m.iteration == 1:
            print(f"    iter {m.iteration:4d}  area={m.area:.6f} "
                  f"relΔ={m.rel_area_change:+.2e} maxDisp={m.max_displacement:.2e} "
                  f"|H|={m.curvature_norm:.2e} q={m.quality_score:.3f}")

    res = solve(mesh, mode=mode, max_iters=max_iters, callback=cb)
    print(f"  status={res.status} ({res.reason})")
    print(f"  initial area={res.initial_area:.6f} final area={res.final_area:.6f} "
          f"decrease={res.relative_area_decrease * 100:.3f}%")
    if meta.analytic_area is not None:
        err = abs(res.final_area - meta.analytic_area) / meta.analytic_area
        print(f"  analytic area={meta.analytic_area:.6f} rel.error={err * 100:.3f}%")
    return mesh0, res, meta


def plot_before_after(mesh0, res, title, save=None, outdir=None):
    """Side-by-side 3D wireframe of initial vs relaxed mesh. No-op if matplotlib
    is unavailable.

    ``save`` may be a bare filename -- it is then placed under the default export
    folder (``~/Desktop/PlateauLab_Exports/``, or ``outdir`` if given). An
    absolute path is written as-is.
    """
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    except Exception as exc:  # pragma: no cover
        print(f"  [viz skipped: matplotlib unavailable: {exc}]")
        return

    fig = plt.figure(figsize=(11, 5))
    for ax_i, (m, label) in enumerate([(mesh0, "initial"),
                                       (res.mesh, "relaxed")]):
        ax = fig.add_subplot(1, 2, ax_i + 1, projection="3d")
        tris = m.vertices[m.faces]
        coll = Poly3DCollection(tris, alpha=0.6, edgecolor=(0.2, 0.2, 0.2, 0.4))
        coll.set_facecolor((0.4, 0.6, 0.9, 0.6))
        ax.add_collection3d(coll)
        # boundary loop in a distinct colour
        b = m.vertices[m.boundary]
        ax.scatter(b[:, 0], b[:, 1], b[:, 2], color="crimson", s=8)
        lim = [m.vertices.min(), m.vertices.max()]
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_zlim(lim)
        ax.set_title(f"{label} (area={m.total_area():.4f})")
    fig.suptitle(title)
    fig.tight_layout()
    if save:
        path = Path(save)
        if not path.is_absolute():
            path = export_dir(outdir) / path.name
        fig.savefig(str(path), dpi=120)
        print(f"  figure saved to {path}")
    else:  # pragma: no cover
        plt.show()
