"""Random closed 3D spline -> qualitative minimal surface.

A smooth random loop built from a few Fourier harmonics (seeded for
reproducibility). Purely qualitative: shows the solver handling an arbitrary
boundary and driving area / curvature down without blowing up.
"""
from _common import plot_before_after, run_and_report


def main():
    mesh0, res, meta = run_and_report("random_spline", mode="gradient_descent",
                                      resolution=48, max_iters=600, seed=3)
    plot_before_after(mesh0, res, "Random 3D spline (qualitative)",
                      save="random_spline_before_after.png")


if __name__ == "__main__":
    main()
