"""Circle boundary -> flat disk.

Expected minimal surface: a flat disk of area pi*r^2. We relax a (harmonic-init)
disk and confirm the final area matches pi*r^2 up to boundary discretization and
that the interior stays planar.
"""
from _common import plot_before_after, run_and_report


def main():
    mesh0, res, meta = run_and_report("circle", mode="gradient_descent",
                                      resolution=48, max_iters=500, radius=1.0)
    plot_before_after(mesh0, res, "Circle -> flat disk",
                      save="circle_before_after.png")


if __name__ == "__main__":
    main()
