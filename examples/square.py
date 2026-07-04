"""Square boundary -> flat square-like surface.

Expected minimal surface for a planar square boundary is the flat square of area
side^2. We confirm the relaxed area approaches side^2 and stays planar.
"""
from _common import plot_before_after, run_and_report


def main():
    mesh0, res, meta = run_and_report("square", mode="gradient_descent",
                                      resolution=48, max_iters=500, side=2.0)
    plot_before_after(mesh0, res, "Square -> flat square",
                      save="square_before_after.png")


if __name__ == "__main__":
    main()
