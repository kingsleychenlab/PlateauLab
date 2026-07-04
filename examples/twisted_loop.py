"""Twisted loop -> qualitative twisted minimal surface.

A circle lifted by a sinusoid in z. There is no simple closed-form area here, so
this is a qualitative demo: we show the area decreasing and the mean-curvature
norm shrinking as the interior relaxes.
"""
from _common import plot_before_after, run_and_report


def main():
    mesh0, res, meta = run_and_report("twisted_loop", mode="mean_curvature_flow",
                                      resolution=48, max_iters=500)
    plot_before_after(mesh0, res, "Twisted loop (qualitative)",
                      save="twisted_before_after.png")


if __name__ == "__main__":
    main()
