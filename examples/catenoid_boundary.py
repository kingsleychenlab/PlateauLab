"""Two parallel rings -> catenoid-LIKE surface.

Two coaxial circles bound a surface that, for small enough separation, resembles
a catenoid (the classic minimal surface of revolution). We do NOT claim this is
the exact analytic catenoid -- our boundary sampling and cylinder
parameterization only approximate that setup. We report the area trend and warn
if the mesh collapses (which happens when the rings are pulled too far apart and
the stable catenoid ceases to exist).
"""
from _common import plot_before_after, run_and_report


def main():
    for sep in (1.0, 2.6):
        print(f"\n--- ring separation = {sep} ---")
        mesh0, res, meta = run_and_report(
            "two_rings", mode="mean_curvature_flow", resolution=48,
            max_iters=500, separation=sep, radius=1.0)
        if res.mesh.has_degenerate():
            print("  WARNING: degenerate triangles -> the catenoid likely "
                  "became unstable / the neck pinched. This is expected when "
                  "the separation exceeds the stable range (~1.33 * radius).")
    plot_before_after(mesh0, res, "Two rings -> catenoid-like",
                      save="catenoid_before_after.png")


if __name__ == "__main__":
    main()
