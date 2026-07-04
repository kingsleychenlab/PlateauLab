"""Default output location for exports (meshes, metrics, plots, screenshots).

Everything PlateauLab writes for the user lands under a single, predictable
folder on the Desktop unless the caller overrides it:

    ~/Desktop/PlateauLab_Exports/

The path is derived from ``Path.home()`` so it works for any user on any OS --
no username or machine path is ever hardcoded. The folder (and any requested
subfolder) is created automatically.
"""
from __future__ import annotations

from pathlib import Path

# Default base directory for all user-facing outputs.
DEFAULT_EXPORT_DIR = Path.home() / "Desktop" / "PlateauLab_Exports"


def export_dir(outdir: str | Path | None = None,
               subdir: str | Path | None = None) -> Path:
    """Return the directory to write into, creating it if needed.

    * ``outdir`` overrides the default base (``--outdir`` on the CLIs). ``~`` is
      expanded so ``--outdir ~/foo`` works.
    * ``subdir`` is an optional per-run subfolder (e.g. ``"saddle_lbfgsb"``) so
      each run's files stay grouped together.
    """
    base = Path(outdir).expanduser() if outdir else DEFAULT_EXPORT_DIR
    if subdir:
        base = base / subdir
    base.mkdir(parents=True, exist_ok=True)
    return base
