"""ncvista: a browser viewer for netCDF files and Zarr stores on a regular
latitude/longitude grid -- ERA5, CMIP, satellite products, OISST.

Standalone: `pip install ncvista`, then `vista FILE`. Installed beside gmpas,
it is also gmpas's lat/lon add-on: gmpas reaches `GenericViewer` through
gmpas._addons, so `gmpas view FILE` opens the same files.
"""

from __future__ import annotations

from .viewer import KIND_CAPS, KIND_LABELS, GenericViewer

__version__ = "0.12.0"

#: the gmpas add-on API this package was built for (gmpas._addons.API), used
#: only when gmpas is installed beside it
CORE_API = 1

__all__ = ["GenericViewer", "KIND_CAPS", "KIND_LABELS", "__version__"]
