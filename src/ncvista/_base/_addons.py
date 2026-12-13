"""The add-ons ncvista's own viewer can take, and how it reaches them.

ncvista's copy of gmpas's add-on hook (gmpas._addons), cut to what ncvista
itself offers: the chat panel (ncchat, private), in the page's add-on slot
(viewer.PAGE_ADDONS). The lat/lon support is ncvista itself, so it is no
add-on here. A missing add-on is a message, not a traceback.
"""

from __future__ import annotations

import importlib
import importlib.util

#: add-on -> (its package, its name on PyPI or None for a private one, what
#: it is for). A private add-on is never named with an install line: its name
#: is free on PyPI, and ncvista must not send anyone to whoever registers it.
ADDONS = {
    "chat": ("ncchat", None, "the chat panel and its routes"),
}

#: The add-on API this viewer offers: the page's add-on slots and routes
#: (viewer.PAGE_ADDONS, _dressed, the `page` module contract). An add-on
#: states the one it was built for as `CORE_API`.
API = 1


def install_line(addon: str) -> str:
    """The command that installs an add-on from PyPI, or "" for a private one."""
    released = ADDONS[addon][1]
    return f"pip install {released}" if released else ""


class MissingAddon(ModuleNotFoundError):
    """An add-on that is not installed; the message says so."""


def hint(addon: str) -> str:
    package, _, what = ADDONS[addon]
    if not install_line(addon):
        return f"{what} are a private add-on ({package}), not part of ncvista"
    return f"{what} need the {package} add-on: {install_line(addon)}"


def have(addon: str) -> bool:
    """Whether an add-on is installed, without importing it."""
    try:
        return importlib.util.find_spec(ADDONS[addon][0]) is not None
    except (ImportError, ValueError):
        return False


def require(addon: str, module: str = ""):
    """The add-on's package (or `module` inside it), or MissingAddon."""
    package = ADDONS[addon][0]
    name = f"{package}.{module}" if module else package
    try:
        top = importlib.import_module(package)
        built_for = getattr(top, "CORE_API", API)
        if built_for != API:
            raise MissingAddon(f"{package} was built for add-on API {built_for}, and "
                               f"this ncvista offers {API}: update the add-on",
                               name=package)
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if isinstance(exc, MissingAddon):
            raise
        if exc.name and (exc.name == package or exc.name.startswith(package + ".")):
            raise MissingAddon(hint(addon), name=package) from None
        raise


def missing(exc: BaseException) -> str:
    """The message for the add-on an ImportError is about, or ""."""
    if isinstance(exc, MissingAddon):
        return str(exc)
    name = getattr(exc, "name", None) or ""
    for addon, (package, _, _) in ADDONS.items():
        if name == package or name.startswith(package + "."):
            return hint(addon)
    return ""
