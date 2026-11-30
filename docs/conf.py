"""Sphinx configuration for G-code Emulator documentation."""

import logging
import os
import sys

# Add project root so autoapi can find the package
sys.path.insert(0, os.path.abspath(".."))

# Single-source the version from the installed distribution, matching
# gcode_emulator.__version__. CI installs the project before building docs.
try:
    from importlib.metadata import version as _dist_version

    _release = _dist_version("gcode-emulator")
except Exception:  # pragma: no cover - docs built from an uninstalled tree
    _release = "0.0.0"

# -- Project information -------------------------------------------------------
project = "G-code Emulator"
copyright = "2025-2026, Nick Garfield, Britt Helten"
author = "Nick Garfield, Britt Helten"
release = _release
version = ".".join(_release.split(".")[:2])

# -- General configuration -----------------------------------------------------
extensions = [
    "myst_parser",
    "autoapi.extension",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
]

# -- MyST (Markdown) -----------------------------------------------------------
myst_enable_extensions = ["colon_fence", "deflist"]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
# Generate anchors for h1-h3 so cross-document links to headings resolve.
myst_heading_anchors = 3

# -- AutoAPI -------------------------------------------------------------------
autoapi_dirs = ["../gcode_emulator"]
autoapi_type = "python"
autoapi_options = [
    "members",
    "undoc-members",
    "show-inheritance",
    "show-module-summary",
]
autoapi_python_class_content = "both"  # include both class and __init__ docstrings
autoapi_member_order = "groupwise"
suppress_warnings = [
    "autoapi.python_import_resolution",
    "ref.python",  # dataclass fields + Attributes: sections / property getter+setter pairs produce duplicates
]

# -- Napoleon (Google-style docstrings) ----------------------------------------
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = False
napoleon_use_admonition_for_examples = True
napoleon_use_admonition_for_notes = True

# -- Intersphinx ---------------------------------------------------------------
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
}

# -- HTML output ---------------------------------------------------------------
html_theme = "furo"
html_title = "G-code Emulator"
# NOTE: Logos are served from assets/branding, the one copy the README also
# links to. docs/_static is gitignored, so it cannot hold them.
html_static_path = ["../assets/branding"]
html_favicon = "../assets/branding/avatar-gitlab-192.png"
html_theme_options = {
    "light_logo": "logo-light.svg",
    "dark_logo": "logo-dark.svg",
}

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]


def setup(_):
    # Typeless docutils/autoapi warnings that suppress_warnings cannot target,
    # silenced here so the CI docs build can run with -W (warnings as errors).
    #
    #   "duplicate object description" — sphinx-autoapi emits these for dataclass
    #       fields and @property getter/setter pairs.
    #   "Literal block expected"       — autoapi renders inherited docstrings from
    #       the standard library, and CPython's own `enum.Enum` docstring contains
    #       malformed RST ("- attribute access::" with no following block). This is
    #       upstream and not fixable in this codebase. Scoped to autoapi-generated
    #       pages so the same problem in our own narrative docs still fails the build.
    class _SuppressKnownWarnings(logging.Filter):
        def filter(self, record):
            message = record.getMessage()
            if "duplicate object description" in message:
                return False
            if "Literal block expected" in message and "autoapi" in str(
                getattr(record, "location", "")
            ):
                return False
            return True

    logging.getLogger("sphinx").addFilter(_SuppressKnownWarnings())
