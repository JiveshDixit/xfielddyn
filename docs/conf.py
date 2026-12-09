# xFieldDyn
# Author: Jivesh Dixit
"""Sphinx configuration for the xFieldDyn documentation."""

import os
import sys
from datetime import date

# Build against the source tree when the package is not installed (local
# builds); Read the Docs installs it with pip, which takes precedence.
sys.path.insert(0, os.path.abspath(os.path.join("..", "src")))

import xfielddyn  # noqa: E402

# -- Project information -----------------------------------------------------

project = "xFieldDyn"
author = "Jivesh Dixit"
copyright = f"{date.today().year}, Jivesh Dixit"
release = xfielddyn.__version__
version = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "myst_parser",
    "sphinx_copybutton",
    "sphinx_design",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
root_doc = "index"
templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

myst_enable_extensions = ["colon_fence", "dollarmath", "amsmath", "deflist", "fieldlist"]
myst_heading_anchors = 3

# -- Autodoc / autosummary ---------------------------------------------------

autosummary_generate = True
autosummary_imported_members = True
autodoc_typehints = "none"
autodoc_member_order = "groupwise"
autodoc_default_options = {
    "members": True,
    "inherited-members": False,
    "show-inheritance": True,
}

# Libraries that are optional for xFieldDyn and not needed to render its API.
autodoc_mock_imports = ["xgboost", "lightgbm", "optuna", "pycwt", "pywt"]

# The docstrings follow the NumPy convention. Headings that are not part of it
# are rendered as plain rubrics rather than parsed as reST section titles.
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_rtype = False
napoleon_use_ivar = True
napoleon_custom_sections = [
    "A note on what is and is not compilable",
    "Attributes (after ``fit``)",
    "Choosing between them",
    "Configurations",
    "Conventions used throughout",
    "Interpreting T_p",
    "Keyword-only training options (all models)",
    "Method",
    "Missing values",
    "Parameters of note",
    "Quick start",
    "Rigour built in",
    "Scaling",
    "Sign convention",
    "Tasks",
    "Time",
    "Time stamps",
    "Time-dependent preprocessing",
    "Typical use",
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "xarray": ("https://docs.xarray.dev/en/stable", None),
    "pandas": ("https://pandas.pydata.org/docs", None),
    "jax": ("https://docs.jax.dev/en/latest", None),
    "flax": ("https://flax-linen.readthedocs.io/en/latest", None),
    "sklearn": ("https://scikit-learn.org/stable", None),
}

copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# -- HTML output -------------------------------------------------------------

html_theme = "pydata_sphinx_theme"
html_title = f"xFieldDyn {release}"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_favicon = "_static/favicon.png"
html_show_sourcelink = False

html_theme_options = {
    # The image already carries the name, so no logo text is set.
    "logo": {
        "image_light": "_static/logo-header-light.png",
        "image_dark": "_static/logo-header-dark.png",
        "alt_text": "xFieldDyn - Home",
    },
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/JiveshDixit/xfielddyn",
            "icon": "fa-brands fa-github",
        },
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/xfielddyn/",
            "icon": "fa-brands fa-python",
        },
    ],
    "navbar_align": "left",
    "header_links_before_dropdown": 6,
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "use_edit_page_button": True,
    "secondary_sidebar_items": {"**": ["page-toc", "edit-this-page"], "index": []},
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version", "theme-version"],
    "pygments_light_style": "tango",
    "pygments_dark_style": "monokai",
}

html_context = {
    "github_user": "JiveshDixit",
    "github_repo": "xfielddyn",
    "github_version": "main",
    "doc_path": "docs",
    "default_mode": "auto",
}

html_sidebars = {"index": [], "installation": [], "quickstart": [], "changelog": [], "citing": []}
