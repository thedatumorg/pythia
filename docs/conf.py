"""Sphinx configuration for the pythia documentation.

Build (from the repository root):
    pip install -e ".[docs]"
    sphinx-build -b html docs docs/_build/html
(nbsphinx needs pandoc; the one bundled with pypandoc-binary is used if none is on PATH.)
Notebooks in examples/ are rendered as committed (not re-executed); the model
catalogue (docs/models/) is regenerated from the registry on every build.
"""
import os
import re
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
sys.path.insert(0, str(ROOT))

import pythia  # noqa: E402

if not shutil.which("pandoc"):
    try:
        import pypandoc
        os.environ["PATH"] = str(Path(pypandoc.get_pandoc_path()).parent) + os.pathsep + os.environ["PATH"]
    except (ImportError, OSError):
        pass

project = "pythia"
author = "The DATUM Lab"
copyright = f"{date.today().year}, {author}"
# from pyproject.toml, not the installed metadata (which may be stale or missing when building from source)
release = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
    "sphinx_design",
    "sphinx_copybutton",
    "nbsphinx",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "**.ipynb_checkpoints"]
suppress_warnings = ["ref.footnote"]   # model docstrings list references without citing them

# --- autodoc / napoleon -------------------------------------------------------
autodoc_default_options = {"members": True, "member-order": "bysource", "show-inheritance": True}
autodoc_typehints = "description"
autosummary_generate = True
napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_rtype = False
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "pandas": ("https://pandas.pydata.org/docs", None),
    "numpy": ("https://numpy.org/doc/stable", None),
}

# --- notebooks ---------------------------------------------------------------
nbsphinx_execute = "never"
nbsphinx_prolog = """
.. note::
   This page is a Jupyter notebook: :download:`download it <{{ env.docname.split('/')[-1] }}.ipynb>`
   or find it in the ``examples/`` folder of the repository.
"""
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# --- HTML (PyData theme) ------------------------------------------------------
html_theme = "pydata_sphinx_theme"
html_title = f"pythia v{release}"
html_baseurl = os.environ.get("DOCS_BASEURL", "")  # canonical URL of the published site (set by CI)
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_favicon = "_static/logo-mark.svg"
html_logo = "_static/logo-light.svg"
html_theme_options = {
    "logo": {"image_light": "_static/logo-light.svg", "image_dark": "_static/logo-dark.svg"},
    "github_url": "https://github.com/thedatumorg/pythia",
    "header_links_before_dropdown": 7,
    "navbar_align": "left",
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "use_edit_page_button": False,
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version", "theme-version"],
}
html_context = {"default_mode": "auto"}
html_sidebars = {"index": [], "installation": [], "getting_started": []}


def _prepare(app):
    """Copy example notebooks in and regenerate the model catalogue."""
    src, dst = ROOT / "examples", DOCS / "examples"
    dst.mkdir(exist_ok=True)
    for nb in sorted(src.glob("*.ipynb")):
        shutil.copy2(nb, dst / nb.name)
    subprocess.run([sys.executable, str(ROOT / "tools" / "gen_model_docs.py")], check=True,
                   env={**os.environ, "PYTHONPATH": str(ROOT)})


_ITEM = re.compile(r"^(\s*)- (\w[\w.]*)\s*:\s*(.+?)\s*$")


def _tidy_docstring(app, what, name, obj, options, lines):
    """Turn nested ``- key : type`` + indented description blocks into one-line bullets.

    Model docstrings describe ``model_config`` keys that way; reST needs the list
    separated by blank lines and items without a nested block.
    """
    out, i = [], 0
    while i < len(lines):
        m = _ITEM.match(lines[i])
        if not m:
            out.append(lines[i]); i += 1; continue
        indent, key, typ = m.groups()
        desc, i = [], i + 1
        while i < len(lines) and lines[i].strip() and len(lines[i]) - len(lines[i].lstrip()) > len(indent) \
                and not _ITEM.match(lines[i]):
            desc.append(lines[i].strip()); i += 1
        if out and out[-1].strip() and not _ITEM.match(out[-1]) and not out[-1].lstrip().startswith("- ``"):
            out.append("")
        out.append(f"{indent}- ``{key}`` (*{typ}*)" + (" – " + " ".join(desc) if desc else ""))
        if i < len(lines) and lines[i].strip() and not _ITEM.match(lines[i]):
            out.append("")
    lines[:] = out


def setup(app):
    app.connect("builder-inited", _prepare)
    app.connect("autodoc-process-docstring", _tidy_docstring, priority=100)
