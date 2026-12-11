# pythia documentation

Sphinx site using the PyData theme. The source is in this folder. The built HTML goes to
`docs/_build/html/` (gitignored), and `docs/_build/html/index.html` is the home page.

## Build

From the repository root:

```bash
docs/build.sh                  # build into docs/_build/html
docs/build.sh --clean          # full rebuild (use after changing conf.py, CSS or templates)
docs/build.sh --serve 8000     # build, then serve at http://localhost:8000
docs/build.sh --execute        # re-run the example notebooks first (slow, needs a GPU for the FM examples)
```

`build.sh` uses `$PYTHON` if it is set. Otherwise it uses `.venv-docs/bin/python` when that exists,
and plain `python` as a last resort. It checks that the documentation packages are installed,
reports how many models pythia can load, and sets `JUPYTER_PATH`/`PYTHONPATH` before calling
`sphinx-build`.

To look at the site from VS Code on a remote server, run `docs/build.sh --serve 8000`. VS Code
forwards the port (see the "Ports" tab); then open http://localhost:8000 in your local browser.

## Publishing (GitHub Pages)

`.github/workflows/docs.yml` builds the site on every push to `main` and on pull
requests, and publishes it from `main` only, at `https://<owner>.github.io/<repository>/`. Enable it
once in the repository: Settings > Pages > Source: "GitHub Actions". The workflow runs
`docs/build.sh --clean --strict`: `--strict` fails the build if any model module cannot be imported,
so a missing dependency cannot silently drop models from the published catalogue. Notebooks are not
re-run; commit them with their outputs.

## Requirements

1. **pythia with its model dependencies.** Autodoc imports every forecaster. Any model whose
   packages are missing is left out of the model catalogue, so build in an environment that has
   all the extras (`pip install -e ".[all]"`).
2. **Documentation tools**, all listed in the `docs` extra:
   `pip install -e ".[docs]"` installs sphinx, pydata-sphinx-theme, sphinx-design,
   sphinx-copybutton, nbsphinx, pypandoc-binary (which supplies pandoc for nbsphinx) and
   ipykernel.

### One-time setup used here

The docs tools live in a separate venv layered on the env with all model extras, so that env is not
modified:

```bash
/path/to/env/bin/python -m venv --system-site-packages .venv-docs   # the env with all model extras
.venv-docs/bin/pip install sphinx pydata-sphinx-theme sphinx-design sphinx-copybutton \
                           nbsphinx pypandoc-binary ipykernel
docs/build.sh
```

Alternatively, install the `docs` extra straight into the env and run
`PYTHON=$(which python) docs/build.sh`.

## What is generated automatically

| Content | Source | When |
|---|---|---|
| `docs/models/` (catalogue + one page per model) | the model registry, via `tools/gen_model_docs.py` | every build |
| `docs/examples/*.ipynb` | copied from `examples/` | every build |
| notebook outputs | stored in `examples/*.ipynb` | only with `--execute` |

Both generated folders are gitignored. Edit the sources instead: model docstrings and tags for
model pages, and `examples/` for notebooks.

## Editing

- Hand-written pages: `index.rst`, `installation.rst`, `getting_started.rst`, `evaluation.rst`,
  `benchmark.rst`, `datasets.rst`, `api.rst`, `more.rst`, `examples/index.rst`.
- Theme, extensions and the build hooks (notebook copy, catalogue generation, docstring
  clean-up): `conf.py`.
- Colours, landing-page styling and logos: `_static/`.
- Example notebooks: `tools/make_examples.py` writes `examples/*.ipynb` from scratch. It
  **overwrites** them, so edit either the script or the notebooks, not both. Then run
  `docs/build.sh --execute` to refresh the outputs.
