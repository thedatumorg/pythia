#!/usr/bin/env bash
# Build the pythia documentation site (see docs/README.md).
#
#   docs/build.sh                 # incremental build -> docs/_build/html
#   docs/build.sh --clean         # remove docs/_build first (full rebuild)
#   docs/build.sh --execute       # re-run the example notebooks before building
#   docs/build.sh --serve [PORT]  # build, then serve on http://localhost:PORT (default 8000)
#   docs/build.sh --strict        # fail if a model module cannot be imported (used by CI)
#
# Python: $PYTHON if set, else .venv-docs/bin/python if it exists, else `python`.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CLEAN=0; EXECUTE=0; SERVE=0; STRICT=0; PORT=8000
while [[ $# -gt 0 ]]; do
  case "$1" in
    --clean) CLEAN=1 ;;
    --execute) EXECUTE=1 ;;
    --strict) STRICT=1 ;;
    --serve) SERVE=1; if [[ "${2:-}" =~ ^[0-9]+$ ]]; then PORT="$2"; shift; fi ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

if [[ -n "${PYTHON:-}" ]]; then PY="$PYTHON"
elif [[ -x "$ROOT/.venv-docs/bin/python" ]]; then PY="$ROOT/.venv-docs/bin/python"
else PY="python"; fi
echo "python: $("$PY" -c 'import sys; print(sys.executable)')"

# nbconvert templates live in <prefix>/share/jupyter; in a venv built with
# --system-site-packages they are under the base interpreter's prefix.
export JUPYTER_PATH="$("$PY" -c 'import sys; print(sys.prefix + "/share/jupyter:" + sys.base_prefix + "/share/jupyter")')${JUPYTER_PATH:+:$JUPYTER_PATH}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# 1. documentation tooling
if ! "$PY" -c "import importlib.util as u, sys; sys.exit(any(u.find_spec(m) is None for m in
        ['sphinx', 'pydata_sphinx_theme', 'sphinx_design', 'sphinx_copybutton', 'nbsphinx', 'pypandoc', 'nbconvert']))"; then
  echo "missing documentation packages; install them with:" >&2
  echo "    $PY -m pip install -e \".[docs]\"" >&2
  exit 1
fi

# 2. pythia itself (models whose packages are missing drop out of the catalogue)
STRICT=$STRICT "$PY" - <<'EOF'
import logging, os, sys; logging.disable(logging.WARNING)
import pythia.forecasting as pf
n, missing = len(pf.list_models()), pf.unavailable_models()
print(f"pythia: {n} models registered" + (f"; {len(missing)} modules unavailable (not in the catalogue)" if missing else ""))
if missing and os.environ["STRICT"] == "1":
    sys.exit("--strict: modules that failed to import: " + ", ".join(f"{m} ({p})" for m, p in sorted(missing.items())))
EOF

# 3. optionally re-run the notebooks (they are rendered as committed otherwise)
if [[ $EXECUTE -eq 1 ]]; then
  echo "executing examples/*.ipynb ..."
  "$PY" -m nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=1800 examples/*.ipynb
fi

# 4. build
[[ $CLEAN -eq 1 ]] && rm -rf docs/_build
"$PY" -m sphinx -b html docs docs/_build/html -q
echo "built: $ROOT/docs/_build/html/index.html"

if [[ $SERVE -eq 1 ]]; then
  echo "serving on http://localhost:$PORT  (Ctrl+C to stop)"
  "$PY" -m http.server "$PORT" -d docs/_build/html
fi
