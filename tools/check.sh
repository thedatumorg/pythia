#!/usr/bin/env bash
# One-command local check of pythia (run on a machine with a GPU for the full check).
#
#   tools/check.sh            quick: unit + contract tests (CPU models), docs build, benchmark smoke test, wheel
#   tools/check.sh --full     + foundation-model and slow-model tests, quantile benchmark on the GPU
#   tools/check.sh --only tests,docs     run selected steps (tests fm slow docs bench wheel)
#
# Environment: PYTHON (default: python on PATH), DOCS_PYTHON (python with the docs tools; default:
# chosen by docs/build.sh), CUDA_VISIBLE_DEVICES (GPU to use), CHECK_LOG_DIR (default: a temporary
# directory). Exit code is non-zero if any step fails.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
# the env's bin dir first, so tools installed with it are found
export PATH="$(dirname "$("$PY" -c 'import sys; print(sys.executable)')"):$PATH"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
LOG_DIR="${CHECK_LOG_DIR:-$(mktemp -d -t pythia-check-XXXX)}"
mkdir -p "$LOG_DIR"

MODE=quick; ONLY=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --full) MODE=full ;;
    --only) ONLY="$2"; shift ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
if [[ -n "$ONLY" ]]; then STEPS="${ONLY//,/ }"
elif [[ $MODE == full ]]; then STEPS="tests fm slow docs bench wheel"
else STEPS="tests docs bench wheel"; fi

declare -a RESULTS
run_step() {  # run_step <name> <description> <command...>
  local name=$1 desc=$2; shift 2
  local log="$LOG_DIR/$name.log" t0=$SECONDS
  printf "%-6s %-48s ... " "$name" "$desc"
  if "$@" > "$log" 2>&1; then status=PASS; else status=FAIL; fi
  local dt=$((SECONDS - t0))
  local tail; tail=$(grep -E "passed|failed|error|built:|ok |FAIL|WARNING" "$log" | tail -1 | cut -c1-70)
  printf "%s (%ds)  %s\n" "$status" "$dt" "$tail"
  RESULTS+=("$status $name")
}

step_tests() { "$PY" -m pytest -q -p no:cacheprovider; }
step_fm()    { "$PY" -m pytest -q -p no:cacheprovider --run-fm -m "fm and not slow"; }
step_slow()  { "$PY" -m pytest -q -p no:cacheprovider --run-slow --run-fm -m slow; }
step_docs()  { PYTHON="${DOCS_PYTHON:-}" docs/build.sh --clean; }
step_bench() {
  local out="$LOG_DIR/bench"; rm -rf "$out"
  "$PY" -m pythia.bench.run_rolling --data airpassengers --model naiveseasonal theta ridge dlinear \
      --output "$out" --log-level WARNING || return 1
  if [[ $MODE == full ]]; then
    "$PY" -m pythia.bench.run_rolling --data airpassengers --model chronos_bolt timesfm \
        --quantiles 0.1,0.5,0.9 --eval-param extra_metrics=me,rmsse,msis --output "$out" --log-level WARNING || return 1
  fi
  "$PY" - "$out" <<'EOF'
import sys
from pythia.bench import collect_results
df = collect_results(sys.argv[1])
assert len(df) and df["mae"].notna().all(), "benchmark produced no metrics"
print("ok", len(df), "runs")
EOF
}
step_wheel() {
  local out="$LOG_DIR/wheel"; rm -rf "$out"
  "$PY" -m pip wheel --no-deps -q -w "$out" . || return 1
  rm -rf build ./*.egg-info
  "$PY" - "$out" <<'EOF'
import glob, sys, zipfile
names = zipfile.ZipFile(glob.glob(sys.argv[1] + "/*.whl")[0]).namelist()
need = ["LICENSE", "NOTICE", "THIRD_PARTY_LICENSES", "configs/model_config.json", "datasets/data/airpassengers.csv"]
missing = [n for n in need if not any(x.endswith(n) for x in names)]
assert not missing, f"missing from wheel: {missing}"
print("ok", len(names), "files")
EOF
}

echo "pythia check ($MODE) | python: $("$PY" -c 'import sys; print(sys.executable)') | GPU: ${CUDA_VISIBLE_DEVICES:-default}"
echo "logs: $LOG_DIR"
for s in $STEPS; do
  case $s in
    tests) run_step tests "unit + contract tests (CPU models)" step_tests ;;
    fm)    run_step fm    "foundation-model tests (downloads weights)" step_fm ;;
    slow)  run_step slow  "slow models (BATS / TBATS)" step_slow ;;
    docs)  run_step docs  "documentation build" step_docs ;;
    bench) run_step bench "pythia-bench end to end" step_bench ;;
    wheel) run_step wheel "package build (wheel contents)" step_wheel ;;
    *) echo "unknown step: $s" >&2; exit 2 ;;
  esac
done

failed=$(printf "%s\n" "${RESULTS[@]}" | grep -c '^FAIL' || true)
echo
if [[ $failed -eq 0 ]]; then echo "ALL PASSED (${#RESULTS[@]} steps)"; else echo "$failed step(s) FAILED: see $LOG_DIR/<step>.log"; fi
exit $(( failed > 0 ))
