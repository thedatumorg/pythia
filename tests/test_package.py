"""Package-level tests: lazy imports, the static model index, and the public namespace."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

import pythia.forecasting as pf

REPO = Path(__file__).resolve().parents[1]
HEAVY = ["torch", "transformers", "lightgbm", "xgboost", "statsforecast", "pmdarima", "prophet", "sktime"]


def _run(code):
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True,
                         env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"})
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


_PROBE = """
import json, sys, logging; logging.disable(logging.WARNING)
import pythia.forecasting as pf
{action}
mods = [m for m in sys.modules if m.startswith("pythia.forecasting.forecaster.") and m.endswith("_forecaster")]
print(json.dumps({{"n_modules": len(mods), "heavy": sorted({{m.split('.')[0] for m in sys.modules}} & set({heavy}))}}))
"""


def test_import_is_lazy():
    res = _run(_PROBE.format(action="", heavy=HEAVY))
    assert res == {"n_modules": 0, "heavy": []}


def test_creating_a_model_imports_only_its_module():
    res = _run(_PROBE.format(action='pf.create_forecaster("arima", pred_len=6, model_config={"order": [1, 1, 1]})',
                             heavy=HEAVY))
    assert res == {"n_modules": 1, "heavy": []}


def _importable(names):
    """Names whose forecaster module imports here (all of them with every extra installed)."""
    skipped = set(pf.unavailable_models())
    return {n for n in names if pf._MODEL_INDEX[n][0].lstrip(".") not in
            {m.removeprefix("pythia.forecasting.") for m in skipped}}


def test_list_models_matches_registry():
    # in a fresh process: creating a model whose extra is missing (as the contract tests do)
    # can leave it registered in this one
    res = _run("""
import json, logging; logging.disable(logging.CRITICAL)
import pythia.forecasting as pf
skipped = {m.removeprefix("pythia.forecasting.") for m in pf.unavailable_models()}
def importable(names):
    return sorted(n for n in names if pf._MODEL_INDEX[n][0].lstrip(".") not in skipped)
wrong_family = [n for f in ("statistical", "machine_learning", "deep_learning", "foundation_model")
                for n in importable(pf.list_models(f)) if pf.REGISTRY[n].get_class_tag("family") != f]
print(json.dumps({"listed": importable(pf.list_models()), "registry": sorted(pf.REGISTRY),
                  "wrong_family": wrong_family}))
""")
    assert res["listed"] == res["registry"]
    assert res["wrong_family"] == []


def test_class_exports_resolve_to_registered_classes():
    registered = {cls.__name__: cls for cls in pf.REGISTRY.values()}
    assert len(registered) == len(pf.REGISTRY), "two registered forecasters share a class name"
    for name, cls in registered.items():
        assert getattr(pf, name) is cls
        assert name in pf.__all__


def test_unknown_model_lists_available_names():
    with pytest.raises(ValueError, match="arima"):
        pf.get_model_cls("definitely-not-a-model")


def test_index_is_up_to_date(tmp_path):
    """_index.py must match the forecaster sources (run tools/build_index.py after adding a model)."""
    index = REPO / "pythia" / "forecasting" / "_index.py"
    before = index.read_text()
    subprocess.run([sys.executable, str(REPO / "tools" / "build_index.py")], check=True, capture_output=True)
    after = index.read_text()
    assert before == after, "pythia/forecasting/_index.py is stale; run tools/build_index.py"


# ---------------------------------------------------------------------------
# optional dependencies: each pip extra on its own
# ---------------------------------------------------------------------------
_NO_TORCH = """
import sys, importlib.abc
class _NoTorch(importlib.abc.MetaPathFinder):  # simulate an install without PyTorch
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "torch":
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
sys.meta_path.insert(0, _NoTorch())
"""


def test_bench_runs_without_torch(tmp_path):
    """pythia-bench with statistical / ML models must not need PyTorch (core, stats and ml extras)."""
    code = _NO_TORCH + (
        "import json, logging; logging.disable(logging.CRITICAL)\n"
        "from pythia.bench.run_rolling import main\n"
        f"sys.argv = ['pythia-bench', '--data', 'airpassengers', '--model', 'naiveseasonal', 'ridge',"
        f" '--output', {str(tmp_path)!r}]\n"
        "main()\n"
        "print(json.dumps({'torch': 'torch' in sys.modules}))\n")
    assert _run(code) == {"torch": False}
    assert list(tmp_path.rglob("*.json")), "no results written"


def test_check_tsb_data_keeps_id_and_feature_columns():
    """ffill/bfill per series must keep the id / feature columns (pandas >= 3 groupby.apply drops them)."""
    import pandas as pd
    from pythia.forecasting.pipeline.pipeline_utils import check_tsb_data

    df = pd.DataFrame({"id": ["a"] * 4 + ["b"] * 4,
                       "date": list(pd.date_range("2020", periods=4, freq="D")) * 2,
                       "cols": ["x"] * 8, "data": [1.0, 2, 3, 4, 5, 6, 7, 8]})
    out, meta = check_tsb_data(df.sample(frac=1, random_state=0))
    assert {"id", "cols", "date", "data"} <= set(out.columns)
    assert out["data"].tolist() == [1.0, 2, 3, 4, 5, 6, 7, 8]


def test_dependency_tags_name_only_the_packages_a_model_needs():
    for name in ("arima", "theta", "ets", "naiveseasonal"):
        assert "pmdarima" not in pf.get_model_cls(name).get_class_tag("python_dependencies"), name
    for name in ("ridge", "randomforest", "svr"):
        assert pf.get_model_cls(name).get_class_tag("python_dependencies") == [], name
    for name, dep in (("autoarima", "pmdarima"), ("bats", "pmdarima"), ("tbats", "pmdarima"),
                      ("lightgbm", "lightgbm"), ("xgboost", "xgboost")):
        assert dep in pf.get_model_cls(name).get_class_tag("python_dependencies"), name


def test_missing_dependency_gives_clear_error(monkeypatch):
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a, **k: None if n == "xgboost" else real(n, *a, **k))
    assert pf.missing_dependencies("xgboost") == ["xgboost"]
    with pytest.raises(ImportError, match=r"pythia\[ml\]"):
        pf.create_forecaster("xgboost", pred_len=12, seq_len=24)
    assert not pf.models_table(family="machine_learning").loc["xgboost", "available"]


def test_broken_third_party_import_is_attributed_to_its_package():
    from pythia.forecasting._deps import failing_third_party_package

    def raise_from(path):
        try:
            exec(compile("raise NameError('nn')", path, "exec"), {})
        except NameError as e:
            return failing_third_party_package(e)

    assert raise_from("/env/lib/python3.11/site-packages/transformers/x.py") == "transformers"
    assert raise_from("/env/lib/python3.11/site-packages/pythia/forecasting/x.py") is None
    assert raise_from("/home/user/pythia/forecasting/x.py") is None


# ---------------------------------------------------------------------------
# models whose network code is not distributed (no upstream licence)
# ---------------------------------------------------------------------------
def test_external_model_needs_user_code_then_works(monkeypatch):
    torch = pytest.importorskip("torch")
    if pf.missing_dependencies("simpletm"):  # torch alone (fm or tirex extra) is not the dl extra
        pytest.skip(f"simpletm needs {pf.missing_dependencies('simpletm')}")
    from pythia.datasets import load_airpassengers
    from pythia.forecasting.models import _external
    monkeypatch.setattr(_external, "_REGISTERED", {})
    kw = dict(pred_len=8, seq_len=24, dataset_config={"frequency": "MS"}, device="cpu", verbose=False)

    with pytest.raises(ImportError, match="register_external_model"):
        pf.create_forecaster("simpletm", **kw)
    assert not pf.models_table(family="deep_learning").loc["simpletm", "available"]

    class Linear(torch.nn.Module):
        def __init__(self, configs):
            super().__init__()
            self.proj = torch.nn.Linear(configs.seq_len, configs.pred_len)

        def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
            return self.proj(x_enc.transpose(1, 2)).transpose(1, 2)

    pf.register_external_model("simpletm", Linear)
    df = load_airpassengers()
    model = pf.create_forecaster("simpletm", **kw, model_config={"num_epochs": 1})
    model.fit(df)
    assert model.predict(df)["passengers"].notna().all()


def test_register_external_model_rejects_other_names():
    with pytest.raises(ValueError, match="not an external model"):
        pf.register_external_model("dlinear", object)
