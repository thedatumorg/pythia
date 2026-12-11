"""Generate docs/models/ (catalogue + one page per forecaster) from the model registry."""
import csv
import logging
import re
import shutil
from pathlib import Path

logging.disable(logging.WARNING)

import pythia.forecasting as pf  # noqa: E402
from pythia.forecasting.models._external import EXTERNAL_MODELS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "models"
LICENSES = {r["model"]: r for r in csv.DictReader(open(ROOT / "MODEL_LICENSES.csv"))}

# pip skips pre-releases unless the version is given, so install commands name it until the first final release
RELEASE = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)
PIN = f"=={RELEASE}" if re.search(r"(a|b|rc)\d+$", RELEASE) else ""

# licence notes shown on model pages (keyed by the weights / code licence in MODEL_LICENSES.csv)
LICENSE_NOTES = {
    "CC-BY-NC-4.0": ("warning", "The pretrained weights are released under **CC BY-NC 4.0**: non-commercial use only. "
                     "pythia does not ship the weights; they are downloaded from Hugging Face on first use."),
    "NXAI Community License": ("warning", "TiRex uses NXAI's ``tirex-ts`` package. The package and the pretrained weights are under the "
                               "`NXAI Community License <https://github.com/NX-AI/tirex/blob/main/LICENSE>`_, not Apache-2.0. "
                               "Organisations with annual revenue above EUR 100 million need a commercial licence from NXAI "
                               "to use it in a commercial product or service. Built with technology from NXAI."),
    "LLaMA": ("note", "The language-model backbone is configurable (``llm_model``). The default (BERT) and GPT-2 are "
              "permissively licensed; LLaMA weights are subject to Meta's licence (research use for LLaMA-1)."),
}
FAMILIES = [("statistical", "Statistical models", "stats"),
            ("machine_learning", "Machine-learning models", "ml"),
            ("deep_learning", "Deep-learning models", "dl"),
            ("foundation_model", "Foundation models", "fm")]
YES, NO = "✓", "–"
# Model counts shown on the models page, as reported in the paper (variants of one model counted once).
REPORTED_COUNTS = {"statistical": 18, "machine_learning": 16, "deep_learning": 47, "foundation_model": 19}
# Families whose quantile forecasts are documented (Q column, badges, examples); the statistical and
# machine-learning quantile forecasts work in code but are not advertised in the docs yet.
DOCUMENTED_QUANTILE_FAMILIES = {"deep_learning", "foundation_model"}


# models installed by an extra other than their family's
MODEL_EXTRA = {"mamba": "mamba", "tirex": "tirex"}


def class_summary(name, fallback):
    """First docstring line of the model class. ``models_table()`` reports missing optional packages
    in its summary column, which describes the machine building the docs, not the model."""
    try:
        lines = (pf.get_model_cls(name).__doc__ or "").strip().splitlines()
    except ImportError:
        return fallback
    return lines[0] if lines else fallback


def badge(text, color):
    return f":bdg-{color}:`{text}`"


def model_page(name, row, extra):
    cls = row["class"]
    title = f"{cls}"
    badges = [badge(dict(FAMILIES_LABEL)[row['family']], "primary")]
    if row.get("multivariate"):
        badges.append(badge("multivariate", "info"))
    if row.get("probabilistic"):
        badges.append(badge("probabilistic", "success"))
    if row.get("pretrained"):
        badges.append(badge("pretrained", "secondary"))
    if row.get("requires_torch"):
        badges.append(badge("PyTorch", "warning"))
    if name in EXTERNAL_MODELS:
        badges.append(badge("code not included", "danger"))
    aliases = row["aliases"] or NO
    deps = row.get("dependencies") or NO
    q = ", quantiles=[0.1, 0.5, 0.9]" if row.get("probabilistic") else ""
    lines = [
        f".. _model-{name}:", "", title, "=" * len(title), "", " ".join(badges), "",
        row.get("summary", ""), "",
        ".. list-table::", "   :widths: 30 70", "",
        f"   * - Registry name\n     - ``{name}``",
        f"   * - Aliases\n     - {aliases}",
        f"   * - Install\n     - ``pip install \"pythia[{extra}]{PIN}\"``",
        f"   * - Extra packages\n     - {deps}",
        f"   * - Univariate / multivariate input\n     - {YES if row.get('univariate') else NO} / {YES if row.get('multivariate') else NO}",
        f"   * - Quantile forecasts\n     - {YES if row.get('probabilistic') else NO}",
    ] + _license_rows(name) + [
        "",
    ] + _external_note(name) + _license_note(name) + [
        "Usage", "-----", "",
        ".. code-block:: python", "",
        "   import pythia.forecasting as pf",
        "   from pythia.datasets import load_airpassengers", "",
        "   df = load_airpassengers()",
        *([f"   pf.register_external_model(\"{name}\", MyModel)   # your network class"] if name in EXTERNAL_MODELS else []),
        f"   model = pf.create_forecaster(\"{name}\", pred_len=12{q},",
        "                                dataset_config={\"frequency\": \"MS\"})",
        "   model.fit(df)",
        "   forecast = model.predict(df)", "",
        "Reference", "---------", "",
        f".. autoclass:: pythia.forecasting.{cls}",
        "   :no-members:", "   :no-index:", "",
    ]
    return "\n".join(lines)


def _license_rows(name):
    lic = LICENSES.get(name, {})
    rows = []
    code = lic.get("code_license", "-")
    if code not in ("-", "") and "NONE" not in code:
        rows.append(f"   * - Code licence\n     - {code}")
    if lic.get("weights_license", "-") != "-":
        rows.append(f"   * - Pretrained weights\n     - ``{lic['pretrained_weights']}`` ({lic['weights_license']})")
    return rows


def _external_note(name):
    """What the user has to provide for a model whose network code is not distributed."""
    info = EXTERNAL_MODELS.get(name)
    if info is None:
        return []
    return [".. warning::", "",
            f"   pythia includes the forecaster (data handling, training, evaluation) but **not the network code**: "
            f"the `authors' repository <{info['url']}>`__ has no licence, so it cannot be redistributed. "
            "Obtain the code from the authors and register your class with ``pf.register_external_model``.", "",
            f"   Expected interface: ``{info['interface']}``", "",
            f"   Paper: {info['paper']}", ""]


def _license_note(name):
    lic = LICENSES.get(name, {})
    text = " ".join([lic.get("code_license", ""), lic.get("weights_license", "")])
    out = []
    for key, (kind, msg) in LICENSE_NOTES.items():
        if key in text:
            out += [f".. {kind}::", "", f"   {msg}", ""]
    return out


FAMILIES_LABEL = [(k, v.replace(" models", "")) for k, v, _ in FAMILIES]


def main():
    table = pf.models_table()
    table["summary"] = [class_summary(n, s) for n, s in zip(table.index, table["summary"])]
    table["probabilistic"] = table["probabilistic"] & table["family"].isin(DOCUMENTED_QUANTILE_FAMILIES)
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    counts = REPORTED_COUNTS
    n = sum(counts.values())
    idx = ["Models", "======", "",
           f"pythia provides **{n} forecasters** behind one API "
           f"(``fit`` / ``predict`` / ``rolling_predict``). Every model is created by its registry name, "
           "e.g. ``pf.create_forecaster(\"arima\", pred_len=12)``, or imported by class name.", "",
           ".. grid:: 2 2 4 4", "   :gutter: 2", "   :class-container: pythia-stats", ""]
    for fam, label, extra in FAMILIES:
        idx += [f"   .. grid-item-card:: {counts.get(fam, 0)}", f"      :link: {fam}", "      :link-type: ref",
                "      :text-align: center", "", f"      {label}", ""]
    idx += ["Columns: **MV** multivariate input, **Q** quantile forecasts. Each model page lists the "
            "packages it needs (see also :doc:`/installation`); in code, ``pf.models_table()`` has the same "
            "information.", ""]
    for fam, label, extra in FAMILIES:
        sub = table[table["family"] == fam]
        idx += [f".. _{fam}:", "", label, "-" * len(label), "",
                f"Install with ``pip install \"pythia[{extra}]{PIN}\"``.", "",
                ".. list-table::", "   :header-rows: 1", "   :widths: 22 60 9 9", "",
                "   * - Name\n     - Model\n     - MV\n     - Q"]
        for name, row in sub.iterrows():
            summary = (row.get("summary") or "").split(" — ")[0].strip().rstrip(".") or row["class"]
            idx.append(f"   * - :ref:`{name} <model-{name}>`\n     - {summary}\n"
                       f"     - {YES if row.get('multivariate') else NO}\n     - {YES if row.get('probabilistic') else NO}")
            (OUT / f"{name}.rst").write_text(model_page(name, row, MODEL_EXTRA.get(name, extra)))
        idx += ["", ".. toctree::", "   :hidden:", ""] + [f"   {name}" for name in sub.index] + [""]
    (OUT / "index.rst").write_text("\n".join(idx))
    print(f"wrote {len(table)} model pages to {OUT}")


if __name__ == "__main__":
    main()
