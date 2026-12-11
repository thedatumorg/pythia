"""Generate THIRD_PARTY_LICENSES: licence texts of the projects whose code pythia includes.

Upstream projects are found from the GitHub links cited in pythia/forecasting/**.py plus
the attributions listed in EXTRA_FILES (code that does not cite its source). For each
project the licence text (and, for Apache-2.0 projects, a NOTICE file if present) is
fetched from GitHub. Projects without a licence are listed in SKIPPED_NO_LICENSE and
left out.

Usage: python tools/gen_third_party_licenses.py   (needs network access to raw.githubusercontent.com)
"""
import re
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "pythia" / "forecasting"
OUT = ROOT / "THIRD_PARTY_LICENSES"

# links in the code that are references, not sources of copied code
NOT_CODE_SOURCES = {"faif/python-patterns", "pytorch/pytorch"}

# upstream repositories whose code is included but not (or not fully) cited in the files
EXTRA_FILES = {
    "thuml/Time-Series-Library": ["models/ETSformer.py", "models/FiLM.py", "models/Informer.py", "models/MICN.py",
                                  "models/Nonstationary_Transformer.py", "models/Pyraformer.py", "models/SegRNN.py",
                                  "models/TimesNet.py", "models/TimeXer.py", "layers/"],
    "wanghq21/FACT": ["models/FACT.py"],
    "lss-1138/SparseTSF": ["models/SparseTSF.py"],
    "huangst21/TimeKAN": ["models/TimeKAN.py"],
    "mims-harvard/UniTS": ["models/UniTS.py"],
    "liuxu77/UniTime": ["models/unitime.py"],
    "foundation-model-research/Kairos": ["models/kairos/"],
    "amazon-science/chronos-forecasting": ["models/chronos/"],
    "unit8co/darts": ["models/NaiveModels.py", "models/KalmanFilter.py"],
    "awslabs/gluonts": ["data/timefeatures.py"],
}

# cited upstreams without a licence; their code is not included (models/_external.py)
SKIPPED_NO_LICENSE = {"DAMO-DI-ML/NeurIPS2023-One-Fits-All", "TangPeiwang/PatchMLP", "thuml/SimMTM",
                      "vsingh-group/SimpleTM"}

REPO_URL = re.compile(r"https?://github\.com/([\w.-]+)/([\w.-]+)")
NAME_FIX = {"darts/_modules": None}  # unit8co.github.io links are mapped via EXTRA_FILES


def cited_sources():
    found = defaultdict(set)
    for f in PKG.rglob("*.py"):
        rel = str(f.relative_to(PKG))
        for owner, repo in REPO_URL.findall(f.read_text(errors="ignore")):
            repo = re.sub(r"\.git$", "", repo).rstrip(".")
            full = f"{owner}/{repo}"
            if full not in NOT_CODE_SOURCES:
                found[full].add(rel)
    for repo, paths in EXTRA_FILES.items():
        found[repo].update(paths)
    return found


LICENSE_NAMES = ("LICENSE", "License", "LICENSE.txt", "LICENSE.md", "LICENCE", "LICENSE-APACHE", "COPYING")
BRANCHES = ("main", "master")


def find_license(repo):
    """(branch, licence text) from the repository root, or (None, None)."""
    for branch in BRANCHES:
        for name in LICENSE_NAMES:
            text = raw(repo, branch, name)
            if text:
                return branch, text
    return None, None


def spdx_of(text):
    t = text.lower()
    if "nxai community license" in t:
        return "NXAI-Community-License"
    if "apache license" in t and "version 2.0" in t:
        return "Apache-2.0"
    if "permission is hereby granted, free of charge" in t:
        return "MIT"
    if "redistribution and use in source and binary forms" in t:
        return "BSD-3-Clause" if "neither the name" in t else "BSD-2-Clause"
    if "gnu general public license" in t:
        return "GPL"
    return "see text"


def raw(repo, branch, name):
    url = f"https://raw.githubusercontent.com/{repo}/{branch}/{name}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "generic-client"}), timeout=30) as r:
            return r.read().decode("utf-8", errors="replace")
    except Exception:
        return None


def main():
    sources = cited_sources()
    blocks, skipped, failed = [], [], []
    for repo in sorted(sources, key=str.lower):
        if repo in SKIPPED_NO_LICENSE:
            skipped.append(repo)
            continue
        branch, text = find_license(repo)
        if text is None:
            failed.append(f"{repo} (no licence file found)")
            continue
        text = text.strip()
        spdx = spdx_of(text)
        if spdx == "GPL":
            failed.append(f"{repo} (GPL: must not be included)")
            continue
        notice = None
        if spdx == "Apache-2.0":
            for name in ("NOTICE", "NOTICE.txt", "NOTICE.md"):
                notice = raw(repo, branch, name)
                if notice:
                    break
        files = sorted(sources[repo])
        shown = ", ".join(files[:12]) + (f", ... ({len(files)} files)" if len(files) > 12 else "")
        block = [f"{repo}  (https://github.com/{repo})", f"License: {spdx}", f"Used in: pythia/forecasting/{{{shown}}}", "", text]
        if notice:
            block += ["", f"--- NOTICE file of {repo} ---", notice.strip()]
        blocks.append("\n".join(block))
        print(f"{spdx:22s} {repo}  ({len(files)} files)")
    header = (
        "THIRD-PARTY SOFTWARE NOTICES AND LICENSES\n\n"
        "pythia (Apache License 2.0, see LICENSE) includes source code adapted from the projects\n"
        "listed below. Each project's code remains under its own licence, reproduced here.\n"
        "Licences of pretrained model weights (downloaded at run time, not distributed with\n"
        "pythia) are described in the documentation.\n"
        "Generated by tools/gen_third_party_licenses.py.\n")
    sep = "\n\n" + "=" * 78 + "\n\n"
    OUT.write_text(header + sep + sep.join(blocks) + "\n")
    print(f"\nwrote {OUT}: {len(blocks)} projects")
    if skipped:
        print("skipped (no licence):", ", ".join(skipped))
    if failed:
        print("FAILED:", *failed, sep="\n  ")


if __name__ == "__main__":
    main()
