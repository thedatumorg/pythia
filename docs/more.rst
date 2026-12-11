Contributing, licences & changelog
==================================

Contributing
------------

Bug reports, documentation fixes and new models are welcome on
`GitHub <https://github.com/thedatumorg/pythia>`_.

**Set up**

.. code-block:: bash

   git clone https://github.com/thedatumorg/pythia.git
   cd pythia
   pip install -e ".[all,dev]"
   pytest                 # add --run-fm for foundation models, --run-slow for slow models
   tools/check.sh         # tests, docs build, benchmark smoke test, package build
   tools/check.sh --full  # + foundation-model and slow-model tests (on a GPU machine)

**Adding a model.** Subclass the family base class, register it under one or more names, and
declare its tags:

.. code-block:: python

   from ..base import register
   from .statistical_base import StatisticalForecaster

   @register("mymodel", "my_model")
   class MyModelForecaster(StatisticalForecaster):
       """One-line summary — shown in the model catalogue.

       Parameters
       ----------
       ...
       """
       _tags = {"capability:multivariate": False, "python_dependencies": ["somepackage"]}

       def _fit_model(self, train_series, train_timestamp=None, prev_model_fit=None):
           ...

Then add default hyperparameters under its name in ``configs/model_config.json`` and run
``python tools/build_index.py`` to refresh the lazy-import index. The contract tests in
``tests/test_forecaster_contract.py`` pick up every registered model automatically.

**Docs.** Install ``pip install -e ".[docs]"`` and build with
``sphinx-build -b html docs docs/_build/html``. The model pages are generated from the registry;
the notebooks in ``examples/`` are rendered as committed.

Licences
--------

pythia is released under the `Apache License 2.0 <https://www.apache.org/licenses/LICENSE-2.0>`_.
Several forecasters adapt code from other open-source projects, which keeps its original licence
(mostly MIT, BSD-3-Clause or Apache-2.0); their licence texts are reproduced in
``THIRD_PARTY_LICENSES`` in the repository and the installed package, and each model page shows the
licence of its code and pretrained weights.

For four models (GPT4TS, PatchMLP, SimMTM, SimpleTM) the authors' repositories have no licence, so
pythia includes the forecaster but **not the network code**. Creating one of them explains where to
find the code; after obtaining it from the authors, pass your class to
``pf.register_external_model(name, MyModel)`` and use the model like any other.

Pretrained foundation models are **not** distributed with pythia: their weights are downloaded from
Hugging Face on first use and are governed by their own licences. Most are Apache-2.0 or MIT; note in
particular:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Model
     - Licence terms to be aware of
   * - Moirai 1.1 / Moirai-MoE / Moirai 2.0
     - weights under **CC BY-NC 4.0**: non-commercial use only
   * - TiRex
     - not included in pythia: ``pythia[tirex]`` installs NXAI's ``tirex-ts`` package. Package and
       weights are under the `NXAI Community License <https://github.com/NX-AI/tirex/blob/main/LICENSE>`_;
       organisations above EUR 100 million annual revenue need a commercial licence from NXAI for
       commercial products or services. Built with technology from NXAI.
   * - TimeLLM
     - configurable language-model backbone: BERT (default) and GPT-2 are permissive, LLaMA weights
       are subject to Meta's licence

You are responsible for complying with the licence of any model you use.

Changelog
---------

See `CHANGELOG.md <https://github.com/thedatumorg/pythia/blob/main/CHANGELOG.md>`_.
