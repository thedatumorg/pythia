Installation
============

pythia requires Python 3.10, 3.11 or 3.12.

.. code-block:: bash

   pip install pythia==0.1.0a1

.. note::

   0.1.0a1 is a test release. pip skips test releases unless the version is given, so keep
   ``==0.1.0a1``, also with extras: ``pip install "pythia[all]==0.1.0a1"``.

The core install (NumPy, pandas, SciPy, scikit-learn, statsmodels) runs the statistical and
scikit-learn forecasters. Other model families need optional extras:

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Extra
     - Enables
     - Installs
   * - ``pythia[stats]``
     - AutoARIMA, Prophet, BATS/TBATS
     - pmdarima, prophet
   * - ``pythia[ml]``
     - LightGBM, XGBoost
     - lightgbm, xgboost
   * - ``pythia[dl]``
     - deep-learning models (DLinear, PatchTST, iTransformer, TimesNet, ...)
     - torch, einops, reformer-pytorch, ...
   * - ``pythia[fm]``
     - foundation models (Chronos, TimesFM, Moirai, Timer, Toto, ...)
     - torch, transformers, huggingface-hub, uni2ts, ...
   * - ``pythia[all]``
     - all of the above
     -
   * - ``pythia[mamba]``
     - Mamba (needs CUDA-compiled kernels; not part of ``all``)
     - mamba-ssm
   * - ``pythia[tirex]``
     - TiRex (NXAI Community License, see :doc:`more`; not part of ``all``)
     - tirex-ts

.. code-block:: bash

   pip install "pythia[dl,fm]==0.1.0a1"        # quote the brackets in zsh

Each extra works on its own: with only the core install, or with ``stats`` or ``ml``, PyTorch is
never imported and ``pythia-bench`` / ``pythia-predict`` run the statistical and machine-learning
models. Creating a model whose packages are missing raises an error naming the extra to install;
``pf.missing_dependencies(name)`` and the ``available`` column of ``pf.models_table()`` show this in
advance, and ``pythia.forecasting.unavailable_models()`` lists the modules that could not be imported.

Notes:

* ``pythia[fm]`` pins ``transformers`` to 4.40.x (the remote code of Timer and Sundial needs it)
  and follows the pins of ``uni2ts`` 2.0 (Moirai): ``torch`` below 2.5, NumPy 1.26, SciPy 1.11 and
  ``datasets`` 2.17. Install it in its own environment if other packages need newer versions.
* ``mamba-ssm`` compiles against the installed PyTorch, so install it after the other extras:
  ``pip install --no-build-isolation "pythia[mamba]==0.1.0a1"``.
* BATS and TBATS fit their candidate models in worker processes; in a script, put the code under
  ``if __name__ == "__main__":``.

GPU
---

Deep-learning and foundation models run on CUDA when available (pass ``device="cuda:0"`` or let
the model pick). Install the PyTorch build that matches your CUDA version first, following
https://pytorch.org/get-started/locally/.

If ``import torch`` fails with ``undefined symbol: __nvJitLink...`` (or a similar CUDA library
error), ``LD_LIBRARY_PATH`` most likely points to a system CUDA installation whose libraries shadow
the ones installed with PyTorch; remove those directories from ``LD_LIBRARY_PATH`` (e.g.
``env -u LD_LIBRARY_PATH python ...``).

From source
-----------

.. code-block:: bash

   git clone https://github.com/thedatumorg/pythia.git
   cd pythia
   pip install -e ".[all,dev]"
   pytest                     # fast tests; add --run-fm / --run-slow for the rest
