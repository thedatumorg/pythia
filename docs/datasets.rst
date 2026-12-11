Datasets
========

A few small datasets ship with pythia for examples and tests. They are returned in the long
format (``id, date, cols, data``) that every forecaster accepts.

.. code-block:: python

   from pythia import datasets

   datasets.list_datasets()                 # metadata table
   df = datasets.load_dataset("co2")
   df = datasets.load_airpassengers()       # one loader per dataset

.. list-table::
   :header-rows: 1
   :widths: 15 10 10 10 55

   * - Name
     - Frequency
     - Channels
     - Horizon
     - Description
   * - ``airpassengers``
     - monthly
     - 1
     - 12
     - international airline passengers, 1949–1960 (Box & Jenkins)
   * - ``sunspots``
     - yearly
     - 1
     - 12
     - yearly mean sunspot numbers, 1700–2008
   * - ``co2``
     - weekly
     - 1
     - 52
     - atmospheric CO₂ at Mauna Loa, 1958–2001 (gaps interpolated)
   * - ``macro``
     - quarterly
     - 5
     - 8
     - US macroeconomic series (GDP, consumption, investment, unemployment, inflation), 1959–2009
   * - ``etth1``
     - hourly
     - 7
     - 96
     - Electricity Transformer Temperature (ETTh1); downloaded on first use

The bundled series are public-domain or long-published reference data (see the ``source`` and
``license`` columns of ``list_datasets()``). ETTh1 (CC BY-ND 4.0) is not bundled: it is downloaded
from the ETDataset repository on first use and cached in ``$PYTHIA_DATA_HOME``
(default ``~/.cache/pythia``).

The ``horizon`` column is the default forecast horizon used by ``pythia-bench``. Any CSV file
can be used in place of a bundled dataset; see :doc:`benchmark`.
