# Start in `study/`

These commands assume your current directory contains [solve.py](solve.py). From the repository root, use `cd study` once. The [repository guide](../START-HERE.md) gives the same three routes starting one level up.

## Verify the saved results

Use CPython 3.12 with assertions enabled. These standard-library checks require no simulator or network.

~~~sh
python3.12 -IBS science/check63.py
python3.12 -IBS evidence/identifiability/check.py
python3.12 -IBS check_package.py
~~~

The first check verifies nine saved aggregates for eight methods on 63 simulated instruments. The second checks the [reference classifications](evidence/identifiability/README.md). The third verifies the study files against their manifest and checks the aggregate comparison. These checks cannot reconstruct individual instrument errors or repeat the bootstrap. [What can be reproduced](RELEASE.md)

## Run the illustrative fit

Use CPython 3.12.12 and the [numerical requirements](requirements.txt). For installation from a local wheel directory, see the [offline instructions](README.md#offline-examples).

~~~sh
work="$(mktemp -d)"
python3.12 -m venv "${work:?}/env"
. "$work/env/bin/activate"
python -m pip install -r requirements.txt
python -m pip check
python -IB demo.py --output "$work/example-fit.json"
~~~

This manufactured case uses no camera calls. The optional update misses the known position and lowers the score. For your own simulated summaries, see [input requirements](INPUTS.md). The separate [regression exercise](learning/README.md) uses invented data. Its commands also start here in `study/`.

Open the [saved notebook](geometry.ipynb) to read the matched comparison in section 1 and the example failure in section 4. To execute all nine code cells, install the [notebook dependencies](requirements-notebook.txt) in the same environment.

~~~sh
python -m pip install -r requirements-notebook.txt
python -m pip check
python -IB verify.py --roundtrip
python -IB learning/train_demo.py --check
python -IB run_notebook.py
~~~

## Connect to the Level 3 simulator

Use a separate CPython 3.12.12 environment, [solver dependencies](requirements-solver.txt), the pinned MLM3 and EDMORE trees and a fresh local practice service. The [Level 3 run guide](README.md#level-3-simulator) includes the preflight, metered command and independent receipt check. The launcher’s “Not metered” note predates the [test on one repeated public fixture](SOFTWARE.md).

[Interactive results](RESULTS.html) · [Interpret the measurements](science/THURSDAY.md) · [Statistical limits](STATISTICS.md) · [Recorded software tests](VERIFICATION.md)
