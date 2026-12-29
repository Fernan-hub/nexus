# Nexus

Nexus is a Python framework for analysing electrophysiology data. You describe an experiment as a sequence of steps, and Nexus loads the signals, processes them, computes information-theoretic measures and exports the results.

[![Tests](https://github.com/Fernan-hub/nexus/actions/workflows/tests.yml/badge.svg)](https://github.com/Fernan-hub/nexus/actions/workflows/tests.yml)
![Coverage](coverage.svg)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://fernan-hub.github.io/nexus/)

![Mutual information between four signals in the electromotor demo](demos/electromotor_nmodel_study/output/plots/mutual_information_heatmap.png)

## Why

Analysis scripts tend to mix what the experiment is with how it runs, so each new study starts by copying the last one. Nexus separates the two: the pipeline is fixed, and each step is a strategy you can swap or extend.

| Phase | What it does | Included strategies |
| --- | --- | --- |
| Load | Reads signals and annotates them | CSV, NWB |
| Process | Derives new signals | Band-pass filter, spike extraction, binning, binarization, normalization, standardization, concatenation, repetition |
| Analyse | Computes measures | Entropy, joint entropy, cross-entropy, KL divergence, mutual information, transfer entropy |
| Export | Writes the results | CSV, heat map, connectivity graph |

Nothing is computed until a result is exported. The numerical work is delegated to [Neo](https://neo.readthedocs.io/), [Elephant](https://elephant.readthedocs.io/), [SciPy](https://scipy.org/) and [infomeasure](https://infomeasure.readthedocs.io/).

## Install

Requires Python 3.12 or later and [Poetry](https://python-poetry.org/).

```bash
git clone https://github.com/Fernan-hub/nexus.git
cd nexus
poetry install
```

## Example

This computes the mutual information between every pair of signals in a CSV file and saves it as a heat map.

```python
import quantities as pq

from nexus.analysis.estimators import DiscreteMutualInformationConfig
from nexus.analysis.strategies import MutualInformationStrategy
from nexus.annotation.strategies import GeneratorAnnotator
from nexus.core import Analyzer, NeuroData, ResultsExporter
from nexus.exportation.strategies import HeatMapExporter, HeatMapExporterConfig
from nexus.loading.strategies import CSVLoader, CSVLoaderConfig

# Load: one name per CSV column
data = NeuroData()
names = ({"name": n} for n in ["identical_1", "identical_2", "independent"])
loader = CSVLoader(
    CSVLoaderConfig(
        file_path="demos/mi_validation/input/signals.csv",
        sampling_rate=1 * pq.kHz,
        units=pq.mV,
        delimiter=",",
    )
)
data.load_from_file(loader, GeneratorAnnotator(names, {"name": "unknown"}))

# Analyse
strategy = MutualInformationStrategy(DiscreteMutualInformationConfig())
every_signal = [{}]
result = Analyzer(data).analyze_data(
    strategy, strategy.filter_criteria_type(data_x=every_signal, data_y=every_signal)
)

# Export
ResultsExporter(result).export_result(
    HeatMapExporter(HeatMapExporterConfig(output_file_path="mi.png"))
)
```

## Demos

```bash
poetry run python -m demos.mi_validation.experiment
poetry run python -m demos.electromotor_nmodel_study.experiment
```

- `mi_validation` checks the estimator on signals with a known answer: two identical binary signals and an independent one.
- `electromotor_nmodel_study` runs a functional-connectivity analysis of the electromotor system of weakly electric fish, using synthetic data generated with the electromotor-nmodel simulation.

## Tests

```bash
poetry install --with test
poetry run pytest --cov
```

The suite has unit and integration tests and covers 100% of the measured code.

## Background

Nexus was my final-degree project for the B.Sc. in Computer Science at Universidad Autónoma de Madrid.

## License

[AGPL-3.0](LICENSE)
