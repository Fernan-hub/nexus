# Nexus

Nexus is a neurocomputation framework that orchestrates electrophysiology study pipelines.

## Pipeline phases

The framework fixes the pipeline to four ordered phases:

1. **Loading** - raw data read from files (CSV, etc.), wrapped in proxies, annotated with metadata
2. **Processing** - new signals derived from existing ones (filtering, spike extraction, etc.)
3. **Analysis** - information-theoretic measures computed over signals (entropy, MI, TE)
4. **Exportation** - results written to files or rendered as plots

## Design principles

- **Lazy evaluation** - nothing is computed until export time
- **Strategy pattern** - new capabilities come from adding strategy classes, not modifying core
- **Thin wrappers** - heavy math is delegated to `elephant`, `infomeasure`, and `scipy`
