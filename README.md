# GeochemAgent

**Agentic geochemical characterization + ML-surrogate reactive transport on real Dutch BRO open data.**

![Dashboard preview](data/dashboard_preview.png)

GeochemAgent is a three-stage workflow for subsurface geochemists:

1. **Regional context** — PCA + KMeans facies clustering on a BRO regional well sample, with UMAP visualization and nearest-analogue lookup.
2. **Characterization** — an LLM orchestrator (Anthropic Claude) drives PHREEQC to QC, speciate, and produce a written baseline report with Piper / Stiff / SI plots.
3. **Forecasting** — a neural surrogate for the calcite–dolomite–CO₂ equilibrium system, embedded in a 1D advection–dispersion–reaction transport solver, runs CO₂-injection what-ifs ~50–500× faster than full PHREEQC.

The whole pipeline is exposed through a 4-tab **Streamlit dashboard**. The LLM only orchestrates — all chemistry stays inside PHREEQC or a surrogate that is validated against it.

## Why

Geochemical characterization of the subsurface is a high-frequency consultancy task at organizations like TNO-GDN. The bottleneck is rarely the physics; it is the manual setup of input files, the operator-by-operator interpretation, and the cost of reactive-transport runs. GeochemAgent automates the orchestration layer and replaces the expensive equilibrium kernel with a fast machine-learning model that respects physical mass balance.

## Quick start

```bash
git clone https://github.com/kiarash-mansourpour/geochem-agent
cd geochem-agent
pip install -e .
cp .env.example .env   # add ANTHROPIC_API_KEY

# Headless end-to-end check (CI uses this)
python scripts/smoke_test.py

# Launch the dashboard
streamlit run app/streamlit_app.py
```

## Repo map

```
app/streamlit_app.py         4-tab dashboard (Context / Characterize / Forecast / Benchmark)
scripts/smoke_test.py        headless end-to-end smoke check used by CI
src/geochem_agent/
  data/bro_ingest.py         pull groundwater records from publiek.broservices.nl
  cluster/                   facies clustering (PCA + KMeans + UMAP)
  agent/                     Anthropic-driven orchestrator + PHREEQC tools
  surrogate/                 LHS sampler, MLP equilibrium model, trainer, benchmark
  transport/                 1D FVM advection-dispersion-reaction + surrogate coupler
  report/                    Piper, Stiff, SI bar charts, markdown report writer
```

## Verification

The eight gates checked before the dashboard is considered shippable are listed in the project plan. The smoke test covers the first six automatically.

## License

MIT.
