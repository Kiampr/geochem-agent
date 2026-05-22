"""GeochemAgent Streamlit dashboard.

4-tab UI:
  * Tab 1 — Context: UMAP scatter, nearest analogues, facies label
  * Tab 2 — Characterize: trigger the LLM agent, live tool log, plots, narrative
  * Tab 3 — Forecast: sliders for CO2 injection, surrogate-driven transport
  * Tab 4 — Benchmark: surrogate-vs-PHREEQC speedup and accuracy

Run with: streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Make `src/` importable when running via `streamlit run`
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from geochem_agent.cluster import (  # noqa: E402
    FaciesPipeline,
    fit_facies_pipeline,
    make_umap_figure,
    nearest_analogues,
)
from geochem_agent.data import bundled_regional_sample, fetch_target_well  # noqa: F401, E402
from geochem_agent.data.bro_ingest import bundled_regional_sample  # noqa: E402
from geochem_agent.report import (  # noqa: E402
    breakthrough_plot,
    piper_diagram,
    si_bar_chart,
    stiff_diagram,
)
from geochem_agent.surrogate.benchmark import BenchmarkSettings, run_benchmark  # noqa: E402
from geochem_agent.surrogate.trainer import load_surrogate  # noqa: E402
from geochem_agent.transport.coupler import ReactiveTransportSimulator  # noqa: E402
from geochem_agent.transport.fvm import FVMConfig  # noqa: E402

SURROGATE_PATH = ROOT / "data" / "surrogate.pt"

st.set_page_config(page_title="GeochemAgent", layout="wide")
st.title("GeochemAgent — agentic geochemical characterization")
st.caption(
    "Regional facies clustering + LLM-orchestrated PHREEQC characterization + "
    "ML-surrogate reactive-transport forecasting, on Dutch BRO open data."
)


# ---------------------------------------------------------------------------
# Cached fixtures
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def _load_regional_sample():
    return bundled_regional_sample(n=120, seed=42)


@st.cache_resource(show_spinner="Fitting facies pipeline...")
def _fit_pipeline(records):
    return fit_facies_pipeline(records)


@st.cache_resource(show_spinner=False)
def _load_surrogate_safe():
    if not SURROGATE_PATH.exists():
        return None
    try:
        return load_surrogate(SURROGATE_PATH)
    except Exception as exc:
        st.warning(f"Failed to load surrogate from {SURROGATE_PATH}: {exc}")
        return None


regional = _load_regional_sample()
pipeline = _fit_pipeline(regional)
target = regional[0]  # the Utrecht-Calcareous-A well bundled at index 0


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.subheader("Target sample")
    st.write(f"**{target.name}** ({target.well_id})")
    st.write(f"Depth: {target.depth_m:.1f} m  |  T: {target.temperature_c:.1f}°C  |  pH: {target.pH:.2f}")
    st.write(
        f"Ca: {target.Ca_mg_L:.0f} mg/L  |  HCO₃: {target.HCO3_mg_L:.0f} mg/L  |  "
        f"Cl: {target.Cl_mg_L:.0f} mg/L"
    )
    st.divider()
    st.subheader("Configuration")
    st.write(f"Regional sample size: **{len(regional)}** wells")
    st.write(f"Clusters (silhouette = {pipeline.silhouette:.2f}): **{pipeline.k}**")
    st.write(
        "ANTHROPIC_API_KEY: "
        + ("✅ set" if os.environ.get("ANTHROPIC_API_KEY") else "❌ missing")
    )
    surrogate = _load_surrogate_safe()
    st.write(
        "Trained surrogate: "
        + (f"✅ loaded ({SURROGATE_PATH.name})" if surrogate else "❌ not found")
    )


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_ctx, tab_char, tab_fore, tab_bench = st.tabs(
    ["1. Context", "2. Characterize", "3. Forecast", "4. Benchmark"]
)


# ----- Tab 1: Context -----
with tab_ctx:
    st.subheader("Regional hydrochemical context")
    col1, col2 = st.columns([2, 1])
    with col1:
        st.pyplot(make_umap_figure(regional, pipeline, target=target))
    with col2:
        st.markdown("**Target facies label**")
        st.success(pipeline.label_for(target))
        st.markdown("**Nearest analogues**")
        analogues = nearest_analogues(target, regional, pipeline, k=3)
        for a in analogues:
            st.write(
                f"- `{a.record.well_id}` — *{pipeline.label_for(a.record)}*  "
                f"(d = {a.distance:.2f})"
            )
        st.markdown("**Piper diagram**")
        st.pyplot(piper_diagram(regional, target=target))


# ----- Tab 2: Characterize -----
with tab_char:
    st.subheader("Agent-driven PHREEQC characterization")
    st.write(
        "Click **Run agent** to invoke the LLM orchestrator. It will call PHREEQC "
        "tools (QC, database selection, speciation, CO₂ what-if) and produce a written "
        "report. Requires `ANTHROPIC_API_KEY`."
    )
    if st.button("Run agent", type="primary"):
        if not os.environ.get("ANTHROPIC_API_KEY"):
            st.error("Set ANTHROPIC_API_KEY in your .env file first.")
        else:
            from geochem_agent.agent import GeochemOrchestrator

            log_box = st.expander("Live agent log", expanded=True)
            events: list[dict] = []

            def _log(evt):
                events.append(evt)
                with log_box:
                    if evt["type"] == "tool_use":
                        st.write(f"🔧 **{evt['name']}**({evt['args']})")
                    elif evt["type"] == "tool_result":
                        st.write(f"↩️ `{evt['name']}` → keys: {list(evt['result'].keys())[:6]}")
                    elif evt["type"] == "stop":
                        st.write(f"⏹ stop_reason={evt['reason']}  (iteration {evt['iteration']})")

            orch = GeochemOrchestrator()
            analogues = nearest_analogues(target, regional, pipeline, k=3)
            result = orch.run(
                record=target,
                facies_label=pipeline.label_for(target),
                facies_distance=0.0,
                analogue_names=[a.record.well_id for a in analogues],
                on_event=_log,
            )
            st.session_state["agent_result"] = result

    if "agent_result" in st.session_state:
        res = st.session_state["agent_result"]
        st.markdown("### Report")
        st.markdown(res.report_markdown)

        if "last_speciation" in res.state:
            st.markdown("### Saturation indices")
            si = res.state["last_speciation"].get("saturation_indices", {})
            if si:
                st.pyplot(si_bar_chart(si))

        st.markdown("### Stiff diagram")
        st.pyplot(stiff_diagram(target))


# ----- Tab 3: Forecast -----
with tab_fore:
    st.subheader("Surrogate-accelerated CO₂ what-if (1D column)")
    if surrogate is None:
        st.warning(
            "No trained surrogate found. Run `python scripts/smoke_test.py` "
            "or call `train_surrogate(...)` and save to "
            f"`{SURROGATE_PATH.relative_to(ROOT)}`."
        )
    else:
        col1, col2, col3 = st.columns(3)
        with col1:
            pCO2 = st.slider("Inlet pCO₂ (atm)", 0.001, 1.0, 0.10, 0.01)
        with col2:
            v_md = st.slider("Pore velocity (m/day)", 0.1, 5.0, 1.0, 0.1)
        with col3:
            t_h = st.slider("Simulation time (hours)", 1.0, 48.0, 12.0, 1.0)

        cfg = FVMConfig(
            n_cells=200,
            length_m=50.0,
            velocity_m_s=v_md / 86400.0,
            dispersion_m2_s=1e-7,
        )
        sim = ReactiveTransportSimulator(
            cfg=cfg, backend="surrogate", surrogate_model=surrogate
        )
        with st.spinner("Running surrogate-driven reactive transport..."):
            tr = sim.run(
                initial_Ca_mol_L=1.0e-3, initial_Mg_mol_L=3.0e-4, initial_HCO3_mol_L=2.5e-3,
                inlet_Ca_mol_L=1.0e-3, inlet_Mg_mol_L=3.0e-4, inlet_HCO3_mol_L=2.5e-3,
                inlet_pCO2_atm=pCO2,
                total_time_s=t_h * 3600.0,
            )
        bt = tr.breakthrough_outlet()
        st.pyplot(
            breakthrough_plot(
                times_s=tr.times_s,
                concentrations={
                    "Ca²⁺ (mol/L)": bt["Ca"],
                    "HCO₃⁻ (mol/L)": bt["HCO3"],
                },
                title=f"Outlet breakthrough — pCO₂={pCO2:.3f} atm, v={v_md:.2f} m/day",
            )
        )
        st.write(
            f"Final outlet pH: **{bt['pH'][-1]:.2f}**  |  "
            f"Equilibrium calls: **{tr.equilibrium_calls:,}**  |  "
            f"Wall time: **{tr.wall_time_s:.2f} s**"
        )


# ----- Tab 4: Benchmark -----
with tab_bench:
    st.subheader("Surrogate vs full PHREEQC")
    if surrogate is None:
        st.warning("Train the surrogate first (see Tab 3 message).")
    else:
        skip_phreeqc = st.checkbox(
            "Skip PHREEQC (faster, surrogate timing only)", value=True
        )
        if st.button("Run benchmark"):
            with st.spinner("Running benchmark — PHREEQC backend may take a few minutes..."):
                result = run_benchmark(
                    surrogate, settings=BenchmarkSettings(), skip_phreeqc=skip_phreeqc
                )
            st.json(result)
