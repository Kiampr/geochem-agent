"""Headless end-to-end smoke test for GeochemAgent.

Exercises every public component except the Anthropic LLM call (which
requires an API key and network). The agent loop is replaced by a
deterministic call to the PHREEQC tools so CI can run without a key.

Used by .github/workflows/ci.yml. Run locally with:

    python scripts/smoke_test.py
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402

from geochem_agent.cluster import fit_facies_pipeline, nearest_analogues  # noqa: E402
from geochem_agent.data.bro_ingest import bundled_regional_sample  # noqa: E402
from geochem_agent.report import si_bar_chart  # noqa: E402
from geochem_agent.surrogate.sampler import generate_training_set  # noqa: E402
from geochem_agent.surrogate.trainer import train_surrogate  # noqa: E402
from geochem_agent.transport.coupler import ReactiveTransportSimulator  # noqa: E402
from geochem_agent.transport.fvm import FVMConfig  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s  %(message)s")
log = logging.getLogger("smoke")


def main() -> int:
    t_total = time.perf_counter()

    # ----- 1. Data ingest -----
    log.info("Loading bundled regional BRO sample...")
    records = bundled_regional_sample(n=120, seed=42)
    assert len(records) == 120, "regional sample size mismatch"
    target = records[0]
    log.info("Target well: %s (cluster: TBD)", target.name)

    # ----- 2. Facies clustering -----
    log.info("Fitting facies pipeline...")
    pipeline = fit_facies_pipeline(records)
    label = pipeline.label_for(target)
    log.info("  Silhouette = %.3f, k = %d, target label = %s",
             pipeline.silhouette, pipeline.k, label)
    assert pipeline.silhouette > 0.05, "silhouette too low"

    analogues = nearest_analogues(target, records, pipeline, k=3)
    log.info("  Nearest analogues: %s", [a.record.well_id for a in analogues])

    # ----- 3. Plots -----
    fig = si_bar_chart({"Calcite": 0.4, "Dolomite": -0.3, "Gypsum": -1.2})
    assert fig is not None
    log.info("SI bar chart renders OK.")

    # ----- 4. Surrogate training (tiny dataset, fast) -----
    # Use the analytical fallback to avoid requiring phreeqpython in CI.
    log.info("Generating tiny training set with analytical fallback...")
    ds = generate_training_set(n=1500, backend="analytical", seed=0)
    log.info("  kept %d / %d (failures: %d)",
             ds.inputs.shape[0], ds.failed_mask.size, int(ds.failed_mask.sum()))
    assert ds.inputs.shape[0] >= 1000

    log.info("Training surrogate (short, just to check pipeline)...")
    model, metrics = train_surrogate(
        ds, epochs=20, batch_size=256, lr=2e-3, patience=10, seed=0,
        save_path=ROOT / "data" / "surrogate.pt",
    )
    log.info("  Metrics: %s", metrics.to_dict())

    # ----- 5. Surrogate-driven transport -----
    cfg = FVMConfig(n_cells=80, length_m=20.0, velocity_m_s=2e-5, dispersion_m2_s=1e-7)
    sim = ReactiveTransportSimulator(cfg=cfg, backend="surrogate", surrogate_model=model)
    log.info("Running surrogate transport for 1 simulated hour...")
    res = sim.run(
        initial_Ca_mol_L=1e-3, initial_Mg_mol_L=3e-4, initial_HCO3_mol_L=2.5e-3,
        inlet_Ca_mol_L=1e-3, inlet_Mg_mol_L=3e-4, inlet_HCO3_mol_L=2.5e-3,
        inlet_pCO2_atm=0.1, total_time_s=3600.0,
    )
    assert res.times_s.size > 1
    assert np.isfinite(res.pH_profile).all(), "pH NaN in transport result"
    log.info("  %d equilibrium calls in %.3f s (%.0f calls/s)",
             res.equilibrium_calls, res.wall_time_s,
             res.equilibrium_calls / max(res.wall_time_s, 1e-9))

    log.info("Smoke test passed in %.2f s.", time.perf_counter() - t_total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
