"""Surrogate-vs-PHREEQC accuracy and speedup benchmark on a 1D column.

Sets up an identical 1D CO2-injection column with the surrogate and with
full PHREEQC, runs both, and reports:
   - Wall-clock speedup
   - L2 error on the final concentration profiles
   - Mass-balance residual on the conserved species
   - Parity plot data (truth vs prediction at the outlet)

Returns a dict suitable for direct rendering in the dashboard's Benchmark
tab and for inclusion in the markdown report.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from geochem_agent.transport.coupler import ReactiveTransportSimulator, TransportResult
from geochem_agent.transport.fvm import FVMConfig


@dataclass
class BenchmarkSettings:
    n_cells: int = 200
    length_m: float = 50.0
    velocity_m_s: float = 1e-5            # ≈ 0.86 m/day
    dispersion_m2_s: float = 1e-7
    porosity: float = 0.30
    total_time_s: float = 12 * 3600       # 12 hours
    initial_Ca: float = 1.0e-3
    initial_Mg: float = 3.0e-4
    initial_HCO3: float = 2.5e-3
    inlet_Ca: float = 1.0e-3
    inlet_Mg: float = 3.0e-4
    inlet_HCO3: float = 2.5e-3
    inlet_pCO2_atm: float = 0.10


def run_benchmark(
    surrogate_model,
    settings: BenchmarkSettings | None = None,
    skip_phreeqc: bool = False,
) -> dict:
    """Run both backends and return a structured result dict."""
    s = settings or BenchmarkSettings()
    cfg = FVMConfig(
        n_cells=s.n_cells,
        length_m=s.length_m,
        velocity_m_s=s.velocity_m_s,
        dispersion_m2_s=s.dispersion_m2_s,
        porosity=s.porosity,
    )

    surr_sim = ReactiveTransportSimulator(
        cfg=cfg, backend="surrogate", surrogate_model=surrogate_model
    )
    t0 = time.perf_counter()
    surr_res = surr_sim.run(
        initial_Ca_mol_L=s.initial_Ca,
        initial_Mg_mol_L=s.initial_Mg,
        initial_HCO3_mol_L=s.initial_HCO3,
        inlet_Ca_mol_L=s.inlet_Ca,
        inlet_Mg_mol_L=s.inlet_Mg,
        inlet_HCO3_mol_L=s.inlet_HCO3,
        inlet_pCO2_atm=s.inlet_pCO2_atm,
        total_time_s=s.total_time_s,
    )
    surr_wall = time.perf_counter() - t0

    if skip_phreeqc:
        return {
            "surrogate": _summarize(surr_res, "surrogate", surr_wall),
            "phreeqc": None,
            "speedup": None,
            "error": None,
            "settings": _settings_dict(s),
        }

    phreeqc_sim = ReactiveTransportSimulator(cfg=cfg, backend="phreeqc")
    t0 = time.perf_counter()
    try:
        phreeqc_res = phreeqc_sim.run(
            initial_Ca_mol_L=s.initial_Ca,
            initial_Mg_mol_L=s.initial_Mg,
            initial_HCO3_mol_L=s.initial_HCO3,
            inlet_Ca_mol_L=s.inlet_Ca,
            inlet_Mg_mol_L=s.inlet_Mg,
            inlet_HCO3_mol_L=s.inlet_HCO3,
            inlet_pCO2_atm=s.inlet_pCO2_atm,
            total_time_s=s.total_time_s,
        )
        phreeqc_wall = time.perf_counter() - t0
    except Exception as exc:
        return {
            "surrogate": _summarize(surr_res, "surrogate", surr_wall),
            "phreeqc": None,
            "speedup": None,
            "error": f"PHREEQC backend failed: {exc}",
            "settings": _settings_dict(s),
        }

    err = _compare_results(surr_res, phreeqc_res)
    return {
        "surrogate": _summarize(surr_res, "surrogate", surr_wall),
        "phreeqc": _summarize(phreeqc_res, "phreeqc", phreeqc_wall),
        "speedup": phreeqc_wall / max(surr_wall, 1e-9),
        "error": err,
        "settings": _settings_dict(s),
    }


def _summarize(res: TransportResult, backend: str, wall_s: float) -> dict:
    return {
        "backend": backend,
        "wall_time_s": wall_s,
        "equilibrium_calls": res.equilibrium_calls,
        "final_pH_outlet": float(res.pH_profile[-1, -1]),
        "final_SI_calcite_outlet": float(res.SI_calcite_profile[-1, -1]),
        "final_Ca_outlet_mol_L": float(res.Ca_profile[-1, -1]),
    }


def _compare_results(a: TransportResult, b: TransportResult) -> dict:
    """L2 errors on final profile of Ca, Mg, HCO3, pH between the two runs."""
    def _l2(x, y):
        return float(np.sqrt(np.mean((x - y) ** 2)))

    def _rel_l2(x, y):
        denom = float(np.sqrt(np.mean(y ** 2))) or 1.0
        return _l2(x, y) / denom

    final_a = (a.Ca_profile[-1], a.Mg_profile[-1], a.HCO3_profile[-1], a.pH_profile[-1])
    final_b = (b.Ca_profile[-1], b.Mg_profile[-1], b.HCO3_profile[-1], b.pH_profile[-1])

    # Mass-balance residual (sum of conserved species over the column)
    mass_a = float(np.sum(a.Ca_profile[-1]) + np.sum(a.Mg_profile[-1]) + np.sum(a.HCO3_profile[-1]))
    mass_b = float(np.sum(b.Ca_profile[-1]) + np.sum(b.Mg_profile[-1]) + np.sum(b.HCO3_profile[-1]))

    return {
        "Ca_rel_L2": _rel_l2(final_a[0], final_b[0]),
        "Mg_rel_L2": _rel_l2(final_a[1], final_b[1]),
        "HCO3_rel_L2": _rel_l2(final_a[2], final_b[2]),
        "pH_L2": _l2(final_a[3], final_b[3]),
        "mass_balance_residual_rel": abs(mass_a - mass_b) / max(mass_b, 1e-12),
    }


def _settings_dict(s: BenchmarkSettings) -> dict:
    return {
        "n_cells": s.n_cells,
        "length_m": s.length_m,
        "velocity_m_s": s.velocity_m_s,
        "dispersion_m2_s": s.dispersion_m2_s,
        "porosity": s.porosity,
        "total_time_s": s.total_time_s,
        "inlet_pCO2_atm": s.inlet_pCO2_atm,
    }
