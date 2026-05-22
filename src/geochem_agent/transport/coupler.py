"""Operator-split reactive transport: explicit advection-dispersion ⇒ equilibrium.

Each time step does:
   1. Advection-dispersion step for [Ca, Mg, HCO3] using `fvm.advection_dispersion_step`.
   2. Per-cell equilibrium step using either the trained surrogate (fast)
      or PHREEQC (reference, slow). The equilibrium step assumes the cell
      is exposed to the imposed pCO2 (which can vary in space) and returns
      updated pH, ionic strength, Ca/Mg/HCO3, and SI for calcite & dolomite.

We deliberately keep the chemistry simple — open-system carbonate
equilibrium — because the goal is to demonstrate the surrogate-vs-PHREEQC
benchmark cleanly. Production reactive transport would add advection of
all elements, sorption, and explicit precipitation/dissolution mass
transfer; the same operator-split scaffold accommodates that.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from geochem_agent.surrogate.model import target_index
from geochem_agent.transport.fvm import FVMConfig, advection_dispersion_step


@dataclass
class TransportResult:
    times_s: np.ndarray            # shape (n_save,)
    Ca_profile: np.ndarray         # shape (n_save, n_cells)
    Mg_profile: np.ndarray
    HCO3_profile: np.ndarray
    pH_profile: np.ndarray
    SI_calcite_profile: np.ndarray
    SI_dolomite_profile: np.ndarray
    backend: str = ""
    wall_time_s: float = 0.0
    equilibrium_calls: int = 0
    extras: dict = field(default_factory=dict)

    def breakthrough_outlet(self) -> dict[str, np.ndarray]:
        return {
            "Ca": self.Ca_profile[:, -1],
            "Mg": self.Mg_profile[:, -1],
            "HCO3": self.HCO3_profile[:, -1],
            "pH": self.pH_profile[:, -1],
        }


@dataclass
class ReactiveTransportSimulator:
    """Run 1D reactive transport with a pluggable equilibrium backend."""

    cfg: FVMConfig
    backend: str = "surrogate"     # 'surrogate' or 'phreeqc'
    surrogate_model: object | None = None
    pCO2_profile_atm: np.ndarray | None = None  # per-cell; if None, uniform 0.05 atm
    initial_pH: float = 7.3
    initial_temperature_c: float = 11.6

    def run(
        self,
        initial_Ca_mol_L: float,
        initial_Mg_mol_L: float,
        initial_HCO3_mol_L: float,
        inlet_Ca_mol_L: float,
        inlet_Mg_mol_L: float,
        inlet_HCO3_mol_L: float,
        inlet_pCO2_atm: float,
        total_time_s: float,
        dt_s: float | None = None,
        n_save: int = 50,
    ) -> TransportResult:
        n = self.cfg.n_cells
        if dt_s is None:
            dt_s = self.cfg.stable_dt(safety=0.4)
        n_steps = max(1, int(np.ceil(total_time_s / dt_s)))
        dt_s = total_time_s / n_steps

        Ca = np.full(n, initial_Ca_mol_L)
        Mg = np.full(n, initial_Mg_mol_L)
        HCO3 = np.full(n, initial_HCO3_mol_L)

        if self.pCO2_profile_atm is None:
            pCO2 = np.full(n, inlet_pCO2_atm)
        else:
            pCO2 = self.pCO2_profile_atm.copy()

        save_every = max(1, n_steps // n_save)
        times = []
        Ca_hist, Mg_hist, HCO3_hist = [], [], []
        pH_hist, SIc_hist, SId_hist = [], [], []
        eq_calls = 0
        t0 = time.perf_counter()

        for step in range(n_steps + 1):
            if step % save_every == 0 or step == n_steps:
                pH, sic, sid = self._equilibrate_profile(
                    Ca, Mg, HCO3, pCO2, eq_calls_inc=False
                )
                times.append(step * dt_s)
                Ca_hist.append(Ca.copy())
                Mg_hist.append(Mg.copy())
                HCO3_hist.append(HCO3.copy())
                pH_hist.append(pH)
                SIc_hist.append(sic)
                SId_hist.append(sid)
            if step == n_steps:
                break

            # Transport step (vectorized over 3 species)
            stacked = np.vstack([Ca, Mg, HCO3])
            inlet = np.array([inlet_Ca_mol_L, inlet_Mg_mol_L, inlet_HCO3_mol_L])
            stacked = advection_dispersion_step(stacked, self.cfg, dt_s, inlet)
            Ca, Mg, HCO3 = stacked[0], stacked[1], stacked[2]

            # Equilibrium step (per cell, vectorized in the surrogate backend)
            Ca, Mg, HCO3, _, _, _ = self._equilibrate_profile_update(Ca, Mg, HCO3, pCO2)
            eq_calls += n

        wall = time.perf_counter() - t0
        return TransportResult(
            times_s=np.array(times),
            Ca_profile=np.array(Ca_hist),
            Mg_profile=np.array(Mg_hist),
            HCO3_profile=np.array(HCO3_hist),
            pH_profile=np.array(pH_hist),
            SI_calcite_profile=np.array(SIc_hist),
            SI_dolomite_profile=np.array(SId_hist),
            backend=self.backend,
            wall_time_s=wall,
            equilibrium_calls=eq_calls,
        )

    # ------------------------------------------------------------------
    # Equilibrium dispatch
    # ------------------------------------------------------------------

    def _equilibrate_profile(self, Ca, Mg, HCO3, pCO2, eq_calls_inc=True):
        """Read-only equilibrium evaluation (returns pH and SI but doesn't update conc)."""
        Ca_eq, Mg_eq, HCO3_eq, pH, sic, sid = self._equilibrate_profile_update(
            Ca, Mg, HCO3, pCO2
        )
        return pH, sic, sid

    def _equilibrate_profile_update(self, Ca, Mg, HCO3, pCO2):
        T = self.initial_temperature_c
        pH_in = self.initial_pH
        n = Ca.shape[0]
        if self.backend == "surrogate":
            if self.surrogate_model is None:
                raise RuntimeError("surrogate_model is required for backend='surrogate'.")
            X = np.stack(
                [
                    np.full(n, T),
                    np.full(n, pH_in),
                    np.log10(np.maximum(Ca, 1e-12)),
                    np.log10(np.maximum(Mg, 1e-12)),
                    np.log10(np.maximum(HCO3, 1e-12)),
                    np.log10(np.maximum(pCO2, 1e-12)),
                ],
                axis=1,
            )
            Y = self.surrogate_model.predict_numpy(X)
            pH_out = Y[:, target_index("pH_eq")]
            Ca_new = 10 ** Y[:, target_index("log10_Ca_eq")]
            Mg_new = 10 ** Y[:, target_index("log10_Mg_eq")]
            HCO3_new = 10 ** Y[:, target_index("log10_HCO3_eq")]
            sic = Y[:, target_index("SI_calcite")]
            sid = Y[:, target_index("SI_dolomite")]
        elif self.backend == "phreeqc":
            from geochem_agent.agent.phreeqc_io import equilibrium_state
            pH_out = np.empty(n)
            Ca_new = Ca.copy()
            Mg_new = Mg.copy()
            HCO3_new = HCO3.copy()
            sic = np.empty(n)
            sid = np.empty(n)
            for j in range(n):
                try:
                    out = equilibrium_state(
                        T_c=T, pH=pH_in,
                        Ca_mol_L=float(max(Ca[j], 1e-12)),
                        Mg_mol_L=float(max(Mg[j], 1e-12)),
                        HCO3_mol_L=float(max(HCO3[j], 1e-12)),
                        pCO2_atm=float(max(pCO2[j], 1e-12)),
                    )
                    pH_out[j] = out["pH"]
                    Ca_new[j] = out["Ca_eq"]
                    Mg_new[j] = out["Mg_eq"]
                    HCO3_new[j] = out["HCO3_eq"]
                    sic[j] = out["SI"].get("Calcite", float("nan"))
                    sid[j] = out["SI"].get("Dolomite", float("nan"))
                except Exception:
                    pH_out[j] = pH_in
                    sic[j] = float("nan")
                    sid[j] = float("nan")
        else:
            raise ValueError(f"Unknown backend '{self.backend}'.")
        return Ca_new, Mg_new, HCO3_new, pH_out, sic, sid
