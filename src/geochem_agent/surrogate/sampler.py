"""Latin-hypercube sampler + PHREEQC-driven training-data generator.

Input space:
    T   ∈ [10, 80]            °C
    pH  ∈ [5, 9]              -
    Ca  ∈ [1e-4, 1e-1]        mol/L  (sampled in log space)
    Mg  ∈ [1e-4, 1e-1]        mol/L
    HCO3 ∈ [1e-4, 1e-1]       mol/L  (treated as alkalinity)
    pCO2 ∈ [10^-3.5, 10^1]    atm    (sampled in log space)

Targets:
    pH_eq, mu (ionic strength), Ca_eq, Mg_eq, HCO3_eq,
    SI_calcite, SI_dolomite

The PHREEQC backend is used if `phreeqpython` is importable; otherwise a
documented analytical fallback (`analytical_carbonate_equilibrium`) is used
so the prototype is runnable without the C library. The fallback is intended
for smoke-testing the surrogate pipeline end-to-end; for the real benchmark
in the report, use the PHREEQC backend.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import qmc

log = logging.getLogger(__name__)

INPUT_NAMES: tuple[str, ...] = ("T_c", "pH", "log10_Ca", "log10_Mg", "log10_HCO3", "log10_pCO2")
TARGET_NAMES: tuple[str, ...] = (
    "pH_eq",
    "log10_mu",
    "log10_Ca_eq",
    "log10_Mg_eq",
    "log10_HCO3_eq",
    "SI_calcite",
    "SI_dolomite",
)

# Bounds in the order of INPUT_NAMES
INPUT_BOUNDS = np.array(
    [
        [10.0, 80.0],
        [5.0, 9.0],
        [-4.0, -1.0],
        [-4.0, -1.0],
        [-4.0, -1.0],
        [-3.5, 1.0],
    ]
)


@dataclass
class TrainingSet:
    inputs: np.ndarray   # shape (n, 6)
    targets: np.ndarray  # shape (n, 7)
    failed_mask: np.ndarray  # bool array of which rows failed and were dropped

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            inputs=self.inputs,
            targets=self.targets,
            failed_mask=self.failed_mask,
            input_names=np.array(INPUT_NAMES),
            target_names=np.array(TARGET_NAMES),
        )

    @classmethod
    def load(cls, path: str | Path) -> "TrainingSet":
        data = np.load(Path(path))
        return cls(
            inputs=data["inputs"],
            targets=data["targets"],
            failed_mask=data["failed_mask"],
        )


def sample_inputs(n: int, seed: int = 0) -> np.ndarray:
    """Latin-hypercube samples in the input box. Returns shape (n, 6)."""
    sampler = qmc.LatinHypercube(d=6, seed=seed)
    unit = sampler.random(n=n)
    lo = INPUT_BOUNDS[:, 0]
    hi = INPUT_BOUNDS[:, 1]
    return lo + unit * (hi - lo)


def generate_training_set(
    n: int = 20_000,
    backend: str = "auto",
    seed: int = 0,
    progress_every: int = 1000,
) -> TrainingSet:
    """Generate (inputs, targets) for the calcite-dolomite-CO2 equilibrium system.

    backend: 'auto' (try PHREEQC, fall back to analytical), 'phreeqc', or
    'analytical'.
    """
    X = sample_inputs(n, seed=seed)
    Y = np.full((n, len(TARGET_NAMES)), np.nan, dtype=float)
    failed = np.zeros(n, dtype=bool)

    use_phreeqc = backend in ("auto", "phreeqc")
    if use_phreeqc:
        try:
            from geochem_agent.agent.phreeqc_io import equilibrium_state  # noqa: F401
            phreeqc_ok = True
        except ImportError:
            phreeqc_ok = False
            if backend == "phreeqc":
                raise
    else:
        phreeqc_ok = False

    if backend == "analytical":
        phreeqc_ok = False

    for i in range(n):
        T, pH, lCa, lMg, lHCO3, lpCO2 = X[i]
        try:
            if phreeqc_ok:
                from geochem_agent.agent.phreeqc_io import equilibrium_state
                out = equilibrium_state(
                    T_c=T,
                    pH=pH,
                    Ca_mol_L=10**lCa,
                    Mg_mol_L=10**lMg,
                    HCO3_mol_L=10**lHCO3,
                    pCO2_atm=10**lpCO2,
                )
                Y[i] = _flatten_eq_output(out)
            else:
                Y[i] = _flatten_eq_output(
                    analytical_carbonate_equilibrium(
                        T_c=T, pCO2_atm=10**lpCO2,
                        Ca_mol_L=10**lCa, Mg_mol_L=10**lMg,
                        HCO3_mol_L=10**lHCO3,
                    )
                )
        except Exception as exc:
            log.debug("Equilibrium failed at row %d: %s", i, exc)
            failed[i] = True

        if progress_every and (i + 1) % progress_every == 0:
            log.info("Equilibrium %d / %d (%.0f%% failed so far)", i + 1, n,
                     100.0 * failed[: i + 1].mean())

    keep = ~failed
    return TrainingSet(inputs=X[keep], targets=Y[keep], failed_mask=failed)


def _flatten_eq_output(eq: dict) -> np.ndarray:
    return np.array(
        [
            eq["pH"],
            math.log10(max(eq.get("mu", 1e-12), 1e-12)),
            math.log10(max(eq["Ca_eq"], 1e-12)),
            math.log10(max(eq["Mg_eq"], 1e-12)),
            math.log10(max(eq["HCO3_eq"], 1e-12)),
            eq["SI"].get("Calcite", float("nan")),
            eq["SI"].get("Dolomite", float("nan")),
        ],
        dtype=float,
    )


# ---------------------------------------------------------------------------
# Analytical fallback equilibrium
# ---------------------------------------------------------------------------

def analytical_carbonate_equilibrium(
    T_c: float,
    pCO2_atm: float,
    Ca_mol_L: float,
    Mg_mol_L: float,
    HCO3_mol_L: float,
) -> dict:
    """Closed-form approximation of the open-system CaCO3 - CO2 - H2O equilibrium.

    Uses Henry's law for CO2(aq) at temperature T, the carbonate equilibria
    K1 and K2 (Plummer & Busenberg 1982 polynomials), and Kc (calcite) /
    Kdol (dolomite, ordered) at 25°C with simple van't Hoff correction.

    This is *not* a substitute for PHREEQC — activity coefficients are set
    to 1 (ideal solution), ion pairing is ignored, and only the dominant
    carbonate equilibria are considered. Suitable for smoke-testing the
    surrogate pipeline; quantitative results require the real backend.
    """
    T = T_c + 273.15

    # Temperature-dependent constants (log10)
    log_K_H = (
        108.3865 + 0.01985076 * T - 6919.53 / T
        - 40.45154 * math.log10(T) + 669365.0 / (T * T)
    )  # mol/(L·atm); from Plummer & Busenberg-style polynomial (sign convention K_H = [CO2(aq)] / pCO2)
    K_H = 10 ** (-log_K_H)

    log_K1 = -356.3094 - 0.06091964 * T + 21834.37 / T \
        + 126.8339 * math.log10(T) - 1684915.0 / (T * T)
    K1 = 10 ** log_K1

    log_K2 = -107.8871 - 0.03252849 * T + 5151.79 / T \
        + 38.92561 * math.log10(T) - 563713.9 / (T * T)
    K2 = 10 ** log_K2

    # Calcite K_sp (Plummer & Busenberg 1982)
    log_K_calcite = -171.9065 - 0.077993 * T + 2839.319 / T \
        + 71.595 * math.log10(T)
    K_calcite = 10 ** log_K_calcite

    # Dolomite ordered (rough)
    log_K_dolomite = -17.09  # at 25C; flat with T as a coarse approximation
    K_dolomite = 10 ** log_K_dolomite

    # CO2(aq) from Henry's law
    co2_aq = K_H * pCO2_atm

    # Solve for [H+] in open-CO2 system charge balance:
    # 2[Ca] + 2[Mg] + [H+] = [HCO3-] + 2[CO3-2] + [OH-] + correction
    # With imposed HCO3 we instead use HCO3 directly.
    HCO3 = HCO3_mol_L
    H = co2_aq * K1 / HCO3 if HCO3 > 0 else 1e-7
    H = max(H, 1e-14)
    pH = -math.log10(H)
    CO3 = K2 * HCO3 / H

    # Saturation indices
    SI_calcite = math.log10(max(Ca_mol_L * CO3 / K_calcite, 1e-30))
    SI_dolomite = math.log10(
        max(Ca_mol_L * Mg_mol_L * CO3 ** 2 / K_dolomite, 1e-30)
    )

    # Ionic strength (very rough)
    mu = 0.5 * (4 * Ca_mol_L + 4 * Mg_mol_L + HCO3 + 4 * CO3 + H)

    return {
        "pH": pH,
        "mu": mu,
        "Ca_eq": Ca_mol_L,  # no precipitation modeled in this fallback
        "Mg_eq": Mg_mol_L,
        "HCO3_eq": HCO3,
        "SI": {"Calcite": SI_calcite, "Dolomite": SI_dolomite},
    }
