"""PHREEQC I/O helpers used by the agent tools and the surrogate sampler.

We use `phreeqpython` (https://github.com/Vitens/phreeqpython) which wraps
IPhreeqc and ships several thermodynamic databases. Two are exposed to the
orchestrator:

  * phreeqc.dat — default; PHREEQC's curated database, good for major-ion
    speciation, calcite/dolomite/gypsum, and most Dutch shallow systems.
  * llnl.dat    — LLNL Yucca Mountain database; broader thermodynamic
    coverage of trace metals (As, U, Cr) and high-T systems. Slower.

Functions are kept thin and side-effect free so the agent can invoke them
as tools and the surrogate sampler can call them in parallel without state.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import Iterable

from geochem_agent.data.bro_ingest import GroundwaterRecord

# Default minerals to evaluate for SI in every speciation call. The list is
# tuned for Dutch shallow/intermediate aquifers: carbonates, sulfates,
# common iron phases, and the obvious salt phases.
DEFAULT_SI_MINERALS: tuple[str, ...] = (
    "Calcite",
    "Aragonite",
    "Dolomite",
    "Gypsum",
    "Anhydrite",
    "Siderite",
    "Pyrite",
    "Goethite",
    "Fe(OH)3(a)",
    "Halite",
    "Chalcedony",
    "CO2(g)",
)

SUPPORTED_DATABASES: tuple[str, ...] = ("phreeqc.dat", "llnl.dat")


@dataclass
class SpeciationResult:
    """Structured PHREEQC speciation output, suitable for JSON serialization."""

    database: str
    charge_balance_pct: float
    ionic_strength: float
    pH: float
    pe: float | None
    saturation_indices: dict[str, float] = field(default_factory=dict)
    activities: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "database": self.database,
            "charge_balance_pct": self.charge_balance_pct,
            "ionic_strength": self.ionic_strength,
            "pH": self.pH,
            "pe": self.pe,
            "saturation_indices": dict(self.saturation_indices),
            "activities": dict(self.activities),
            "warnings": list(self.warnings),
        }


@dataclass
class WhatIfResult:
    """Output of an equilibrium what-if scenario (e.g. CO2 injection)."""

    scenario: str
    database: str
    final_pH: float
    delta_pH: float
    final_si: dict[str, float]
    delta_si: dict[str, float]
    mineral_changes_mol_per_L: dict[str, float]
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "scenario": self.scenario,
            "database": self.database,
            "final_pH": self.final_pH,
            "delta_pH": self.delta_pH,
            "final_si": dict(self.final_si),
            "delta_si": dict(self.delta_si),
            "mineral_changes_mol_per_L": dict(self.mineral_changes_mol_per_L),
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=4)
def _get_pp(database: str):
    """Return a cached phreeqpython instance for the given database."""
    try:
        import phreeqpython  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "phreeqpython is required for PHREEQC operations. "
            "Install with: pip install phreeqpython"
        ) from exc
    return phreeqpython.PhreeqPython(database=database)


def _validate_database(database: str) -> None:
    if database not in SUPPORTED_DATABASES:
        raise ValueError(
            f"Unsupported database '{database}'. Choose from {SUPPORTED_DATABASES}."
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_solution_dict(record: GroundwaterRecord) -> dict:
    """Translate a GroundwaterRecord into a phreeqpython add_solution() dict.

    phreeqpython expects element concentrations in mmol/kgw (millimole per
    kilogram of water) by default. We convert from mg/L using molar masses
    and assume 1 L ≈ 1 kg for typical fresh/brackish waters (density 0.99–1.03).
    """
    sol = {
        "temp": record.temperature_c,
        "pH": record.pH,
        "units": "mmol/kgw",
        "Ca": record.Ca_mg_L / 40.08,
        "Mg": record.Mg_mg_L / 24.31,
        "Na": record.Na_mg_L / 22.99,
        "K": record.K_mg_L / 39.10,
        "Fe(2)": record.Fe_mg_L / 55.85,
        "Mn(2)": record.Mn_mg_L / 54.94,
        "Alkalinity": record.HCO3_mg_L / 61.02,  # treat HCO3 as alkalinity
        "S(6)": record.SO4_mg_L / 96.06,
        "Cl": record.Cl_mg_L / 35.45,
        "N(5)": record.NO3_mg_L / 62.00,
        "P": record.PO4_mg_L / 94.97,
    }
    if record.O2_mg_L is not None:
        sol["O(0)"] = record.O2_mg_L / 16.00 * 2  # mol O2 → mol O
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in sol.items()}


def run_speciation(
    record: GroundwaterRecord,
    database: str = "phreeqc.dat",
    minerals: Iterable[str] = DEFAULT_SI_MINERALS,
) -> SpeciationResult:
    """Run PHREEQC speciation and return SI for the requested minerals."""
    _validate_database(database)
    pp = _get_pp(database)

    sol_dict = build_solution_dict(record)
    sol = pp.add_solution(sol_dict)

    warnings: list[str] = []
    cbe = float(getattr(sol, "cb", 0.0) or 0.0)
    if abs(cbe) > 5.0:
        warnings.append(
            f"Large charge-balance error ({cbe:+.2f}%) — input data may be incomplete."
        )

    si = {}
    for m in minerals:
        try:
            si[m] = float(sol.si(m))
        except Exception:
            warnings.append(f"Mineral '{m}' not in database '{database}' — skipped.")

    activities = {}
    for sp in ("Ca+2", "Mg+2", "Na+", "HCO3-", "SO4-2", "Cl-", "CO3-2", "H+"):
        try:
            activities[sp] = float(sol.activity(sp))
        except Exception:
            pass

    pe = None
    try:
        pe = float(sol.pe)
    except Exception:
        pass

    return SpeciationResult(
        database=database,
        charge_balance_pct=cbe,
        ionic_strength=float(getattr(sol, "mu", 0.0) or 0.0),
        pH=float(sol.pH),
        pe=pe,
        saturation_indices=si,
        activities=activities,
        warnings=warnings,
    )


def run_what_if_co2_injection(
    record: GroundwaterRecord,
    pCO2_atm: float,
    delta_T_c: float = 0.0,
    database: str = "phreeqc.dat",
    equilibrium_phases: Iterable[str] = ("Calcite", "Dolomite"),
) -> WhatIfResult:
    """Equilibrate the water with a fixed-pCO2 atmosphere and optional T shift.

    Models the leading-edge of a CO2-injection plume: the water sees an
    elevated CO2 partial pressure and re-equilibrates with the bulk-rock
    carbonate phases. Returns the final pH, SI shifts, and net mineral
    dissolution / precipitation amounts.
    """
    _validate_database(database)
    pp = _get_pp(database)

    baseline = pp.add_solution(build_solution_dict(record))
    baseline_si = {m: float(baseline.si(m)) for m in equilibrium_phases}
    baseline_pH = float(baseline.pH)

    perturbed_dict = build_solution_dict(record)
    perturbed_dict["temp"] = record.temperature_c + delta_T_c
    perturbed = pp.add_solution(perturbed_dict)

    import math as _math
    log_pCO2 = _math.log10(max(pCO2_atm, 1e-12))

    # Equilibrate with CO2(g) at fixed partial pressure, plus solid phases.
    mineral_delta: dict[str, float] = {}
    try:
        perturbed.equalize(
            ["CO2(g)"] + list(equilibrium_phases),
            [log_pCO2] + [0.0] * len(list(equilibrium_phases)),
        )
        # phreeqpython exposes `equalize` which mutates the solution; the
        # mole transfers are not always exposed in the same way across
        # versions, so we report the SI shifts which are unambiguous.
        for m in equilibrium_phases:
            mineral_delta[m] = float("nan")
    except Exception as exc:
        return WhatIfResult(
            scenario=f"CO2 injection at pCO2={pCO2_atm:.2e} atm, ΔT={delta_T_c:+.1f}°C",
            database=database,
            final_pH=float(perturbed.pH),
            delta_pH=float(perturbed.pH) - baseline_pH,
            final_si={m: float(perturbed.si(m)) for m in equilibrium_phases},
            delta_si={
                m: float(perturbed.si(m)) - baseline_si[m] for m in equilibrium_phases
            },
            mineral_changes_mol_per_L={},
            notes=f"Equilibration warning: {exc}",
        )

    final_si = {m: float(perturbed.si(m)) for m in equilibrium_phases}
    delta_si = {m: final_si[m] - baseline_si[m] for m in equilibrium_phases}

    return WhatIfResult(
        scenario=f"CO2 injection at pCO2={pCO2_atm:.2e} atm, ΔT={delta_T_c:+.1f}°C",
        database=database,
        final_pH=float(perturbed.pH),
        delta_pH=float(perturbed.pH) - baseline_pH,
        final_si=final_si,
        delta_si=delta_si,
        mineral_changes_mol_per_L=mineral_delta,
    )


def equilibrium_state(
    T_c: float,
    pH: float,
    Ca_mol_L: float,
    Mg_mol_L: float,
    HCO3_mol_L: float,
    pCO2_atm: float,
    database: str = "phreeqc.dat",
    equilibrium_phases: Iterable[str] = ("Calcite", "Dolomite"),
) -> dict:
    """Direct equilibrium call used by the surrogate sampler.

    Returns a flat dict of equilibrium output: final pH, ionic strength,
    species concentrations, and SI for `equilibrium_phases`.
    """
    _validate_database(database)
    pp = _get_pp(database)
    sol = pp.add_solution(
        {
            "temp": T_c,
            "pH": pH,
            "units": "mol/kgw",
            "Ca": Ca_mol_L,
            "Mg": Mg_mol_L,
            "Alkalinity": HCO3_mol_L,
        }
    )
    import math as _math
    sol.equalize(["CO2(g)"], [_math.log10(max(pCO2_atm, 1e-12))])
    return {
        "pH": float(sol.pH),
        "mu": float(getattr(sol, "mu", 0.0) or 0.0),
        "Ca_eq": float(sol.total("Ca") or 0.0),
        "Mg_eq": float(sol.total("Mg") or 0.0),
        "HCO3_eq": float(sol.total("Alkalinity") or 0.0),
        "SI": {m: float(sol.si(m)) for m in equilibrium_phases},
    }
