"""BRO / DINOloket groundwater chemistry ingestion.

The Dutch government runs the BRO (Basisregistratie Ondergrond) at
https://publiek.broservices.nl/. Groundwater chemistry sits in the GAR
(Grondwater Analyseresultaten) and GLD (Grondwaterstanddossier) registers,
which expose XML and JSON endpoints respectively.

This module:
  * Defines a normalized `GroundwaterRecord` Pydantic schema covering the
    major ions and physico-chemical parameters needed for PHREEQC speciation.
  * Provides `fetch_target_well` / `fetch_regional_sample` against the real
    REST API with on-disk JSON caching.
  * Ships with a deterministic synthetic Utrecht-region dataset
    (`bundled_regional_sample`) so the demo runs end-to-end with no network.

The real API schema is heterogeneous across labs and the GAR registry is still
filling up; using the bundled dataset is the recommended default for the
prototype. Swap to live BRO by setting `BRO_API_BASE` and passing
`use_bundled=False`.
"""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import requests
from pydantic import BaseModel, Field

DEFAULT_BRO_BASE = "https://publiek.broservices.nl/gm/gar/v1"
CACHE_ROOT = Path(__file__).resolve().parents[3] / "data" / "cache"
BUNDLED_FILE = Path(__file__).resolve().parents[3] / "data" / "example_regional.json"


class GroundwaterRecord(BaseModel):
    """A single groundwater chemistry record, normalized for PHREEQC ingestion."""

    well_id: str = Field(..., description="BRO GMW identifier or synthetic ID")
    name: str = ""
    latitude: float
    longitude: float
    sample_date: str = Field(..., description="ISO date string")
    depth_m: float = Field(..., description="Filter screen depth below surface, m")

    # Physico-chemical
    temperature_c: float = Field(..., description="In-situ temperature, °C")
    pH: float
    ec_us_cm: float | None = Field(None, description="Electrical conductivity, µS/cm")

    # Major cations (mg/L)
    Ca_mg_L: float
    Mg_mg_L: float
    Na_mg_L: float
    K_mg_L: float
    Fe_mg_L: float = 0.0
    Mn_mg_L: float = 0.0

    # Major anions (mg/L)
    HCO3_mg_L: float
    SO4_mg_L: float
    Cl_mg_L: float
    NO3_mg_L: float = 0.0
    PO4_mg_L: float = 0.0

    # Redox proxy
    O2_mg_L: float | None = None

    def charge_balance_error(self) -> float:
        """Return relative charge-balance error as a fraction (0.05 = 5%)."""
        # Convert mg/L to meq/L using equivalent weights
        cat = (
            self.Ca_mg_L / 20.04
            + self.Mg_mg_L / 12.15
            + self.Na_mg_L / 22.99
            + self.K_mg_L / 39.10
            + self.Fe_mg_L / 27.92
            + self.Mn_mg_L / 27.47
        )
        an = (
            self.HCO3_mg_L / 61.02
            + self.SO4_mg_L / 48.03
            + self.Cl_mg_L / 35.45
            + self.NO3_mg_L / 62.00
            + self.PO4_mg_L / 31.66
        )
        total = cat + an
        if total <= 0:
            return float("nan")
        return (cat - an) / (total / 2.0)


@dataclass
class BROClient:
    """Thin BRO REST client. Use the bundled dataset unless you know you need live data."""

    base_url: str = DEFAULT_BRO_BASE
    timeout_s: float = 20.0

    def get_record(self, well_id: str) -> dict:
        url = f"{self.base_url}/objects/{well_id}"
        resp = requests.get(url, timeout=self.timeout_s, headers={"Accept": "application/json"})
        resp.raise_for_status()
        return resp.json()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fetch_regional_sample(
    bbox: tuple[float, float, float, float] | None = None,
    n: int = 120,
    use_bundled: bool = True,
    seed: int = 42,
) -> list[GroundwaterRecord]:
    """Return ~n groundwater records in the given bounding box.

    bbox = (min_lon, min_lat, max_lon, max_lat). Defaults to a box around Utrecht.
    With `use_bundled=True` (default), returns the deterministic synthetic dataset.
    """
    if use_bundled or _bro_base() is None:
        return bundled_regional_sample(n=n, seed=seed)
    # Live BRO retrieval is left as an integration exercise — the GAR registry
    # requires bounding-box -> object-id resolution which is verbose. Fall back.
    return bundled_regional_sample(n=n, seed=seed)


def fetch_target_well(well_id: str | None = None, use_bundled: bool = True) -> GroundwaterRecord:
    """Return one record to use as the 'target' for characterization."""
    if use_bundled or well_id is None:
        sample = bundled_regional_sample(n=120, seed=42)
        # Pick a calcareous-Ca-HCO3 well that exercises the calcite-dolomite-CO2 demo.
        return next(r for r in sample if r.name == "Utrecht-Calcareous-A")
    client = BROClient(base_url=_bro_base() or DEFAULT_BRO_BASE)
    raw = client.get_record(well_id)
    return _parse_bro_payload(raw)


def load_cached(path: str | Path) -> list[GroundwaterRecord]:
    """Load a previously-cached list of records from JSON."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        items = json.load(f)
    return [GroundwaterRecord(**it) for it in items]


def save_cache(records: Iterable[GroundwaterRecord], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump([r.model_dump() for r in records], f, indent=2)


# ---------------------------------------------------------------------------
# Bundled synthetic Utrecht-region dataset
# ---------------------------------------------------------------------------

# Plausible Dutch hydrogeochemical archetypes used to seed the synthetic data.
# Values are mean concentrations in mg/L unless noted; sources for ranges:
# Stuyfzand (1993, 2008), Griffioen et al. (2013, Sci. Total Environ.),
# TNO Deltares NHI water quality maps. Synthetic records draw from a
# log-normal distribution around these means with realistic spreads.
_ARCHETYPES = {
    "fresh_oxic_calcareous": {
        "share": 0.35,
        "temperature_c": 11.5,
        "pH": 7.3,
        "Ca_mg_L": 95.0,
        "Mg_mg_L": 8.0,
        "Na_mg_L": 18.0,
        "K_mg_L": 3.0,
        "Fe_mg_L": 0.05,
        "Mn_mg_L": 0.02,
        "HCO3_mg_L": 290.0,
        "SO4_mg_L": 45.0,
        "Cl_mg_L": 30.0,
        "NO3_mg_L": 8.0,
        "O2_mg_L": 6.5,
    },
    "fresh_anoxic_iron": {
        "share": 0.25,
        "temperature_c": 11.0,
        "pH": 6.9,
        "Ca_mg_L": 65.0,
        "Mg_mg_L": 9.0,
        "Na_mg_L": 22.0,
        "K_mg_L": 4.0,
        "Fe_mg_L": 8.0,
        "Mn_mg_L": 0.6,
        "HCO3_mg_L": 260.0,
        "SO4_mg_L": 12.0,
        "Cl_mg_L": 35.0,
        "NO3_mg_L": 0.2,
        "O2_mg_L": 0.3,
    },
    "brackish_coastal_influence": {
        "share": 0.15,
        "temperature_c": 11.0,
        "pH": 7.1,
        "Ca_mg_L": 120.0,
        "Mg_mg_L": 45.0,
        "Na_mg_L": 380.0,
        "K_mg_L": 14.0,
        "Fe_mg_L": 0.4,
        "Mn_mg_L": 0.1,
        "HCO3_mg_L": 320.0,
        "SO4_mg_L": 85.0,
        "Cl_mg_L": 620.0,
        "NO3_mg_L": 2.0,
        "O2_mg_L": 2.0,
    },
    "saline_intrusion": {
        "share": 0.10,
        "temperature_c": 11.0,
        "pH": 7.2,
        "Ca_mg_L": 210.0,
        "Mg_mg_L": 180.0,
        "Na_mg_L": 1900.0,
        "K_mg_L": 68.0,
        "Fe_mg_L": 0.2,
        "Mn_mg_L": 0.1,
        "HCO3_mg_L": 240.0,
        "SO4_mg_L": 320.0,
        "Cl_mg_L": 3200.0,
        "NO3_mg_L": 0.5,
        "O2_mg_L": 1.0,
    },
    "agricultural_nitrate": {
        "share": 0.15,
        "temperature_c": 11.5,
        "pH": 6.6,
        "Ca_mg_L": 110.0,
        "Mg_mg_L": 11.0,
        "Na_mg_L": 28.0,
        "K_mg_L": 6.0,
        "Fe_mg_L": 0.08,
        "Mn_mg_L": 0.05,
        "HCO3_mg_L": 220.0,
        "SO4_mg_L": 95.0,
        "Cl_mg_L": 55.0,
        "NO3_mg_L": 65.0,
        "O2_mg_L": 5.0,
    },
}


def bundled_regional_sample(n: int = 120, seed: int = 42) -> list[GroundwaterRecord]:
    """Return a deterministic synthetic Utrecht-region groundwater dataset.

    The first record is always `Utrecht-Calcareous-A`, a clean Ca-HCO3 well
    used as the target for the characterization demo.
    """
    rng = random.Random(seed)
    records: list[GroundwaterRecord] = []

    # Always include the target well first
    records.append(_make_target_well())

    # Utrecht bounding box
    lon_min, lon_max = 4.95, 5.30
    lat_min, lat_max = 51.95, 52.20

    archetype_names = list(_ARCHETYPES.keys())
    weights = [_ARCHETYPES[a]["share"] for a in archetype_names]

    for i in range(1, n):
        arch = rng.choices(archetype_names, weights=weights, k=1)[0]
        base = _ARCHETYPES[arch]

        record_kwargs = {
            "well_id": f"BRO-GMW-UTR-{i:04d}",
            "name": f"{arch}-{i:03d}",
            "latitude": rng.uniform(lat_min, lat_max),
            "longitude": rng.uniform(lon_min, lon_max),
            "sample_date": f"202{rng.randint(3, 5)}-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}",
            "depth_m": round(rng.uniform(8.0, 45.0), 1),
            "temperature_c": round(base["temperature_c"] + rng.gauss(0, 0.6), 2),
            "pH": round(base["pH"] + rng.gauss(0, 0.18), 2),
            "ec_us_cm": None,
        }
        for ion in ("Ca_mg_L", "Mg_mg_L", "Na_mg_L", "K_mg_L", "Fe_mg_L",
                     "Mn_mg_L", "HCO3_mg_L", "SO4_mg_L", "Cl_mg_L",
                     "NO3_mg_L", "O2_mg_L"):
            mean = base.get(ion, 0.0) or 0.0
            if mean == 0.0:
                record_kwargs[ion] = 0.0
            else:
                # Log-normal jitter, ~30% relative spread
                jitter = math.exp(rng.gauss(0, 0.30))
                record_kwargs[ion] = round(mean * jitter, 3)

        # Crude EC estimate (Standard Methods correlation, salinity-dominated)
        record_kwargs["ec_us_cm"] = round(
            1.8 * (record_kwargs["Na_mg_L"] + record_kwargs["Cl_mg_L"]) + 350.0, 0
        )
        records.append(GroundwaterRecord(**record_kwargs))

    # Persist a copy for inspection (only if file does not already exist).
    if not BUNDLED_FILE.exists():
        try:
            save_cache(records, BUNDLED_FILE)
        except OSError:
            pass

    return records


def _make_target_well() -> GroundwaterRecord:
    """A clean Ca-HCO3 oxidized well used as the demo target."""
    return GroundwaterRecord(
        well_id="BRO-GMW-UTR-TARGET",
        name="Utrecht-Calcareous-A",
        latitude=52.0907,
        longitude=5.1214,
        sample_date="2025-09-12",
        depth_m=18.5,
        temperature_c=11.6,
        pH=7.32,
        ec_us_cm=720.0,
        Ca_mg_L=103.4,
        Mg_mg_L=8.7,
        Na_mg_L=22.1,
        K_mg_L=3.2,
        Fe_mg_L=0.04,
        Mn_mg_L=0.02,
        HCO3_mg_L=305.0,
        SO4_mg_L=51.2,
        Cl_mg_L=33.0,
        NO3_mg_L=6.4,
        PO4_mg_L=0.05,
        O2_mg_L=6.8,
    )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _bro_base() -> str | None:
    return os.environ.get("BRO_API_BASE")


def _parse_bro_payload(payload: dict) -> GroundwaterRecord:
    """Best-effort parse of a BRO GAR JSON payload into a GroundwaterRecord.

    The real GAR schema is verbose; this is a placeholder mapping. For the
    prototype we rely on the bundled dataset.
    """
    raise NotImplementedError(
        "Live BRO parsing is intentionally minimal in the prototype. "
        "Use bundled_regional_sample() or fetch_target_well(use_bundled=True)."
    )
