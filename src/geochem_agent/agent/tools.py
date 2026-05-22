"""Tool definitions exposed to the GeochemAgent orchestrator.

Each tool is a Python callable with a matching Anthropic tool-use schema.
The orchestrator dispatches `tool_use` blocks to the matching callable and
returns the JSON output as a `tool_result` block.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from geochem_agent.agent.phreeqc_io import (
    DEFAULT_SI_MINERALS,
    SUPPORTED_DATABASES,
    run_speciation,
    run_what_if_co2_injection,
)
from geochem_agent.data.bro_ingest import GroundwaterRecord


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict
    handler: Callable[..., dict]


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------

def _tool_qc_charge_balance(record: GroundwaterRecord, state: dict, **_: Any) -> dict:
    err = record.charge_balance_error()
    return {
        "well_id": record.well_id,
        "charge_balance_error_fraction": err,
        "charge_balance_error_pct": err * 100.0,
        "passes_5pct_threshold": abs(err) < 0.05,
    }


def _tool_select_database(state: dict, database: str, reason: str) -> dict:
    if database not in SUPPORTED_DATABASES:
        return {
            "ok": False,
            "error": f"Unknown database '{database}'. Choose from {SUPPORTED_DATABASES}.",
        }
    state["database"] = database
    state["database_reason"] = reason
    return {"ok": True, "selected": database, "reason": reason}


def _tool_run_speciation(
    record: GroundwaterRecord, state: dict, minerals: list[str] | None = None
) -> dict:
    db = state.get("database", "phreeqc.dat")
    mins = tuple(minerals) if minerals else DEFAULT_SI_MINERALS
    result = run_speciation(record, database=db, minerals=mins)
    state["last_speciation"] = result.to_dict()
    return result.to_dict()


def _tool_run_what_if(
    record: GroundwaterRecord,
    state: dict,
    pCO2_atm: float,
    delta_T_c: float = 0.0,
) -> dict:
    db = state.get("database", "phreeqc.dat")
    result = run_what_if_co2_injection(
        record, pCO2_atm=pCO2_atm, delta_T_c=delta_T_c, database=db
    )
    state["last_what_if"] = result.to_dict()
    return result.to_dict()


def _tool_append_report_section(state: dict, markdown: str) -> dict:
    state.setdefault("report_sections", []).append(markdown)
    return {"ok": True, "sections_total": len(state["report_sections"])}


# ---------------------------------------------------------------------------
# Tool registry (Anthropic schema + dispatch)
# ---------------------------------------------------------------------------

TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="qc_charge_balance",
        description=(
            "Compute the cation-anion charge-balance error for the sample, "
            "expressed as a percentage. Returns a dict with the error and a "
            "boolean indicating whether |error| < 5%."
        ),
        input_schema={"type": "object", "properties": {}, "required": []},
        handler=_tool_qc_charge_balance,
    ),
    ToolSpec(
        name="select_database",
        description=(
            "Set the active thermodynamic database for subsequent PHREEQC "
            "calls. Allowed values: 'phreeqc.dat' (default; major-ion + "
            "common minerals) or 'llnl.dat' (broader trace-metal coverage)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "database": {
                    "type": "string",
                    "enum": list(SUPPORTED_DATABASES),
                    "description": "Database file name.",
                },
                "reason": {
                    "type": "string",
                    "description": "Short justification (one sentence) tying the choice to facies label and ion content.",
                },
            },
            "required": ["database", "reason"],
        },
        handler=_tool_select_database,
    ),
    ToolSpec(
        name="run_speciation",
        description=(
            "Run a PHREEQC speciation calculation on the sample with the active "
            "database. Returns saturation indices for the requested minerals "
            "(or a sensible default set), ionic strength, pH, pe, activities, "
            "and any warnings raised by PHREEQC."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "minerals": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional override: list of mineral names to compute SI for.",
                }
            },
            "required": [],
        },
        handler=_tool_run_speciation,
    ),
    ToolSpec(
        name="run_what_if",
        description=(
            "Equilibrate the sample with a CO2(g) atmosphere at the given partial "
            "pressure, optionally with a temperature shift. Returns the final pH, "
            "ΔpH, and ΔSI for calcite & dolomite. Use this for CCS / ATES / "
            "geothermal leading-edge forecasts."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "pCO2_atm": {
                    "type": "number",
                    "description": "Imposed CO2 partial pressure in atm. Typical CCS leading edge: 0.05–0.2 atm.",
                },
                "delta_T_c": {
                    "type": "number",
                    "description": "Temperature shift in °C applied to the sample. Use 0 for isothermal cases.",
                },
            },
            "required": ["pCO2_atm"],
        },
        handler=_tool_run_what_if,
    ),
    ToolSpec(
        name="append_report_section",
        description=(
            "Append a section of markdown to the final report. Call this once at "
            "the end of the workflow with the complete report. Inline citations "
            "of the form [tool: <tool_name>] are required after each quantitative claim."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "markdown": {
                    "type": "string",
                    "description": "The full markdown body to append to the report.",
                }
            },
            "required": ["markdown"],
        },
        handler=_tool_append_report_section,
    ),
]


def tool_dispatch_table() -> dict[str, ToolSpec]:
    return {t.name: t for t in TOOLS}


def anthropic_tool_definitions() -> list[dict]:
    """Return the tools list in the shape expected by the Anthropic Messages API."""
    return [
        {
            "name": t.name,
            "description": t.description,
            "input_schema": t.input_schema,
        }
        for t in TOOLS
    ]
