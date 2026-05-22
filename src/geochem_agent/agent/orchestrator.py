"""LLM orchestrator using the Anthropic Messages API with tool use.

The orchestrator runs a bounded tool-use loop:
  * The model emits `tool_use` blocks.
  * We dispatch each to the matching Python handler.
  * We return `tool_result` blocks and let the model continue.
  * The loop ends when the model emits `end_turn` (or after a hard max).

Prompt caching is enabled on the system prompt + tool definitions so
repeated runs in the dashboard amortize the prompt cost.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any

from geochem_agent.agent.prompts import SYSTEM_PROMPT, render_user_task
from geochem_agent.agent.tools import (
    anthropic_tool_definitions,
    tool_dispatch_table,
)
from geochem_agent.data.bro_ingest import GroundwaterRecord

log = logging.getLogger(__name__)

DEFAULT_MODEL = os.environ.get("GEOCHEM_AGENT_MODEL", "claude-sonnet-4-6")
MAX_TOOL_ITERATIONS = 12


@dataclass
class AgentResult:
    """Full agent transcript and final report."""

    report_markdown: str
    tool_trace: list[dict] = field(default_factory=list)
    state: dict = field(default_factory=dict)
    stop_reason: str = ""
    iterations: int = 0


class GeochemOrchestrator:
    """Run the GeochemAgent loop against the Anthropic API."""

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL):
        try:
            import anthropic  # local import: optional heavy dep
        except ImportError as exc:
            raise ImportError(
                "anthropic is required for the orchestrator. "
                "Install with: pip install anthropic"
            ) from exc
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Add it to .env or your shell."
            )
        self._client = anthropic.Anthropic(api_key=key)
        self._model = model
        self._dispatch = tool_dispatch_table()

    def run(
        self,
        record: GroundwaterRecord,
        facies_label: str,
        facies_distance: float,
        analogue_names: list[str],
        on_event: Any | None = None,
    ) -> AgentResult:
        """Run the agent loop and return the final report."""
        state: dict = {"report_sections": []}
        tool_trace: list[dict] = []

        # Build prompts. The system + tools are cacheable (they don't change
        # across runs); the user message contains the per-sample info.
        system_blocks = [
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ]
        user_text = render_user_task(
            record_dict=record.model_dump(),
            facies_label=facies_label,
            facies_distance=facies_distance,
            analogue_names=analogue_names,
        )
        messages: list[dict] = [{"role": "user", "content": user_text}]
        tools = anthropic_tool_definitions()

        stop_reason = ""
        for it in range(MAX_TOOL_ITERATIONS):
            resp = self._client.messages.create(
                model=self._model,
                max_tokens=2048,
                system=system_blocks,
                tools=tools,
                messages=messages,
            )
            stop_reason = resp.stop_reason or ""

            # Append the assistant turn verbatim (required by the API
            # when continuing tool-use turns).
            messages.append({"role": "assistant", "content": resp.content})

            if stop_reason != "tool_use":
                if on_event:
                    on_event({"type": "stop", "reason": stop_reason, "iteration": it})
                break

            # Dispatch every tool_use block in this turn.
            tool_results: list[dict] = []
            for block in resp.content:
                if getattr(block, "type", None) != "tool_use":
                    continue
                name = block.name
                args = dict(block.input or {})
                event = {"type": "tool_use", "name": name, "args": args}
                tool_trace.append(event)
                if on_event:
                    on_event(event)

                spec = self._dispatch.get(name)
                if spec is None:
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "is_error": True,
                            "content": f"Unknown tool '{name}'.",
                        }
                    )
                    continue
                try:
                    result = spec.handler(record=record, state=state, **args)
                except Exception as exc:
                    log.exception("Tool '%s' raised: %s", name, exc)
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "is_error": True,
                            "content": f"Tool {name} failed: {exc}",
                        }
                    )
                    continue
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result),
                    }
                )
                event_out = {"type": "tool_result", "name": name, "result": result}
                tool_trace.append(event_out)
                if on_event:
                    on_event(event_out)

            messages.append({"role": "user", "content": tool_results})
        else:
            log.warning("Hit MAX_TOOL_ITERATIONS without end_turn.")

        report = "\n\n".join(state.get("report_sections", []))
        if not report:
            report = "_(no report section was emitted by the agent)_"

        return AgentResult(
            report_markdown=report,
            tool_trace=tool_trace,
            state=state,
            stop_reason=stop_reason,
            iterations=it + 1,
        )
