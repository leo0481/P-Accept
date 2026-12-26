"""Antigravity `run_workflow` entrypoint delegating to `p_accept.autopipeline.agy_driver`."""

from __future__ import annotations

from typing import Any

from p_accept.autopipeline.agy_driver import WorkflowCallbacks, run_research_pipeline_workflow


async def _run_entry() -> dict[str, Any]:
    raw_args = args if isinstance(globals().get("args"), dict) else {}
    callbacks = WorkflowCallbacks(
        agent_fn=agent,
        phase_fn=phase,
        log_fn=log,
    )
    return await run_research_pipeline_workflow(raw_args, callbacks)


await _run_entry()
