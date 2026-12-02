"""Orchestration: plan, then rounds of research and review, then the report.

  round 1   planner -> subtopics -> researchers (parallel)
  review    the planner reads the state -> updates, follow-ups or stop
  round 2+  follow-ups -> checkers / researchers (parallel) -> review ...
  end       synthesizer -> report

Only decisions live here: no SDK, no files, no clock. That is the rule a Temporal
workflow has to follow, so this file is the one that becomes the workflow: the
state (state.py) is the workflow's state, and every await is an activity.
"""

import asyncio

from agents import plan, review, run_task, save_state, synthesize
from harness import Run
from state import (
    apply_failure,
    apply_plan,
    apply_result,
    apply_review,
    context_for,
    new_state,
    progress_marker,
    review_view,
)


async def run_research(
    question: str, max_per_round: int, max_rounds: int, run: Run
) -> str:
    state = new_state(question, max_rounds, max_per_round)
    # Round 1: the planner picks how many researchers, up to max_per_round.
    apply_plan(state, await plan(question, max_per_round, run))
    await save_state(state, run)

    while True:
        before = progress_marker(state)
        tasks = [
            t for t in state.tasks if t.round == state.round and t.status == "pending"
        ]
        for t in tasks:
            targets = f" {','.join(t.targets)}" if t.targets else ""
            run.on_event(
                f"round {state.round}", f"{t.agent} ({t.kind}{targets}): {t.brief}"
            )

        results = await asyncio.gather(
            *(
                run_task(question, state.scope, t, context_for(state, t), run)
                for t in tasks
            ),
            return_exceptions=True,  # one failed agent shouldn't waste the others
        )
        for task, r in zip(tasks, results, strict=True):
            if isinstance(r, Exception):
                run.on_event(task.agent, f"FAILED: {r}")
                apply_failure(state, task.id, str(r))
            elif isinstance(r, BaseException):  # cancelled / Ctrl-C
                raise r
            else:
                for warning in apply_result(state, r):
                    run.on_event(task.agent, warning)
        await save_state(state, run)
        if state.round == 1 and not any(t.status == "done" for t in tasks):
            raise RuntimeError("every researcher failed; see the errors above")

        # The planner reviews what came back; code applies it and enforces limits.
        last = state.round >= state.max_rounds
        rv = await review(review_view(state), last, run)
        for warning in apply_review(state, rv, before):
            run.on_event("planner", warning)
        await save_state(state, run)
        if state.stop_reason:
            run.on_event(
                "planner", f"stopping after round {state.round}: {state.stop_reason}"
            )
            break

    return await synthesize(state, run)
