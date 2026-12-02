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
    start_round,
)


async def run_research(
    question: str, max_per_round: int, max_rounds: int, run: Run
) -> str:
    """Research `question` and return the report's overview (report.md).

    state.json is saved after the plan, at the start of each round, as each
    agent finishes, and after each review, so a stopped run can still get its
    report with `main.py --resynthesize`.
    """
    state = new_state(question, max_rounds, max_per_round)
    # Round 1: the planner picks how many researchers, up to max_per_round.
    apply_plan(state, await plan(question, max_per_round, run))
    await save_state(state, run)

    while True:
        before = progress_marker(state)
        tasks = start_round(state)  # pending -> running, saved so it shows
        for t in tasks:
            targets = f" {','.join(t.targets)}" if t.targets else ""
            run.on_event(
                f"round {state.round}", f"{t.agent} ({t.kind}{targets}): {t.brief}"
            )
        await save_state(state, run)

        # Each agent's result joins the state, and is saved, as soon as that
        # agent finishes: a crash or Ctrl-C loses only the agents still running.
        async def attempt(task, ctx):
            try:
                return task, await run_task(question, state.scope, task, ctx, run), None
            except Exception as e:  # one failed agent shouldn't waste the others
                return (
                    task,
                    None,
                    e,
                )  # (cancellation is not an Exception: it stops the run)

        # Contexts are taken before any agent starts: all see the same state.
        contexts = [context_for(state, t) for t in tasks]
        running = [
            asyncio.ensure_future(attempt(t, c))
            for t, c in zip(tasks, contexts, strict=True)
        ]
        try:
            for next_done in asyncio.as_completed(running):
                task, result, error = await next_done
                if error is not None:
                    run.on_event(task.agent, f"FAILED: {error}")
                    apply_failure(state, task.id, str(error))
                else:
                    for warning in apply_result(state, result):
                        run.on_event(task.agent, warning)
                await save_state(state, run)
        finally:  # if the run stops here (Ctrl-C, a crash), stop its agents too
            for f in running:
                f.cancel()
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
