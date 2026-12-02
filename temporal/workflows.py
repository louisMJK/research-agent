"""Workflows: the decisions, replayed by Temporal after a crash.

ResearchWorkflow   pipeline.run_research as a workflow: plan, then rounds of
                   tasks and review, then the report. The research state lives
                   in the workflow, and state.py's functions change it, as in
                   pipeline.py.
TaskWorkflow       one researcher or checker, as a loop of segments: each an
                   activity of up to N turns in the same session. Between
                   segments it can take a new instruction, stop early, or
                   enforce a budget.

No SDK calls, files or clocks in here: only activities do those.
"""

import asyncio
from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ApplicationError

with workflow.unsafe.imports_passed_through():
    import agents
    from activities import (
        plan_activity,
        review_activity,
        save_state_activity,
        synthesize_activity,
        task_segment,
    )
    from harness import _WRAP_UP, WRAP_UP_TURNS
    from shared import (
        PlanInput,
        ReviewInput,
        RunInput,
        SegmentInput,
        StateInput,
        TaskInput,
        TaskResult,
    )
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

RETRY = RetryPolicy(
    initial_interval=timedelta(seconds=5),
    backoff_coefficient=2.0,
    maximum_interval=timedelta(minutes=1),
    maximum_attempts=3,
)
AGENT_STEP = dict(
    start_to_close_timeout=timedelta(minutes=30),  # one attempt, at most
    heartbeat_timeout=timedelta(minutes=2),  # silence this long = worker is gone
    retry_policy=RETRY,
)
FILE_STEP = dict(start_to_close_timeout=timedelta(seconds=30), retry_policy=RETRY)
SEGMENTS_PER_HISTORY = 25  # then continue-as-new, to keep the history small


@workflow.defn
class TaskWorkflow:
    def __init__(self) -> None:
        self._redirect: str | None = None
        self._stop = False
        self._s: TaskInput | None = None
        self._last = "starting"

    @workflow.signal
    def redirect(self, instruction: str) -> None:
        """Send the agent a new instruction at its next segment."""
        self._redirect = instruction

    @workflow.signal
    def stop(self) -> None:
        """Finish now: one short segment to reply from what it has."""
        self._stop = True

    @workflow.query
    def status(self) -> dict:
        s = self._s
        if s is None:
            return {"last": self._last}
        return {
            "task": f"{s.task.id} {s.task.kind}: {s.task.brief}",
            "segments": s.segments_done,
            "turns": f"{s.turns_used} of {s.max_turns}",
            "cost_usd": round(s.cost_usd, 4),
            "checkpoints": s.checkpoints,
            "last": self._last,
        }

    @workflow.run
    async def run(self, s: TaskInput) -> TaskResult:
        self._s = s
        self._redirect = self._redirect or s.next_prompt
        started_here = s.segments_done

        while True:
            wrap_up = self._stop or s.turns_used >= s.max_turns or s.cost_usd >= s.budget_usd
            if wrap_up:
                prompt, turns = _WRAP_UP, WRAP_UP_TURNS
            else:
                turns = min(s.segment_turns, s.max_turns - s.turns_used)
                prompt, self._redirect = self._redirect, None

            seg = await workflow.execute_activity(
                task_segment,
                SegmentInput(
                    s.run_id, s.question, s.scope, s.task, s.context, s.segments_done, prompt, turns
                ),
                **AGENT_STEP,
            )
            s.segments_done += 1
            s.turns_used += turns  # an upper bound: a finished segment may use fewer
            s.cost_usd += seg.cost_usd
            if seg.checkpoint:
                s.checkpoints.append(seg.checkpoint)
            self._last = f"segment {s.segments_done}: {'finished' if seg.finished else 'continuing'}"

            if seg.finished and self._redirect and not wrap_up:
                continue  # an instruction arrived during its last segment: do it
            if seg.finished:
                seg.result.cost_usd = s.cost_usd
                return seg.result
            if wrap_up:
                raise ApplicationError("didn't finish even when told to wrap up", non_retryable=True)
            if s.segments_done - started_here >= SEGMENTS_PER_HISTORY:
                s.next_prompt = self._redirect
                workflow.continue_as_new(s)


@workflow.defn
class ResearchWorkflow:
    """pipeline.run_research, step for step. Every agent is an activity or a
    TaskWorkflow; the state changes only through state.py, in here."""

    def __init__(self) -> None:
        self._state = None
        self._stage = "starting"

    @workflow.query
    def status(self) -> dict:
        st = self._state
        if st is None:
            return {"stage": self._stage}
        return {
            "stage": self._stage,
            "round": st.round,
            "tasks": [
                {"id": t.id, "agent": t.agent, "kind": t.kind, "status": t.status,
                 "cost_usd": round(t.cost_usd, 4), "brief": t.brief}
                for t in st.tasks
            ],
            "claims": len(st.claims),
            "stop_reason": st.stop_reason,
        }

    @workflow.run
    async def run(self, r: RunInput) -> str:
        log = workflow.logger
        state = self._state = new_state(r.question, r.max_rounds, r.max_per_round)

        async def save() -> None:
            await workflow.execute_activity(save_state_activity, StateInput(r.run_id, state), **FILE_STEP)

        # Round 1: the planner picks how many researchers, up to max_per_round.
        self._stage = "planning"
        p = await workflow.execute_activity(
            plan_activity, PlanInput(r.run_id, r.question, r.max_per_round), **AGENT_STEP
        )
        apply_plan(state, p)
        await save()

        while True:
            self._stage = f"round {state.round}"
            before = progress_marker(state)
            tasks = [t for t in state.tasks if t.round == state.round and t.status == "pending"]
            for t in tasks:
                log.info(f"round {state.round}: {t.agent} ({t.kind}): {t.brief}")

            results = await asyncio.gather(
                *(self._run_task(r, state.scope, t, context_for(state, t)) for t in tasks),
                return_exceptions=True,  # one failed agent shouldn't waste the others
            )
            for task, res in zip(tasks, results):
                if isinstance(res, Exception):
                    log.warning(f"{task.agent} FAILED: {res}")
                    apply_failure(state, task.id, _reason(res))
                elif isinstance(res, BaseException):  # cancelled
                    raise res
                else:
                    for warning in apply_result(state, res):
                        log.warning(f"{task.agent}: {warning}")
            await save()
            if state.round == 1 and not any(t.status == "done" for t in tasks):
                raise ApplicationError("every researcher failed", non_retryable=True)

            # The planner reviews what came back; code applies it and enforces limits.
            self._stage = f"review {state.round}"
            last = state.round >= state.max_rounds
            rv = await workflow.execute_activity(
                review_activity, ReviewInput(r.run_id, review_view(state), last), **AGENT_STEP
            )
            for warning in apply_review(state, rv, before):
                log.warning(f"planner: {warning}")
            await save()
            if state.stop_reason:
                log.info(f"stopping after round {state.round}: {state.stop_reason}")
                break

        self._stage = "synthesizing"
        report = await workflow.execute_activity(
            synthesize_activity, StateInput(r.run_id, state), **AGENT_STEP
        )
        self._stage = "done"
        return report

    async def _run_task(self, r: RunInput, scope: str, task, context) -> TaskResult:
        return await workflow.execute_child_workflow(
            TaskWorkflow.run,
            TaskInput(
                r.run_id,
                r.question,
                scope,
                task,
                context,
                max_turns=agents._task_agent(task).max_turns,  # researcher 50, checker 20
                segment_turns=r.segment_turns,
                budget_usd=r.budget_usd,
            ),
            id=f"{r.run_id}-{task.agent}",  # e.g. <run id>-r2-checker-1
        )


def _reason(e: BaseException) -> str:
    # A child's failure arrives wrapped: ChildWorkflowError -> ActivityError -> cause.
    while getattr(e, "cause", None) is not None:
        e = e.cause
    return str(e)
