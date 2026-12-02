"""Data passed between the workflows and activities. Plain dataclasses only:
Temporal stores every one of these in the run's history. The research state and
what agents return come from state.py, used as they are."""

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))  # harness, agents, state

from state import PlanResult, ResearchState, Review, Task, TaskResult  # noqa: E402,F401

TASK_QUEUE = "claude-research"


@dataclass
class RunInput:
    run_id: str  # also the workflow id and the run folder name
    question: str
    max_per_round: int = 5  # researchers or checkers per round (main.py's -n)
    max_rounds: int = 3
    segment_turns: int = 15  # turns per activity of a researcher or checker
    budget_usd: float = 5.0  # per task; past it, the agent must wrap up


@dataclass
class PlanInput:
    run_id: str
    question: str
    max_n: int


@dataclass
class ReviewInput:
    run_id: str
    view: dict[str, Any]  # state.review_view()
    last: bool


@dataclass
class StateInput:
    run_id: str
    state: ResearchState


@dataclass
class TaskInput:
    """One researcher or checker, run as a child workflow of segments."""

    run_id: str
    question: str
    scope: str
    task: Task
    context: list[dict[str, Any]]  # state.context_for(): what its targets say
    max_turns: int  # the agent's own limit (agents.py), spread over segments
    segment_turns: int
    budget_usd: float
    # Carried across continue-as-new:
    segments_done: int = 0
    turns_used: int = 0
    cost_usd: float = 0.0
    checkpoints: list[str] = field(default_factory=list)
    next_prompt: str | None = None


@dataclass
class SegmentInput:
    run_id: str
    question: str
    scope: str
    task: Task
    context: list[dict[str, Any]]
    segment: int  # 0 = first: send the task's brief
    prompt: str | None  # what to tell the agent on a later segment
    max_turns: int


@dataclass
class Segment:
    finished: bool  # False = used its turns, more segments to come
    result: TaskResult | None  # when finished
    cost_usd: float
    checkpoint: str | None  # last message id with no tool call left waiting
    session_id: str
