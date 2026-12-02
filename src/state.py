"""The research state: what the project knows so far, kept across rounds.

Only data and deterministic functions live here: no I/O, no clock, no
randomness, no SDK, nothing outside the standard library, and ids are counters
in the state. That is the contract of a Temporal workflow, so this module moves
into one unchanged:

- ResearchState is the workflow's state.
- Agents are activities: they take and return the plain dataclasses below
  (Task, PlanResult, TaskResult, Review), which Temporal's default converter
  serializes as JSON. Big things (notes, files) stay on disk; the state holds
  their paths.
- new_state, apply_* and the views run inside the workflow.

state.json in the run folder is a snapshot of this for people and agents to
read. A run never reads it back, so nothing an agent writes there changes it.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any, Literal, cast, get_args, get_type_hints

# --- Vocabulary ---------------------------------------------------------------
# Every status, verdict and kind, defined once as a Literal type. The type lets
# a type checker catch a misspelled status in code; the tuple next to it (from
# get_args) is what code checks agents' proposals against, and what agents.py
# builds its JSON-schema enums from.

ClaimStatus = Literal[
    "single-source",  # one source domain so far
    "multi-source",  # several domains, not yet judged independent
    "corroborated",  # independent sources agree, or a checker confirmed it
    "contested",  # sources or claims disagree
    "refuted",
    "duplicate",  # the same fact as an earlier claim (see duplicate_of)
]
QuestionStatus = Literal[
    "open",  # nobody is on it
    "assigned",  # a follow-up in this round targets it
    "answered",
    "dropped",  # the review judged it not worth pursuing
    "duplicate",
]
AssumptionStatus = Literal[
    "open",  # untested
    "tested-ok",  # a checker confirmed it
    "rejected",  # refuted
    "stated",  # the review accepts it as a stated premise of the answer
    "duplicate",
]
TaskStatus = Literal["pending", "running", "done", "failed", "dropped"]
# What a follow-up agent says about each item it targets (see _apply_verdict).
VerdictValue = Literal["confirmed", "refuted", "unclear"]
FollowUpKind = Literal[
    "resolve-conflict",  # claims disagree: find what's right
    "corroborate",  # a key claim rests on one source
    "answer",  # an open question that matters
    "test-assumption",  # the answer depends on it
    "fill-gap",  # a part of the question nothing covers yet
]
TaskKind = Literal["explore", FollowUpKind]  # explore: a round-1 subtopic
# Who runs a follow-up: the planner picks, per follow-up. When it doesn't,
# narrow kinds go to checkers and a gap goes to a researcher.
Role = Literal["researcher", "checker"]
Importance = Literal["key", "supporting"]  # key: the answer depends on it
Decision = Literal["continue", "stop"]

CLAIM_STATUSES: tuple[ClaimStatus, ...] = get_args(ClaimStatus)
QUESTION_STATUSES: tuple[QuestionStatus, ...] = get_args(QuestionStatus)
ASSUMPTION_STATUSES: tuple[AssumptionStatus, ...] = get_args(AssumptionStatus)
VERDICTS: tuple[VerdictValue, ...] = get_args(VerdictValue)
FOLLOW_UP_KINDS: tuple[FollowUpKind, ...] = get_args(FollowUpKind)
AGENT_ROLES: tuple[Role, ...] = get_args(Role)
CHECKER_KINDS: tuple[FollowUpKind, ...] = (
    "resolve-conflict",
    "corroborate",
    "answer",
    "test-assumption",
)


# --- What agents return (activity outputs) ----------------------------------
# agents.py turns each agent's structured output into one of these. They are
# proposals: nothing here is trusted until an apply_* function has checked it,
# which is why their fields are plain str rather than the Literal types above.


@dataclass
class PlanResult:
    """The planner's split of the question into round-1 subtopics."""

    scope: str  # how the planner reads the question
    assumptions: list[str]
    subtopics: list[str]
    dropped: list[str]  # over the limit even after asking the planner to merge
    why: str


@dataclass
class NewClaim:
    """A claim as an agent reports it, before it gets an id and a status."""

    text: str
    sources: list[str]
    importance: str = "supporting"  # key | supporting


@dataclass
class Verdict:
    """A follow-up agent's finding on one item it was asked to check."""

    target: str  # a claim, question or assumption id
    verdict: str  # confirmed | refuted | unclear
    reason: str
    sources: list[str] = field(default_factory=list)


@dataclass
class TaskResult:
    """Everything one researcher or checker returns."""

    task_id: str
    finding: str  # its notes file, relative to the run folder
    claims: list[NewClaim] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    verdicts: list[Verdict] = field(default_factory=list)
    cost_usd: float = 0.0


@dataclass
class Update:
    """The review's change to one existing claim, question or assumption."""

    id: str
    status: str = ""  # "" leaves it unchanged
    importance: str = ""
    duplicate_of: str = ""
    conflicts_with: list[str] = field(default_factory=list)
    note: str = ""


@dataclass
class FollowUp:
    """A task the review proposes for the next round."""

    kind: str  # one of FOLLOW_UP_KINDS
    targets: list[str]
    brief: str  # what to find out, never the expected answer
    why: str
    agent: str = ""  # researcher | checker; "" picks by kind


@dataclass
class Review:
    """The planner's review of a round: what changed, what to do next."""

    updates: list[Update]
    follow_ups: list[FollowUp]
    decision: str  # continue | stop
    why: str


# --- The state ----------------------------------------------------------------
# Ids are counters in the state: C1, C2... for claims, Q for questions, A for
# assumptions, T for tasks. Agents refer to items by these ids.


@dataclass
class Claim:
    """One self-contained factual sentence, with where it came from and how
    well it is supported so far."""

    id: str
    text: str
    sources: list[str]
    found_by: str  # task id
    round: int
    importance: Importance = "supporting"
    status: ClaimStatus = "single-source"
    conflicts_with: list[str] = field(default_factory=list)
    duplicate_of: str = ""
    note: str = ""  # why it has its latest status


@dataclass
class Question:
    """Something a researcher couldn't settle, or a gap the review wants filled."""

    id: str
    text: str
    raised_by: str  # "planner" or a task id
    round: int
    status: QuestionStatus = "open"
    duplicate_of: str = ""
    note: str = ""


@dataclass
class Assumption:
    """A premise the answer rests on, raised by the planner or a researcher."""

    id: str
    text: str
    raised_by: str
    round: int
    status: AssumptionStatus = "open"
    duplicate_of: str = ""
    note: str = ""


@dataclass
class Task:
    """One agent run. Lifecycle: pending -> running -> done or failed. A task
    over the per-round limit is created as dropped, so the report can list it."""

    id: str
    round: int
    kind: TaskKind
    role: Role
    agent: str  # agent name, which also names its session
    folder: str  # its own folder, relative to the run folder
    brief: str
    why: str = ""
    targets: list[str] = field(default_factory=list)
    status: TaskStatus = "pending"
    error: str = ""  # why it failed or was dropped
    finding: str = ""  # its notes file, relative to the run folder
    verdicts: list[Verdict] = field(default_factory=list)
    cost_usd: float = 0.0  # the SDK's estimate


@dataclass
class RoundLog:
    """What one round ran and how its review ended."""

    round: int
    tasks: list[str]  # task ids
    decision: Decision | Literal[""] = ""  # the review after this round; "" until then
    why: str = ""
    warnings: list[str] = field(default_factory=list)  # every refused proposal


@dataclass
class ResearchState:
    """Everything the run knows. Only the functions below change it."""

    question: str
    max_rounds: int
    max_tasks_per_round: int
    scope: str = ""  # the planner's reading of the question
    round: int = 0  # the current round; 0 until the plan is applied
    claims: list[Claim] = field(default_factory=list)
    questions: list[Question] = field(default_factory=list)
    assumptions: list[Assumption] = field(default_factory=list)
    tasks: list[Task] = field(default_factory=list)
    rounds: list[RoundLog] = field(default_factory=list)
    stop_reason: str = ""  # set once, when the research stops
    # TODO: add summary for each round/step


# --- Changing the state (deterministic; they change it in place) -----------


def new_state(
    question: str, max_rounds: int, max_tasks_per_round: int
) -> ResearchState:
    """An empty state for a new run."""
    return ResearchState(question, max_rounds, max_tasks_per_round)


def apply_plan(state: ResearchState, plan: PlanResult) -> None:
    """Round 1: the planner's scope, assumptions and one task per subtopic."""
    state.scope, state.round = plan.scope, 1
    for text in plan.assumptions:
        if text.strip():
            _add_assumption(state, text, "planner")
    ids = [_add_task(state, "explore", s).id for s in plan.subtopics]
    for s in plan.dropped:  # kept, visibly, so the report says it wasn't covered
        task = _add_task(state, "explore", s)
        task.status, task.error = "dropped", "over the researcher limit"
        ids.append(task.id)
    state.rounds.append(RoundLog(1, ids))


def start_round(state: ResearchState) -> list[Task]:
    """Mark this round's pending tasks as running and return them, so the saved
    state shows what is in flight while the agents work."""
    tasks = [t for t in state.tasks if t.round == state.round and t.status == "pending"]
    for t in tasks:
        t.status = "running"
    return tasks


def apply_result(state: ResearchState, result: TaskResult) -> list[str]:
    """A researcher's or checker's output joins the state. Returns warnings.
    Applied as each agent finishes, so new ids follow the order they finish in."""
    task = _task(state, result.task_id)
    task.status, task.finding, task.cost_usd = "done", result.finding, result.cost_usd
    task.verdicts = list(result.verdicts)
    for c in result.claims:
        if c.text.strip():
            _add_claim(state, c, task.id)
    for text in result.open_questions:
        if text.strip():
            _add_question(state, text, task.id)
    for text in result.assumptions:
        if text.strip():
            _add_assumption(state, text, task.id)
    warnings = [w for v in result.verdicts for w in _apply_verdict(state, task, v)]
    _release(state, task)
    return warnings


def apply_failure(state: ResearchState, task_id: str, error: str) -> None:
    """A task's agent failed: record why. The report lists it as not researched."""
    task = _task(state, task_id)
    task.status, task.error = "failed", error
    _release(state, task)


def mark_interrupted(state: ResearchState) -> None:
    """For a run that stopped before it finished (Ctrl-C, a crash): say so.
    Its unfinished tasks stay pending or running, and gaps() lists them."""
    if not state.stop_reason:
        state.stop_reason = (
            f"the run was stopped during round {state.round}, before it finished"
        )


def progress_marker(state: ResearchState) -> dict[str, str]:
    """The status of everything the answer depends on. A round that leaves it
    unchanged found nothing that matters, so more rounds are unlikely to help."""
    marker: dict[str, str] = {
        c.id: c.status for c in state.claims if c.importance == "key"
    }
    marker |= {q.id: q.status for q in state.questions}
    marker |= {a.id: a.status for a in state.assumptions}
    return marker


def apply_review(
    state: ResearchState, review: Review, before: dict[str, str]
) -> list[str]:
    """The planner's review of the round that just ran: status updates, then the
    next round's tasks or a stop reason. `before` is progress_marker() from
    before that round. Returns warnings, which the run also keeps."""
    warnings = [w for u in review.updates for w in _apply_update(state, u)]
    log = state.rounds[-1]
    # Anything but "continue" counts as stop, here and in the checks below.
    log.decision = "continue" if review.decision == "continue" else "stop"
    log.why = review.why
    if state.round >= state.max_rounds:
        state.stop_reason = f"reached the limit of {state.max_rounds} rounds"
    elif review.decision != "continue":
        state.stop_reason = f"the planner stopped: {review.why}"
    elif progress_marker(state) == before:
        state.stop_reason = f"round {state.round} changed nothing the answer depends on"
    else:
        warnings += _start_next_round(state, review.follow_ups)
    log.warnings += warnings
    return warnings


# --- Views: what agents get to see -------------------------------------------


def context_for(state: ResearchState, task: Task) -> list[dict[str, Any]]:
    """The items a follow-up targets, with the evidence so far and the other
    side of any conflict."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(item_id: str) -> None:
        item = _find(state, item_id)
        if item is None or item_id in seen:
            return
        seen.add(item_id)
        out.append(asdict(item))
        if isinstance(item, Claim):
            for other in item.conflicts_with:
                add(other)

    for target in task.targets:
        add(target)
    return out


def review_view(state: ResearchState) -> dict[str, Any]:
    """The whole state, compact: what the planner reviews each round and the
    synthesizer writes from. `rounds` gives each review the earlier reviews'
    decisions, their reasons and what code refused, so it can build on them."""
    hidden = ("agent", "folder", "cost_usd")
    return {
        "question": state.question,
        "scope": state.scope,
        "round": state.round,
        "max_rounds": state.max_rounds,
        "max_tasks_per_round": state.max_tasks_per_round,
        "stop_reason": state.stop_reason,
        "claims": [asdict(c) for c in state.claims],
        "questions": [asdict(q) for q in state.questions],
        "assumptions": [asdict(a) for a in state.assumptions],
        "tasks": [
            {k: v for k, v in asdict(t).items() if k not in hidden} for t in state.tasks
        ],
        "rounds": [asdict(r) for r in state.rounds],
    }


def gaps(state: ResearchState) -> list[str]:
    """What the research did not settle. Code lists these in the report, so a
    gap is never left to the model to mention."""
    lines = [
        f"Not researched: {t.brief} ({t.error})"
        for t in state.tasks
        if t.status in ("failed", "dropped")
    ]
    lines += [
        f"Not finished: {t.brief} (the run stopped before this {t.role} finished)"
        for t in state.tasks
        if t.status in ("pending", "running")
    ]
    lines += [
        f"Still open: {q.text}"
        for q in state.questions
        if q.status in ("open", "assigned")
    ]
    return lines


# --- Saving and loading --------------------------------------------------------


def to_dict(obj: Any) -> dict[str, Any]:
    """Any of these dataclasses as plain JSON-ready data (the state as saved in
    state.json, a plan as saved in round-1/plan.json)."""
    return asdict(obj)


def from_dict(cls: type, data: dict[str, Any]) -> Any:
    """Rebuild a dataclass, and the ones nested in it, from asdict() output."""
    hints = get_type_hints(cls)
    kwargs = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value, hint = data[f.name], cast(Any, hints[f.name])
        inner = (getattr(hint, "__args__", None) or (None,))[0]
        if isinstance(hint, type) and is_dataclass(hint):
            value = from_dict(hint, value)
        elif (
            getattr(hint, "__origin__", None) is list
            and isinstance(inner, type)
            and is_dataclass(inner)
        ):
            value = [from_dict(inner, v) for v in value]
        kwargs[f.name] = value
    return cls(**kwargs)


# --- Internals -------------------------------------------------------------------


def _add_task(
    state: ResearchState,
    kind: TaskKind,
    brief: str,
    why: str = "",
    targets: Sequence[str] = (),
    role: str = "",
) -> Task:
    """A new pending task in the current round. Its agent name and folder are
    numbered per role and round, e.g. r2-checker-1 in round-2/checker-1/; the
    agent name also fixes its session id (see harness.Run.session_id)."""
    if role in AGENT_ROLES:
        chosen = cast(Role, role)
    else:  # no valid choice from the planner: go by kind
        chosen = "checker" if kind in CHECKER_KINDS else "researcher"
    n = 1 + sum(t.round == state.round and t.role == chosen for t in state.tasks)
    task = Task(
        id=f"T{len(state.tasks) + 1}",
        round=state.round,
        kind=kind,
        role=chosen,
        agent=f"r{state.round}-{chosen}-{n}",
        folder=f"round-{state.round}/{chosen}-{n}",
        brief=brief,
        why=why,
        targets=list(targets),
    )
    state.tasks.append(task)
    return task


def _add_claim(state: ResearchState, c: NewClaim, task_id: str) -> Claim:
    # The first status only counts distinct source domains. Whether sources are
    # independent (corroborated) is for the review or a checker to judge.
    domains = {_domain(s) for s in c.sources} - {""}
    claim = Claim(
        id=f"C{len(state.claims) + 1}",
        text=c.text.strip(),
        sources=list(c.sources),
        found_by=task_id,
        round=state.round,
        importance="key" if c.importance == "key" else "supporting",
        status="multi-source" if len(domains) > 1 else "single-source",
    )
    state.claims.append(claim)
    return claim


def _add_question(state: ResearchState, text: str, raised_by: str) -> Question:
    q = Question(f"Q{len(state.questions) + 1}", text.strip(), raised_by, state.round)
    state.questions.append(q)
    return q


def _add_assumption(state: ResearchState, text: str, raised_by: str) -> Assumption:
    a = Assumption(
        f"A{len(state.assumptions) + 1}", text.strip(), raised_by, state.round
    )
    state.assumptions.append(a)
    return a


def _apply_verdict(state: ResearchState, task: Task, v: Verdict) -> list[str]:
    """Apply a follow-up's verdict at once, without waiting for the review:

    claim       confirmed -> corroborated, refuted -> refuted, unclear -> as is
                (the verdict's sources are added either way)
    question    confirmed or refuted -> answered, unclear -> open
    assumption  confirmed -> tested-ok, refuted -> rejected, unclear -> open
    """
    if v.verdict not in VERDICTS:
        return [f"{task.id}: unknown verdict {v.verdict!r} on {v.target}, ignored"]
    item = _find(state, v.target)
    if item is None:
        return [f"{task.id}: verdict on unknown id {v.target}, ignored"]
    if isinstance(item, Claim):
        item.sources += [s for s in v.sources if s not in item.sources]
        claim_status: dict[str, ClaimStatus] = {
            "confirmed": "corroborated",
            "refuted": "refuted",
        }
        item.status = claim_status.get(v.verdict, item.status)
    elif isinstance(item, Question):
        item.status = "open" if v.verdict == "unclear" else "answered"
    else:
        assumption_status: dict[str, AssumptionStatus] = {
            "confirmed": "tested-ok",
            "refuted": "rejected",
        }
        item.status = assumption_status.get(v.verdict, "open")
    item.note = f"{task.id} found it {v.verdict}: {v.reason}"
    return []


def _apply_update(state: ResearchState, u: Update) -> list[str]:
    """Apply one of the review's updates, refusing what doesn't fit (unknown
    ids, statuses for another kind of item, duplicates of nothing)."""
    item = _find(state, u.id)
    if item is None:
        return [f"update for unknown id {u.id} ignored"]
    warnings = []
    valid = {
        Claim: CLAIM_STATUSES,
        Question: QUESTION_STATUSES,
        Assumption: ASSUMPTION_STATUSES,
    }
    if u.duplicate_of or u.status == "duplicate":
        # A duplicate must point at another item of the same kind.
        original = _find(state, u.duplicate_of)
        if type(original) is type(item) and original is not item:
            item.status, item.duplicate_of = "duplicate", original.id
        else:
            warnings.append(
                f"{u.id}: duplicate of {u.duplicate_of or '(nothing)'} isn't another "
                f"{type(item).__name__.lower()}, ignored"
            )
    elif u.status:
        if u.status in valid[type(item)]:
            item.status = u.status
        else:
            warnings.append(f"{u.id}: status {u.status!r} doesn't apply to it, ignored")
    if u.note:
        item.note = u.note
    if not isinstance(item, Claim):
        return warnings
    if u.importance in get_args(Importance):
        item.importance = cast(Importance, u.importance)
    for other_id in u.conflicts_with:  # conflicts are linked both ways
        other = _find(state, other_id)
        if not isinstance(other, Claim) or other is item:
            warnings.append(f"{u.id}: conflicts_with unknown claim {other_id}, ignored")
            continue
        for a, b in ((item, other), (other, item)):
            if b.id not in a.conflicts_with:
                a.conflicts_with.append(b.id)
    return warnings


def _start_next_round(state: ResearchState, follow_ups: list[FollowUp]) -> list[str]:
    """Turn the review's follow-ups into the next round's tasks, or stop.

    Refused: unknown kinds; follow-ups whose targets are all unknown (only
    fill-gap may have none); a kind already tried on the same targets in an
    earlier round. If nothing is left, the run stops. Past the per-round limit,
    tasks are created as dropped so the report lists them.
    """
    warnings, accepted = [], []
    tried = {
        (t.kind, tuple(sorted(t.targets))) for t in state.tasks if t.kind != "explore"
    }
    for f in follow_ups:
        if f.kind not in FOLLOW_UP_KINDS:
            warnings.append(f"follow-up of unknown kind {f.kind!r} ignored: {f.brief}")
            continue
        targets = [t for t in f.targets if _find(state, t) is not None]
        if len(targets) < len(f.targets):
            unknown = sorted(set(f.targets) - set(targets))
            warnings.append(f"follow-up names unknown ids {unknown}; ignored those")
        if f.kind != "fill-gap" and not targets:
            warnings.append(
                f"{f.kind} follow-up without a known target ignored: {f.brief}"
            )
            continue
        if f.agent and f.agent not in AGENT_ROLES:
            warnings.append(f"unknown agent {f.agent!r} for a follow-up; chose by kind")
        key = (f.kind, tuple(sorted(targets)))
        if targets and key in tried:
            warnings.append(
                f"{f.kind} on {', '.join(targets)} was already tried; ignored"
            )
            continue
        tried.add(key)
        accepted.append((f, cast(FollowUpKind, f.kind), targets))  # kind checked above
    if not accepted:
        state.stop_reason = "no follow-ups worth running"
        return warnings

    state.round += 1
    ids = []
    for i, (f, kind, targets) in enumerate(accepted):
        if i >= state.max_tasks_per_round:
            task = _add_task(state, kind, f.brief, f.why, targets, f.agent)
            task.status, task.error = "dropped", "over the per-round limit"
            warnings.append(
                f"DROPPED (over the limit of {state.max_tasks_per_round}): {f.brief}"
            )
        else:
            if kind == "fill-gap" and not targets:
                # The gap becomes a question, so its answer is tracked like any other.
                targets = [_add_question(state, f.brief, "planner").id]
            task = _add_task(state, kind, f.brief, f.why, targets, f.agent)
            for t in targets:
                q = _find(state, t)
                if isinstance(q, Question) and q.status == "open":
                    q.status = "assigned"
        ids.append(task.id)
    state.rounds.append(RoundLog(state.round, ids))
    return warnings


def _release(state: ResearchState, task: Task) -> None:
    # A question a task was meant to answer, but didn't, is open again.
    for t in task.targets:
        q = _find(state, t)
        if isinstance(q, Question) and q.status == "assigned":
            q.status = "open"


def _find(state: ResearchState, item_id: str) -> Claim | Question | Assumption | None:
    """A claim, question or assumption by id (the prefix says which), or None."""
    pools: dict[str, Sequence[Claim | Question | Assumption]] = {
        "C": state.claims,
        "Q": state.questions,
        "A": state.assumptions,
    }
    return next((i for i in pools.get(item_id[:1], ()) if i.id == item_id), None)


def _task(state: ResearchState, task_id: str) -> Task:
    return next(t for t in state.tasks if t.id == task_id)


def _domain(url: str) -> str:
    # String ops rather than urllib, to keep this module free of anything but
    # the most basic standard library.
    host = url.split("//", 1)[-1].split("/", 1)[0].lower()
    return host.removeprefix("www.")
