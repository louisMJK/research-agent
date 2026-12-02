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

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any, get_type_hints

CLAIM_STATUSES = (
    "single-source",  # one source domain so far
    "multi-source",  # several domains, not yet judged independent
    "corroborated",  # independent sources agree, or a checker confirmed it
    "contested",  # sources or claims disagree
    "refuted",
    "duplicate",  # the same fact as an earlier claim (see duplicate_of)
)
QUESTION_STATUSES = ("open", "assigned", "answered", "dropped", "duplicate")
ASSUMPTION_STATUSES = ("open", "tested-ok", "rejected", "stated", "duplicate")
VERDICTS = ("confirmed", "refuted", "unclear")
FOLLOW_UP_KINDS = (
    "resolve-conflict",  # claims disagree: find what's right
    "corroborate",  # a key claim rests on one source
    "answer",  # an open question that matters
    "test-assumption",  # the answer depends on it
    "fill-gap",  # a part of the question nothing covers yet
)
# Who runs a follow-up: the planner picks, per follow-up. When it doesn't,
# narrow kinds go to checkers and a gap goes to a researcher.
AGENT_ROLES = ("researcher", "checker")
CHECKER_KINDS = ("resolve-conflict", "corroborate", "answer", "test-assumption")


# --- What agents return (activity outputs) ----------------------------------


@dataclass
class PlanResult:
    scope: str  # how the planner reads the question
    assumptions: list[str]
    subtopics: list[str]
    dropped: list[str]  # over the limit even after asking the planner to merge
    why: str


@dataclass
class NewClaim:
    text: str
    sources: list[str]
    importance: str = "supporting"  # key | supporting


@dataclass
class Verdict:
    target: str  # a claim, question or assumption id
    verdict: str  # confirmed | refuted | unclear
    reason: str
    sources: list[str] = field(default_factory=list)


@dataclass
class TaskResult:
    task_id: str
    finding: str  # its notes file, relative to the run folder
    claims: list[NewClaim] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    verdicts: list[Verdict] = field(default_factory=list)
    cost_usd: float = 0.0


@dataclass
class Update:
    id: str
    status: str = ""  # "" leaves it unchanged
    importance: str = ""
    duplicate_of: str = ""
    conflicts_with: list[str] = field(default_factory=list)
    note: str = ""


@dataclass
class FollowUp:
    kind: str
    targets: list[str]
    brief: str  # what to find out, never the expected answer
    why: str
    agent: str = ""  # researcher | checker; "" picks by kind


@dataclass
class Review:
    updates: list[Update]
    follow_ups: list[FollowUp]
    decision: str  # continue | stop
    why: str


# --- The state ----------------------------------------------------------------


@dataclass
class Claim:
    id: str
    text: str
    sources: list[str]
    found_by: str  # task id
    round: int
    importance: str = "supporting"
    status: str = "single-source"
    conflicts_with: list[str] = field(default_factory=list)
    duplicate_of: str = ""
    note: str = ""  # why it has its latest status


@dataclass
class Question:
    id: str
    text: str
    raised_by: str  # "planner" or a task id
    round: int
    status: str = "open"
    duplicate_of: str = ""
    note: str = ""


@dataclass
class Assumption:
    id: str
    text: str
    raised_by: str
    round: int
    status: str = "open"
    duplicate_of: str = ""
    note: str = ""


@dataclass
class Task:
    id: str
    round: int
    kind: str  # "explore" or one of FOLLOW_UP_KINDS
    role: str  # researcher | checker
    agent: str  # agent name, which also names its session
    folder: str  # its own folder, relative to the run folder
    brief: str
    why: str = ""
    targets: list[str] = field(default_factory=list)
    status: str = "pending"  # pending | running | done | failed | dropped
    error: str = ""
    finding: str = ""
    verdicts: list[Verdict] = field(default_factory=list)
    cost_usd: float = 0.0


@dataclass
class RoundLog:
    round: int
    tasks: list[str]
    decision: str = ""  # the review after this round: continue | stop
    why: str = ""
    warnings: list[str] = field(default_factory=list)


@dataclass
class ResearchState:
    question: str
    max_rounds: int
    max_tasks_per_round: int
    scope: str = ""
    round: int = 0
    claims: list[Claim] = field(default_factory=list)
    questions: list[Question] = field(default_factory=list)
    assumptions: list[Assumption] = field(default_factory=list)
    tasks: list[Task] = field(default_factory=list)
    rounds: list[RoundLog] = field(default_factory=list)
    stop_reason: str = ""


# --- Changing the state (deterministic; they change it in place) -----------


def new_state(
    question: str, max_rounds: int, max_tasks_per_round: int
) -> ResearchState:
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
    marker = {c.id: c.status for c in state.claims if c.importance == "key"}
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
    log.decision, log.why = review.decision, review.why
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
    synthesizer writes from."""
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


def to_dict(state: ResearchState) -> dict[str, Any]:
    return asdict(state)


def from_dict(cls: type, data: dict[str, Any]) -> Any:
    """Rebuild a dataclass, and the ones nested in it, from asdict() output."""
    hints = get_type_hints(cls)
    kwargs = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value, hint = data[f.name], hints[f.name]
        inner = (getattr(hint, "__args__", None) or (None,))[0]
        if is_dataclass(hint):
            value = from_dict(hint, value)
        elif getattr(hint, "__origin__", None) is list and is_dataclass(inner):
            value = [from_dict(inner, v) for v in value]
        kwargs[f.name] = value
    return cls(**kwargs)


# --- Internals -------------------------------------------------------------------


def _add_task(state, kind, brief, why="", targets=(), role="") -> Task:
    if role not in AGENT_ROLES:
        role = "checker" if kind in CHECKER_KINDS else "researcher"
    n = 1 + sum(t.round == state.round and t.role == role for t in state.tasks)
    task = Task(
        id=f"T{len(state.tasks) + 1}",
        round=state.round,
        kind=kind,
        role=role,
        agent=f"r{state.round}-{role}-{n}",
        folder=f"round-{state.round}/{role}-{n}",
        brief=brief,
        why=why,
        targets=list(targets),
    )
    state.tasks.append(task)
    return task


def _add_claim(state, c: NewClaim, task_id: str) -> Claim:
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


def _add_question(state, text: str, raised_by: str) -> Question:
    q = Question(f"Q{len(state.questions) + 1}", text.strip(), raised_by, state.round)
    state.questions.append(q)
    return q


def _add_assumption(state, text: str, raised_by: str) -> Assumption:
    a = Assumption(
        f"A{len(state.assumptions) + 1}", text.strip(), raised_by, state.round
    )
    state.assumptions.append(a)
    return a


def _apply_verdict(state, task: Task, v: Verdict) -> list[str]:
    if v.verdict not in VERDICTS:
        return [f"{task.id}: unknown verdict {v.verdict!r} on {v.target}, ignored"]
    item = _find(state, v.target)
    if item is None:
        return [f"{task.id}: verdict on unknown id {v.target}, ignored"]
    if isinstance(item, Claim):
        item.sources += [s for s in v.sources if s not in item.sources]
        item.status = {"confirmed": "corroborated", "refuted": "refuted"}.get(
            v.verdict, item.status
        )
    elif isinstance(item, Question):
        item.status = "open" if v.verdict == "unclear" else "answered"
    else:
        item.status = {"confirmed": "tested-ok", "refuted": "rejected"}.get(
            v.verdict, "open"
        )
    item.note = f"{task.id} found it {v.verdict}: {v.reason}"
    return []


def _apply_update(state, u: Update) -> list[str]:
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
    if u.importance in ("key", "supporting"):
        item.importance = u.importance
    for other_id in u.conflicts_with:
        other = _find(state, other_id)
        if not isinstance(other, Claim) or other is item:
            warnings.append(f"{u.id}: conflicts_with unknown claim {other_id}, ignored")
            continue
        for a, b in ((item, other), (other, item)):
            if b.id not in a.conflicts_with:
                a.conflicts_with.append(b.id)
    return warnings


def _start_next_round(state, follow_ups: list[FollowUp]) -> list[str]:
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
        accepted.append((f, targets))
    if not accepted:
        state.stop_reason = "no follow-ups worth running"
        return warnings

    state.round += 1
    ids = []
    for i, (f, targets) in enumerate(accepted):
        if i >= state.max_tasks_per_round:
            task = _add_task(state, f.kind, f.brief, f.why, targets, f.agent)
            task.status, task.error = "dropped", "over the per-round limit"
            warnings.append(
                f"DROPPED (over the limit of {state.max_tasks_per_round}): {f.brief}"
            )
        else:
            if (
                f.kind == "fill-gap" and not targets
            ):  # the gap becomes a question to answer
                targets = [_add_question(state, f.brief, "planner").id]
            task = _add_task(state, f.kind, f.brief, f.why, targets, f.agent)
            for t in targets:
                q = _find(state, t)
                if isinstance(q, Question) and q.status == "open":
                    q.status = "assigned"
        ids.append(task.id)
    state.rounds.append(RoundLog(state.round, ids))
    return warnings


def _release(state, task: Task) -> None:
    # A question a task was meant to answer, but didn't, is open again.
    for t in task.targets:
        q = _find(state, t)
        if isinstance(q, Question) and q.status == "assigned":
            q.status = "open"


def _find(state, item_id: str):
    pools = {"C": state.claims, "Q": state.questions, "A": state.assumptions}
    return next((i for i in pools.get(item_id[:1], ()) if i.id == item_id), None)


def _task(state, task_id: str) -> Task:
    return next(t for t in state.tasks if t.id == task_id)


def _domain(url: str) -> str:
    host = url.split("//", 1)[-1].split("/", 1)[0].lower()
    return host.removeprefix("www.")
