"""A public training workflow for the Diviner-style execution engine."""
from . import diviner
from .data import PHASES, phase_means, window


def training_case(rows, members, ticks, event, *, job="capture", gap_ms=20., budget=6):
    """The 2-rank domain adapter is independent of Probing++'s verifier."""
    if len(members) != 2 or gap_ms <= 0 or not ticks:
        raise ValueError("requires two ranks, positive gap and known ticks")
    scope = dict(job=job, event=event, start=min(ticks), end=max(ticks))
    data = window(rows, members, ticks)
    for row in rows:
        if (row.get("trial", row.get("segment", event)) != event
                or row.get("job", job) != job):
            raise ValueError("mismatched job or event")
    answers, goals, tools, groups = {}, [], [], []
    for field in ("ar",)+PHASES:
        name = "late" if field == "ar" else field
        checks = [f"{name}@{r}" for r in members]
        goals.extend(checks)
        groups.append(checks)
        source = "collective" if field=="ar" else "stage"
        tools.append(dict(id=name, skill="peer_difference", version="1", source=source,
                          description=f"Which peer has a {name} gap over {gap_ms} ms?",
                          checks=checks, cost=1, after=[] if name=="late" else ["late"]))
        times = phase_means(data, field)
        if times is None:
            result = dict(status="partial")
        else:
            sign = -1 if field=="ar" else 1
            delta = sign*(times[members[0]]-times[members[1]])
            result = dict(status="data", values={checks[0]: delta>gap_ms, checks[1]: -delta>gap_ms})
        answers[name] = dict(result, scope=scope.copy(), source=source)
    return dict(scope=scope, budget=budget, hypotheses=goals, exclusive=groups,
                tools=tools, replies=answers)


def investigate(case, planner=None):
    r = diviner.replay(case, planner)
    late = [h.split("@")[1] for h in r["claims"] if h.startswith("late@")]
    stages = [h.split("@") for h in r["claims"] if not h.startswith("late@")]
    r["source_rank"], r["stages"] = None, []
    if not late and not stages and r["status"] == "complete":
        level = "no_asymmetry"
    elif len(late)!=1 or any(rank!=late[0] for _,rank in stages):
        level = "unresolved"
    else:
        r["source_rank"] = int(late[0])
        r["stages"] = sorted(s for s, _ in stages)
        level = "verified" if stages and r["status"]=="complete" else "rank_only"
    r["level"] = level
    return r
