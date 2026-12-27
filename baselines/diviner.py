"""Diviner-style evidence workflow for the execution stage of a training RCA."""
import json
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from copy import deepcopy
from itertools import chain
from urllib.request import Request, urlopen

from .data import number


def precedent_order(history, tags, snapshot, scope):
    """Adaptation: tag overlap on reviewed history, no prior finding is evidence."""
    ranked = []
    for item in history:
        if (item.get("approved") is True and item["reviewed_at"] < snapshot
                and item["scope"] != scope):
            weight = len(set(tags).intersection(item["tags"]))
            if weight:
                ranked.append((weight, item["skills"]))
    return list(dict.fromkeys(chain.from_iterable(v for _, v in sorted(ranked, reverse=True))))


def worker(tool, scope, read):
    """The worker sees one tool descriptor and its target, never sibling outputs."""
    try:
        result = read(tool["id"], deepcopy(scope))
        status = result["status"]
        data = result.get("values", {})
        if result.get("scope") != scope or result.get("source") != tool["source"]:
            status = "out_of_scope"
        elif result.get("stale") or result.get("contaminated"):
            status = "invalid"
        elif status == "empty":
            if data:
                status = "invalid"
            elif tool.get("absence_refutes"):
                data = dict.fromkeys(tool["checks"], False)
        elif status == "data":
            if not data:
                status = "invalid"
            elif set(data) != set(tool["checks"]):
                status = "partial"
        elif status not in ("failed", "partial", "timeout", "denied"):
            status = "invalid"
        if not isinstance(data, dict) or any(type(v) is not bool for v in data.values()):
            status = "invalid"
        accepted = status in ("data", "empty")
        return dict(status=status, scope=result.get("scope"), source=result.get("source"),
                    values=data if accepted else {}, admitted=accepted)
    except (KeyError, ValueError, TypeError, AttributeError, OSError) as exc:
        return dict(status="failed", error=type(exc).__name__, admitted=False, values={})


def review(hypotheses, ledger, exclusive):
    """Reconstruct every claim from evidence IDs; preserve contradictions."""
    links = {h: {"positive": [], "negative": []} for h in hypotheses}
    for record in ledger:
        if record["admitted"]:
            for h, v in record["values"].items():
                links[h]["positive" if v else "negative"].append(record["id"])
    states = {}
    for h, sides in links.items():
        yes, no = sides["positive"], sides["negative"]
        states[h] = ("conflict" if yes and no else "supported" if yes else
                     "refuted" if no else "unresolved")
    for group in exclusive:
        active = [h for h in group if states[h] in ("supported", "conflict")]
        if len(active) > 1:
            for h in active:
                states[h] = "conflict"
    questions = [h for h, s in states.items() if s in ("unresolved", "conflict")]
    return states, links, questions


def model_plan(context, seconds):
    """Opt-in local OpenAI-compatible Lead. Unknown or stale IDs cannot execute."""
    endpoint = os.environ["BASELINE_CHAT_URL"]
    model = os.environ["BASELINE_MODEL"]
    msg = [{"role": "system", "content":
            'Choose the next checks for unresolved hypotheses. Only use legal tool ids. '
            'Reply with JSON {"tools":["id"]}. Use [] to request a final review.'},
           {"role": "user", "content": json.dumps(context, ensure_ascii=False)}]
    raw = json.dumps(dict(model=model, temperature=0, messages=msg, max_tokens=192)).encode()
    request = Request(endpoint, raw, {"Content-Type": "application/json"})
    with urlopen(request, timeout=seconds) as response:
        answer = json.load(response)["choices"][0]["message"]["content"]
    return json.loads(answer)["tools"]


def investigate(case, read, planner=None, cancelled=lambda: False, *, _in_memory=False):
    """Lead, isolated workers, evidence ledger and bounded review-driven replanning."""
    scope = deepcopy(case["scope"])
    if not all(k in scope for k in ("job", "event", "start", "end")) or scope["start"] > scope["end"]:
        raise ValueError("expected job, event and ordered time coordinates")
    hypotheses = case["hypotheses"]
    if not hypotheses or len(set(hypotheses)) != len(hypotheses):
        raise ValueError("empty or duplicate hypotheses")
    exclusive = case.get("exclusive", [])
    columns = ("id", "skill", "version", "source", "cost", "checks", "absence_refutes",
               "permission", "required", "after", "when", "description")
    tools = [{k: deepcopy(t[k]) for k in columns if k in t} for t in case["tools"]]
    ids = {t["id"] for t in tools}
    if len(ids) != len(tools) or any(set(g)-set(hypotheses) for g in exclusive):
        raise ValueError("duplicate tool or invalid exclusive group")
    for t in tools:
        number(t["cost"], True)
        if (not t["checks"] or set(t["checks"])-set(hypotheses)
                or set(t.get("after", []))-ids or set(t.get("when", {}))-set(hypotheses)):
            raise ValueError("invalid scope of tool")
        for k in ("source", "skill", "version"):
            if not t.get(k):
                raise ValueError("unversioned or unnamed source")
    budget = number(case["budget"])
    remaining = budget
    clock = time.monotonic
    end = clock()+number(case.get("deadline_ms", 1600), True)/1000
    limit = case.get("parallelism", 2)
    rounds = case.get("max_rounds", 6)
    if not 1 <= limit <= 16 or not 1 <= rounds <= 64:
        raise ValueError("unsafe concurrency or round count")
    preference = precedent_order(case.get("history", []), case.get("tags", []),
                                  scope["start"], scope)
    ledger, plans, attempted = [], [], set()
    why = "round_limit"
    # Inline dispatch is permitted only for bounded in-memory fixture lookups.
    inline = _in_memory and os.getenv("BASELINE_SERIAL_REPLAY") == "1"
    pool = None if inline else ThreadPoolExecutor(max_workers=limit)

    def dispatch(tool):
        if pool is not None:
            return pool.submit(worker, tool, scope, read)
        f = Future()
        f.set_result(worker(tool, scope, read))
        return f

    try:
        for turn in range(rounds):
            states, links, questions = review(hypotheses, ledger, exclusive)
            if cancelled() or clock() >= end:
                why = "cancelled" if cancelled() else "deadline"
                break
            pending = [t for t in tools if t["id"] not in attempted and
                       all(states[h] == v for h, v in t.get("when", {}).items())]
            required = any(t.get("required") for t in pending)
            if not questions and not required:
                why = "reviewed"
                break
            candidates = [t for t in pending if set(t.get("after", [])) <= attempted and
                          (set(t["checks"]).intersection(questions) or t.get("required"))]
            legal = [t for t in candidates if t.get("permission", True) is True]
            menu = [t for t in legal if t["cost"] <= remaining]
            if not menu:
                why = "budget" if legal else "denied" if candidates else "no_more_checks"
                break
            menu.sort(key=lambda t: (not t.get("required"), t["skill"] not in preference,
                                     -len(set(t["checks"]).intersection(questions)), t["cost"]))
            context = dict(scope=scope, hypotheses=states, questions=questions,
                           citations=links, remaining=remaining, menu=menu,
                           observations=[(x["id"], x["status"]) for x in ledger])
            order = [t["id"] for t in menu]
            if planner:
                try:
                    order = planner(deepcopy(context), max(.001, end-clock()))
                    if (not isinstance(order, list) or len(set(order)) != len(order)
                            or set(order)-{t["id"] for t in menu}):
                        raise ValueError("invalid plan")
                except (ValueError, KeyError, TypeError, IndexError, OSError):
                    why = "invalid_plan"
                    break
            if not order:
                why = "lead_stop"
                break
            if clock() >= end or cancelled():
                why = "deadline" if clock() >= end else "cancelled"
                break
            selected = []
            for name in order:
                t = next(a for a in menu if a["id"] == name)
                if t["cost"] <= remaining and len(selected)<limit:
                    selected.append(t)
                    remaining -= t["cost"]
                    attempted.add(name)
            plans.append(dict(turn=turn, questions=questions, tools=[t["id"] for t in selected]))
            tasks = [dispatch(t) for t in selected]
            done, unfinished = wait(tasks, timeout=max(0, end-clock()))
            abort = cancelled()
            for t, task in zip(selected, tasks):
                if task in done and not abort and clock() < end:
                    entry = task.result()
                else:
                    task.cancel()
                    entry = dict(admitted=False, status="cancelled" if abort else "timeout", values={})
                ledger.append(dict(id=t["id"], cost=t["cost"], skill=t["skill"],
                                   version=t["version"], requested_source=t["source"], **entry))
            if abort or unfinished or clock() >= end:
                why = "cancelled" if abort else "deadline"
                break
    finally:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
    states, links, questions = review(hypotheses, ledger, exclusive)
    valid_ids = {row["id"] for row in ledger if row["admitted"]}
    unmet = [t["id"] for t in tools if t.get("required") and t["id"] not in valid_ids
             and all(states[h] == v for h, v in t.get("when", {}).items())]
    confirmed = [h for h,s in states.items() if s=="supported"]
    if unmet and why == "reviewed":
        why = "required_evidence_missing"
    if not questions and not unmet and why in ("round_limit", "reviewed"):
        why = "reviewed"
    status = ("complete" if why=="reviewed" and not unmet and not questions
              else "partial" if confirmed else "abstain")
    return dict(status=status, stop_reason=why, claims=confirmed, states=states, citations=links,
                unanswered=questions, unmet=unmet, spent=budget-remaining, plans=plans,
                ledger=ledger, dispatch="inline" if inline else "threaded",
                planner="external" if planner else "deterministic")


def replay(case, planner=None):
    outcomes = case["replies"]
    workflow = {k:v for k,v in case.items() if k!="replies"}
    return investigate(workflow, lambda tool, scope: deepcopy(outcomes[tool]), planner, _in_memory=True)
