"""EROICA-style degradation trigger, all-rank scheduling and differential analysis."""
import random
from collections import defaultdict, deque
from statistics import mean, median, pstdev

from .data import number


class IterationMatcher:
    """Infer repeated D+ O+ signatures from dataloader and optimizer hook events."""

    def __init__(self, repeats=10, reset=200):
        self.repeats, self.reset = repeats, reset
        self.signature = None
        self.history = deque(maxlen=repeats)
        self.pending, self.start, self.unmatched = "", None, 0
        self.last = None

    def feed(self, token, ms):
        if token not in ("D", "O") or (self.last is not None and ms < self.last):
            raise ValueError("invalid event or non-monotone clock")
        self.last = number(ms)
        self.unmatched += 1
        if self.signature and self.unmatched > self.reset:
            self.signature, self.pending = None, ""
            self.history.clear()
        if token == "D" and "O" in self.pending:
            if self.pending.startswith("D") and self.signature is None:
                self.history.append(self.pending)
                if len(self.history) == self.repeats and len(set(self.history)) == 1:
                    self.signature = self.pending
                    self.unmatched = 0
            self.pending = ""
        if not self.pending:
            self.start = ms
        self.pending += token
        if self.pending == self.signature:
            self.unmatched, self.pending = 0, ""
            return ms-self.start
        if len(self.pending) > self.reset:
            self.pending = ""
        return None


class Detector:
    """One detector per worker. Poll idle() while an iteration is incomplete."""

    def __init__(self, history=50, slowdown=.05, stall=5):
        if history < 2:
            raise ValueError("need two or more steps")
        self.times = deque(maxlen=history)
        self.slowdown = number(slowdown)
        self.stall = number(stall, True)

    def step(self, ms):
        self.times.append(number(ms, True))
        if len(self.times) == self.times.maxlen and mean(self.times) > (1+self.slowdown)*min(self.times):
            return "regression"
        return None

    def idle(self, since_event_ms):
        if self.times and number(since_event_ms) >= self.stall*mean(self.times):
            return "blocked"
        return None


class Coordinator:
    """One coordinator per job. Half-open windows, no implicit training barriers."""

    def __init__(self, members, lead=3, duration=20, budget=60, cooldown=0):
        self.members = tuple(members)
        if not self.members or len(set(members)) != len(self.members):
            raise ValueError("invalid worker set")
        if any(type(x) is not int for x in (lead, duration, budget, cooldown)) or min(lead, duration) < 1 or min(budget, cooldown) < 0:
            raise ValueError("invalid schedule")
        self.lead, self.duration, self.remaining = lead, duration, budget
        self.cooldown, self.next_step = cooldown, 0
        self.windows, self.rejected = [], []

    def request(self, step, causes):
        if not causes:
            return None
        if set(causes) - set(self.members):
            raise ValueError("unregistered rank")
        if step < self.next_step or self.remaining < self.duration:
            reason = "busy" if step < self.next_step else "budget"
            self.rejected.append(dict(step=step, reason=reason))
            return None
        start = step+self.lead
        stop = start+self.duration
        item = dict(request=step, start=start, stop=stop, ranks=list(self.members), causes=causes)
        self.remaining -= self.duration
        self.next_step = stop+self.cooldown
        self.windows.append(item)
        return item


def profile_step(plan, rank, step, start, stop, work):
    """Worker callback interface for a plan delivered before its first step."""
    if rank not in plan["ranks"] or not plan["start"] <= step < plan["stop"]:
        return work()
    try:
        if step == plan["start"]:
            start()
        answer = work()
    except BaseException:
        stop()
        raise
    if step+1 == plan["stop"]:
        stop()
    return answer


def audit(plan, receipts):
    """Verify per-rank hit steps AND restoration. Missing receipts fail closed."""
    expected = list(range(plan["start"], plan["stop"]))
    bad = []
    for r in plan["ranks"]:
        row = receipts.get(r, {})
        if row.get("steps") != expected or row.get("restored") is not True:
            bad.append(r)
    unexpected = [r for r in receipts if r not in plan["ranks"]]
    return dict(ok=not bad and not unexpected, failed_ranks=bad, unexpected=unexpected)


def run_window(plan, rank, steps, start, stop, work):
    """Execute a full ordered capture. Always restore on interruption or missing steps."""
    if rank not in plan["ranks"]:
        raise ValueError("wrong rank")
    expected = plan["start"]
    observed = []
    try:
        start()
        for step in steps:
            if step != expected or step >= plan["stop"]:
                raise ValueError("out-of-window training step")
            work(step)
            observed.append(step)
            expected += 1
    finally:
        stop()
    return dict(steps=observed, restored=True)


def schedule(steps, members, detector=None, **options):
    """Replay aligned step durations. Missing ranks are never assumed healthy."""
    coord = Coordinator(members, **options)
    sensors = {r: Detector(**(detector or {})) for r in members}
    gaps, last = [], -1
    for frame in steps:
        i, durations = frame["step"], frame["durations"]
        if i <= last:
            raise ValueError("steps must increase")
        if i != last+1 or set(durations) != set(members):
            if last >= 0 or set(durations) != set(members):
                gaps.append(i)
            for sensor in sensors.values():
                sensor.times.clear()
        last = i
        if set(durations) != set(members):
            continue
        causes = {}
        for r, det in sensors.items():
            val = durations[r]
            reason = det.idle(val["idle_ms"]) if isinstance(val, dict) else det.step(val)
            if reason:
                causes[r] = reason
        coord.request(i, causes)
    return dict(windows=coord.windows, suppressed=coord.rejected, coverage_gaps=gaps,
                remaining=coord.remaining, last_step=last)


def critical_usage(samples):
    """Algorithm 1. Longest interval with >=80% mass at minimum zero-gap bound."""
    u = [number(v) for v in samples]
    if not u or max(u)>1:
        raise ValueError("normalized resource samples required")
    target = sum(u)*.8
    if not target:
        return []
    def find(g):
        result, left, zeros, mass = [], 0, 0, 0.
        for j, val in enumerate(u):
            mass += val
            zeros = 0 if val else zeros+1
            if zeros>g:
                left, mass = j+1, 0.
            if mass >= target and j+1-left>len(result):
                result = range(left,j+1)
        return result
    lo, hi = 0, len(u)
    while lo<hi:
        mid=(lo+hi)//2
        if find(mid):
            hi=mid
        else:
            lo=mid+1
    return [u[i] for i in find(lo)]


def summarize(events, window_ms):
    """Per-worker (beta,mu,sigma). Relative event times and utilization in [0,1]."""
    number(window_ms, True)
    priority = {"python":0, "collective":1, "memory":2, "compute":3}
    edges = {0, window_ms}
    usable = []
    for e in events:
        if e["kind"]=="python" and not (e.get("main", True) and e.get("leaf", True)):
            continue
        if not 0 <= e["start"] < e["end"] <= window_ms:
            raise ValueError("event outside capture")
        usable.append(e)
        edges.update([e["start"],e["end"]])
    durations = defaultdict(float)
    edges=sorted(edges)
    for a,b in zip(edges,edges[1:]):
        active=[e for e in usable if e["start"]<=a and b<=e["end"]]
        if active:
            level=max(priority[e["kind"]] for e in active)
            for name in {e["name"] for e in active if priority[e["kind"]]==level}:
                durations[name] += b-a
    weights=defaultdict(list)
    for e in usable:
        u=critical_usage(e["usage"])
        if u:
            length=(e["end"]-e["start"])*len(u)/len(e["usage"])
            weights[e["name"]].append((length,mean(u),pstdev(u)))
    out={}
    for name, values in weights.items():
        total=sum(v[0] for v in values)
        out[name]=[durations[name]/window_ms]+[sum(v[0]*v[k] for v in values)/total for k in (1,2)]
    return out


def localize(patterns, kind, seed=0, delta=.4, k=5):
    """Section 4.3, equations 6-11. Compare a single function across workers."""
    caps={"python":.01,"collective":.30,"compute":1.,"memory":1.}
    if not patterns or any(len(v)!=3 or any(number(a)>1 for a in v) for v in patterns.values()):
        raise ValueError("expected beta, mu, sigma in [0,1]")
    maxima=[max(c) or 1 for c in zip(*patterns.values())]
    scaled={r:[a/b for a,b in zip(row,maxima)] for r,row in patterns.items()}
    sample=random.Random(seed).sample(sorted(patterns),min(100,len(patterns)))
    diffs={r:mean(sum(abs(a-b) for a,b in zip(v,scaled[t]))>=delta for t in sample)
           for r,v in scaled.items()}
    m=median(diffs.values())
    threshold=m+k*median(abs(d-m) for d in diffs.values())
    return {r:dict(distance=max(0,beta-caps[kind]), differential=diffs[r], cutoff=threshold,
                   abnormal=beta>.01 and (beta>caps[kind] or diffs[r]>threshold))
            for r,(beta,_,_) in patterns.items()}
