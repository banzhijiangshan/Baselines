"""Public, label-free observations. One group and one closed interval per call."""
import math
from collections import defaultdict
from statistics import mean

PHASES = ("fetch", "compute", "dispatch")


def number(value, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("expected a numeric measurement")
    if not math.isfinite(value) or value < 0 or (positive and not value):
        raise ValueError("invalid measurement")
    return value


def window(rows, members, ticks=None):
    members = tuple(members)
    if len(set(members)) != len(members) or len(members) < 2:
        raise ValueError("declare at least two distinct comparable peers")
    data = {r: {} for r in members}
    identities = set()
    for row in rows:
        r, t = row["rank"], row["tick"]
        if r not in members or t in data[r]:
            raise ValueError("unexpected rank or duplicate rank/tick")
        identities.add(tuple(row.get(k) for k in ("job", "scope", "trial", "segment", "group")))
        if row.get("partial") or row.get("stale") or number(row.get("observer_ms", 0)):
            raise ValueError("unusable observation")
        data[r][t] = row
    if len(identities) != 1:
        raise ValueError("mixed or empty window")
    expected = set(ticks) if ticks is not None else set(data[members[0]])
    if not expected or any(set(v) != expected for v in data.values()):
        raise ValueError("incomplete coverage")
    return {r: [v[t] for t in sorted(expected)] for r, v in data.items()}


def phase_means(data, field):
    key = field + "_ms"
    if any(row.get(key) is None for rows in data.values() for row in rows):
        return None
    return {r: mean(number(row[key]) for row in rows) for r, rows in data.items()}


def captures(rows):
    """Project a Probing timings.json capture, never accepting injection labels."""
    groups = defaultdict(list)
    names = {"rank", "tick", "trial", "segment", "job", "scope", "group", "observer_ms",
             "partial", "stale", "ar_ms", "fetch_ms", "compute_ms", "dispatch_ms"}
    for row in rows:
        event = row.get("trial", row.get("segment"))
        if event is None:
            raise ValueError("missing event id")
        groups[event].append({k: row[k] for k in names.intersection(row)})
    return groups
