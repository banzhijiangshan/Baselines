"""ARGUS-style analysis of exported observations, sections 6 and Appendix B."""
from itertools import combinations
from math import erf, exp, log, sqrt
from statistics import mean, median, quantiles, stdev

from .data import PHASES, number, phase_means, window


def iterations(times, width=5, ratio=1.20, excess=1.10, min_side=4,
               regression=1.10, max_cv=.08):
    """L1. Zero-based half-open jitter intervals and the strongest stable change."""
    x = [number(v, True) for v in times]
    if width < 2 or min_side < 2 or not x:
        raise ValueError("invalid window")
    regions = []
    for i in range(len(x) - width + 1):
        sample = x[i:i+width]
        if max(sample) / min(sample) <= ratio:
            continue
        if regions and i <= regions[-1][1]:
            regions[-1][1] = i + width
        else:
            regions.append([i, i + width])
    bursts = []
    for lo, hi in regions:
        outside = x[:lo] + x[hi:]
        if not outside:
            continue
        threshold = excess * median(outside)
        start, length = lo, 0
        for i in range(lo, hi):
            if x[i] <= threshold:
                start = i + 1
            elif i - start + 1 > length:
                length, best = i - start + 1, start
        if length:
            bursts.append([best, best + length])
    # Prefix moments keep the full change-point scan linear.
    total, squared = [0.], [0.]
    for value in x:
        total.append(total[-1] + value)
        squared.append(squared[-1] + value * value)

    def stats(a, b):
        m = (total[b] - total[a]) / (b - a)
        return m, sqrt(max(0., (squared[b] - squared[a]) / (b-a) - m*m)) / m

    best_split, largest = None, regression
    for t in range(min_side, len(x)-min_side+1):
        left, lc = stats(0, t)
        right, rc = stats(t, len(x))
        if max(lc, rc) < max_cv and right/left > largest:
            best_split, largest = t, right/left
    return dict(jitter=bursts, change=best_split,
                regression_ratio=largest if best_split is not None else None)


def phases(rows, members, ticks=None, z_limit=1.4, fields=PHASES):
    """L2. Caller supplies a single parallel-role group, e.g. DP or EP."""
    data = window(rows, members, ticks)
    number(z_limit, True)
    n = len(data)
    max_z = (n-1)/sqrt(n)
    result, missing, candidates = {}, [], {}
    for field in tuple(fields) + ("ar",):
        values = phase_means(data, field)
        if values is None:
            missing.append(field)
            continue
        mu, sigma = mean(values.values()), stdev(values.values())
        cv = sigma / mu if mu else 0.
        z = {r: (v-mu)/sigma if sigma else 0. for r, v in values.items()}
        level = "balanced" if cv < .02 else "mild" if cv < .05 else "severe"
        result[field] = dict(mean_ms=values, cv=cv, level=level, z=z)
        if field != "ar" and cv >= .02:
            for r, score in z.items():
                if score > z_limit:
                    candidates.setdefault(r, []).append(field)
    # Explicit adaptation: long collective time alone is never a compute culprit.
    wait = result.get("ar")
    waiters, paired, conflicts = [], [], []
    if wait and wait["level"] != "balanced":
        times = wait["mean_ms"]
        waiters = [r for r, t in times.items() if t > mean(times.values())]
        for r in candidates:
            if waiters and times[r] < median(t for p, t in times.items() if p != r):
                paired.append(r)
            elif r in waiters:
                conflicts.append(r)
    state = ("insufficient_group" if max_z <= z_limit else
             "conflict" if conflicts else "partial" if missing else
             "candidate" if candidates else "unresolved" if waiters else "no_outlier")
    return dict(status=state, phase_stats=result, suspects=candidates,
                missing=missing, wait_candidates=waiters, peer_supported=paired,
                conflicting=conflicts, max_possible_z=max_z, z_limit=z_limit)


def by_role(rows, groups, ticks=None, z_limit=1.4):
    """Route named phases through caller-declared role groups."""
    if len({g["id"] for g in groups}) != len(groups):
        raise ValueError("duplicate group id")
    return {g["id"]: phases([v for v in rows if v["rank"] in g["members"]],
                            g["members"], ticks, z_limit, g.get("fields", PHASES))
            for g in groups}


def kernels(clusters, alpha=1.5, points=2048):
    """L3. One (role, kernel, stream). Inputs per rank: count,p50,p99 mixtures."""
    if len(clusters) < 2 or points < 128:
        raise ValueError("too few peers or integration points")
    number(alpha)
    models, bounds = {}, []
    for rank, parts in clusters.items():
        mix = []
        for c in parts:
            m = log(number(c["p50"], True))
            s = (log(number(c["p99"], True))-m)/2.326
            if s < 0:
                raise ValueError("p99 < p50")
            mix.append((number(c["count"], True), m, s))
            bounds += [m-8*s, m+8*s+s*s]
        if not mix:
            raise ValueError("empty mixture")
        models[rank] = mix
    low, high = min(bounds)-.02, max(bounds)+.02
    grid = [low + (high-low)*i/points for i in range(points+1)]
    grid = sorted(set(grid + [m for mix in models.values() for _, m, _ in mix]))
    dx = [exp(b)-exp(a) for a, b in zip(grid, grid[1:])]
    curves = {}
    for r, mix in models.items():
        count = sum(c for c, _, _ in mix)
        curves[r] = [sum(c*((1+erf((u-m)/(s*sqrt(2))))/2 if s else
                            (1. if u > m else .5 if u == m else 0.))
                         for c, m, s in mix)/count for u in grid]
    matrix = {r: {r: 0.} for r in curves}
    for a, b in combinations(curves, 2):
        dif = [abs(x-y) for x, y in zip(curves[a], curves[b])]
        matrix[a][b] = matrix[b][a] = sum(d*(x+y)/2 for d, x, y in zip(dx, dif, dif[1:]))
    score = {r: sum(row.values())/(len(row)-1) for r, row in matrix.items()}
    q1, _, q3 = quantiles(score.values(), method="inclusive")
    fence = q3 + alpha*(q3-q1)
    return dict(matrix=matrix, score=score, fence=fence,
                outliers=[r for r, x in score.items() if x > fence])
