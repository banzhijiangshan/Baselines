"""Explicit adapters for unmodified author code. Import only from pinned trees."""
import hashlib
import importlib.util
import sys
from pathlib import Path

from . import _hesp

PINS = {
    "core.py": "1ed728d936fb046f1d97630176921409e597604824ecc8cf4e74754e10976283",
    "selectors.py": "6194336614e704032df119abf45e6fdac49b85496a4195aa98a037a3908391a1",
    "c3.py": "aa1d20410606938fe7de0c14a7e5106172b3558da7c7c294af85a6a12b132924",
}


def _load(path, name):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != PINS[path.name]:
        raise ValueError("unexpected upstream source: "+path.name)
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        exec(compile(data, str(path), "exec"), mod.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    return mod


def hesp(prior, probes, directory, budget=None):
    directory = Path(directory)
    core = _load(directory/"core.py", _hesp.__name__+".core")
    selectors = _load(directory/"selectors.py", _hesp.__name__+".selectors")
    actions, rankings = {}, []
    for entry in probes:
        key, cost = entry["id"], entry["cost"]
        if key in actions:
            raise ValueError("duplicate probe")
        if budget is not None and cost > budget:
            continue
        a = core.Action(key, "job", "training", cost, entry["likelihoods"])
        bits = core.expected_information_gain(prior, a)
        actions[key] = a
        rankings.append(dict(action_id=key, score=bits/cost, cost=cost, expected_information_gain_bits=bits))
    pick = selectors.Selector("eig_cost").choose(rankings, prior, actions)
    return dict(choice=pick, rankings=rankings)


def scout(values, source, exact=False):
    c = _load(Path(source), "baselines._c3")
    mode = c.C3Mode.EXACT if exact else c.C3Mode.STATISTICAL
    answer = c.C3.classify_evidence(values, mode)
    return dict(status=answer.status.value, bitmap=answer.bitmap)
