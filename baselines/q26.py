"""Replay T5 requests, with no profiling side effects, on completed Q26 step logs."""
import json
from pathlib import Path
from sys import argv

from .eroica import schedule


def read_runs(log):
    lines = log.splitlines()
    if "COMPLETE 144" not in lines:
        return
    stream = {}
    for line in lines:
        if line.startswith("PHASE "):
            phase = line[6:]
            if phase in stream:
                raise ValueError("duplicate phase")
            stream[phase] = ([], set())
        elif line.startswith("BLOCK "):
            i, _, _, _, ts, _, _ = json.loads(line[6:])
            frames, _ = stream[phase]
            if len(ts) != 2 or len(frames) != 32*(i-1) or any(len(x[2])!=32 for x in ts):
                raise ValueError("incomplete timing")
            for left, right in zip(ts[0][2], ts[1][2]):
                frames.append(dict(step=len(frames), durations={0:left*1000,1:right*1000}))
        elif line.startswith("PROOF "):
            row = line.split()
            if row[-1] != "hccl" or row[2] != "1568":
                raise ValueError("unexpected backend or count")
            stream[phase][1].add(int(row[1]))
    if len(stream) != 3:
        raise ValueError("incomplete job")
    for name, (frames, peers) in stream.items():
        if len(frames)!=1536 or peers != {0,1}:
            raise ValueError("missing blocks or proof")
        yield name, frames[128:]  # remove the four marked warm-up blocks


def replay(root):
    found = set()
    for p in sorted(Path(root).rglob("paired*-*-*")):
        if not p.is_file():
            continue
        for name, steps in read_runs(p.read_text()):
            batch = p.name.split("-")[0]
            if (batch,name) in found:
                raise ValueError("duplicate archive: "+batch)
            found.add((batch,name))
            r=schedule(steps,[0,1])
            yield dict(batch=batch,phase=name,steps=len(steps),windows=r["windows"],
                       rejected_requests=len(r["suppressed"]),gaps=r["coverage_gaps"])


if __name__ == "__main__":
    rows=list(replay(argv[1]))
    if not rows:
        raise SystemExit("no completed Q26 archives")
    print(json.dumps(rows, indent=2))
