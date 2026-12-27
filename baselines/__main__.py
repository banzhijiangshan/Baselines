"""Run on a JSON payload or on closed, label-free Probing windows."""
import argparse
import json
import os
import sys
from pathlib import Path

from . import argus, diviner, eroica, training, upstream
from .data import captures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["argus", "diviner", "eroica", "hesp", "scout", "capture"])
    parser.add_argument("path", help="JSON file, or - for stdin")
    parser.add_argument("--members", nargs="+", type=int, default=[0,1])
    parser.add_argument("--ticks", type=int, default=5)
    parser.add_argument("--model", action="store_true", help="request external Lead via environment")
    args = parser.parse_args()
    x = json.load(sys.stdin) if args.path=="-" else json.loads(Path(args.path).read_text())
    planner = diviner.model_plan if args.model else None
    if args.method=="capture":
        out=[]
        for event, rows in sorted(captures(x).items()):
            ticks = list(range(args.ticks))
            try:
                result = {"argus":argus.phases(rows, args.members, ticks)}
                if len(args.members)==2:
                    case=training.training_case(rows, args.members, ticks, event, job=rows[0].get("job","capture"))
                    result["diviner"]=training.investigate(case, planner)
            except ValueError as exc:
                result = {"status":"unusable", "reason":str(exc)}
            out.append(dict(event=event, **result))
    elif args.method=="argus":
        out = {}
        if "times" in x:
            out["l1"] = argus.iterations(x["times"], **x.get("detection",{}))
        if "rows" in x:
            out["l2"] = argus.by_role(x["rows"], x["groups"], x["ticks"], x.get("z_limit",1.4))
        if "clusters" in x:
            out["l3"] = argus.kernels(x["clusters"])
        if not out:
            parser.error("expected times, rows or clusters")
    elif args.method=="diviner":
        out=diviner.replay(x, planner)
    elif args.method=="eroica":
        out=eroica.schedule(**x)
    elif args.method=="hesp":
        out=upstream.hesp(directory=os.environ["HESP_DIR"], **x)
    else:
        out=upstream.scout(source=os.environ["SCOUT_C3"], **x)
    print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False))


if __name__=="__main__":
    main()
