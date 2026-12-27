import json
import unittest
from pathlib import Path
from time import sleep
from unittest.mock import patch

from baselines import diviner as d
from baselines import training


class Workflow(unittest.TestCase):
    def setUp(self):
        self.case=json.loads(Path("examples/diviner.json").read_text())

    def test_failed_then_replan(self):
        r=d.replay(self.case)
        self.assertEqual(r["status"],"complete")
        self.assertEqual(r["citations"]["fetch"]["positive"],["retry"])
        self.assertEqual(r["states"]["compute"],"refuted")
        self.assertEqual(r["spent"],3)

    def test_budget(self):
        self.case["budget"]=2
        r=d.replay(self.case)
        self.assertEqual(r["status"],"partial")
        self.assertEqual(r["stop_reason"],"budget")
        self.assertEqual(r["states"]["compute"],"unresolved")

    def test_gate(self):
        for change in [{"source":"incorrect"},{"status":"partial"},{"stale":True},
                       {"scope":{}},{"contaminated":True},{"status":"failed"}]:
            with self.subTest(change=change):
                reply=self.case["replies"]["retry"]
                before=reply.copy()
                reply.update(change)
                r=d.replay(self.case)
                self.assertEqual(r["unanswered"],["fetch","compute"])
                self.case["replies"]["retry"]=before

    def test_empty_scoped(self):
        self.case["replies"]["retry"].update(status="empty",values={})
        self.assertEqual(d.replay(self.case)["states"]["fetch"],"unresolved")
        self.case["tools"][-1]["absence_refutes"]=True
        self.assertEqual(d.replay(self.case)["states"]["fetch"],"refuted")

    def test_required_cross_check(self):
        self.case["tools"][-1]["required"]=True
        self.case["replies"]["timing"].update(status="data",values={"compute":True,"fetch":False})
        r=d.replay(self.case)
        self.assertEqual(r["states"]["fetch"],"conflict")
        self.assertNotIn("fetch",r["claims"])
        self.assertEqual(r["status"],"partial")

    def test_exclusion(self):
        self.case["exclusive"]=[["compute","fetch"]]
        self.case["replies"]["retry"]["values"]["compute"]=True
        self.assertEqual(d.replay(self.case)["states"]["fetch"],"conflict")

    def test_prior_does_not_establish_facts(self):
        hist=[dict(scope={},reviewed_at=5,approved=True,tags=["a"],skills=["x"])]
        self.assertEqual(d.precedent_order(hist,["a"],4,{"k":1}),[])
        self.assertEqual(d.precedent_order(hist,["a"],10,{"k":1}),["x"])
        self.case.update(budget=0,tags=["a"],history=hist)
        self.assertEqual(d.replay(self.case)["status"],"abstain")

    def test_denied(self):
        self.case["tools"][0]["permission"]=False
        self.assertEqual(d.replay(self.case)["stop_reason"],"denied")

    def test_no_hidden_results(self):
        def lead(view, seconds):
            self.assertNotIn("replies",view)
            self.assertNotIn("values",view["menu"][0])
            return ["invented"]
        self.assertEqual(d.replay(self.case,lead)["stop_reason"],"invalid_plan")

    def test_inline(self):
        with patch.dict("os.environ", BASELINE_SERIAL_REPLAY="1"):
            r=d.replay(self.case)
        self.assertEqual(r["dispatch"],"inline")
        self.assertEqual(r["claims"],["late","fetch"])

    def test_timeout(self):
        from threading import Thread
        t=Thread(target=lambda: None)
        try:
            t.start()
        except RuntimeError as exc:
            if "can't start new thread" in str(exc):
                self.skipTest("container has no Python threads; run live timeout on host")
            raise
        t.join()
        self.case["deadline_ms"]=5
        def read(tool,scope):
            sleep(.05)
            return self.case["replies"][tool]
        r=d.investigate(self.case,read)
        self.assertEqual(r["stop_reason"],"deadline")
        self.assertEqual(r["claims"],[])

    @patch.dict("os.environ",BASELINE_CHAT_URL="http://localhost/test",BASELINE_MODEL="simulated")
    @patch("baselines.diviner.urlopen")
    def test_chat(self,request):
        request.return_value.__enter__.return_value.read.return_value=json.dumps(
            {"choices":[{"message":{"content":'{"tools":["wait"]}'}}]})
        self.assertEqual(d.model_plan({},1),["wait"])

    def test_phase_missing(self):
        rows=[dict(rank=0,tick=0,ar_ms=80,compute_ms=5,dispatch_ms=1),
              dict(rank=1,tick=0,ar_ms=1,compute_ms=5,dispatch_ms=1)]
        case=training.training_case(rows,[0,1],[0],1)
        self.assertEqual(training.investigate(case)["level"],"rank_only")
        rows[1].update(fetch_ms=80,compute_ms=50)
        rows[0].update(fetch_ms=1)
        r=training.investigate(training.training_case(rows,[0,1],[0],1))
        self.assertEqual(r["stages"],["compute","fetch"])
        self.assertEqual(r["level"],"verified")

    def test_stop_on_cancellation(self):
        def fail(*args):
            raise AssertionError("unexpected request")
        result=d.investigate(self.case,fail,cancelled=lambda:True)
        self.assertEqual(result["stop_reason"],"cancelled")
        self.assertEqual(result["spent"],0)

    def test_stop_on_required_failure(self):
        self.case["tools"][1]["required"]=True
        r=d.replay(self.case)
        self.assertEqual(r["unmet"],["timing"])
        self.assertEqual(r["status"],"partial")
