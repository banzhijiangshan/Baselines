import json
import unittest
from pathlib import Path

from baselines import eroica as e


class Trigger(unittest.TestCase):
    def test_signature(self):
        m=e.IterationMatcher(repeats=3)
        out=[m.feed(x,i) for i,x in enumerate("DDOO"*4)]
        self.assertEqual(m.signature,"DDOO")
        self.assertEqual(out[-1],3)

    def test_threshold(self):
        d=e.Detector()
        for _ in range(49):
            self.assertIsNone(d.step(100))
        self.assertIsNone(d.step(350))
        self.assertEqual(d.step(101),"regression")

    def test_timeout(self):
        d=e.Detector()
        d.step(100)
        self.assertIsNone(d.idle(499))
        self.assertEqual(d.idle(500),"blocked")

    def test_trigger(self):
        x=json.loads(Path("examples/eroica.json").read_text())
        plans=e.schedule(**x)
        self.assertEqual(len(plans["windows"]),1)
        plan=plans["windows"][0]
        self.assertEqual([plan["start"],plan["stop"]],[5,7])
        self.assertEqual(plan["ranks"],x["members"])

    def test_sync_restore(self):
        c=e.Coordinator([0,1],lead=1,duration=2,budget=2)
        p=c.request(10,{0:"blocked"})
        receipts={}
        for rank in p["ranks"]:
            calls=[]
            for i in range(10,15):
                e.profile_step(p,rank,i,lambda:calls.append("+"),
                               lambda:calls.append("-"),lambda:calls.append(i))
            self.assertEqual(calls,[10,"+",11,12,"-",13,14])
            receipts[rank]=dict(steps=[11,12],restored=True)
        self.assertTrue(e.audit(p,receipts)["ok"])
        receipts[1]["restored"]=False
        self.assertFalse(e.audit(p,receipts)["ok"])
        self.assertIsNone(c.request(20,{1:"blocked"}))

    def test_exception_cleanup(self):
        calls=[]
        p=e.Coordinator([0]).request(1,{0:"regression"})
        with self.assertRaises(ZeroDivisionError):
            e.profile_step(p,0,p["start"],lambda:None,lambda:calls.append("stop"),lambda:1/0)
        self.assertEqual(calls,["stop"])

    def test_gap(self):
        r=e.schedule([dict(step=0,durations={"a":100})],["a","b"])
        self.assertEqual(r["coverage_gaps"],[0])
        self.assertFalse(r["windows"])

    def test_usage(self):
        self.assertEqual(e.critical_usage([0,.5,.5,.5,0,0]),[.5]*3)
        self.assertFalse(e.critical_usage([0,0,0]))

    def test_priority(self):
        events=[dict(name="p",kind="python",start=0,end=10,usage=[.3]*5),
                dict(name="c",kind="compute",start=1,end=9,usage=[.8]*5)]
        s=e.summarize(events,10)
        self.assertAlmostEqual(s["p"][0],.2)
        self.assertAlmostEqual(s["c"][0],.8)

    def test_peer(self):
        patterns={r:[.8,.8,.1] for r in range(6)}
        patterns[5]=[.8,.1,.1]
        result=e.localize(patterns,"compute")
        self.assertEqual([r for r,v in result.items() if v["abnormal"]],[5])
        self.assertTrue(e.localize({0:[.2,.3,.1]},"python")[0]["abnormal"])

    def test_aborted_window(self):
        p=e.Coordinator([0,1],lead=1,duration=4).request(1,{0:"blocked"})
        events=[]
        receipt=e.run_window(p,0,[2,3],lambda:events.append("on"),
                             lambda:events.append("off"),events.append)
        self.assertEqual(events,["on",2,3,"off"])
        self.assertTrue(receipt["restored"])
        self.assertFalse(e.audit(p,{0:receipt})["ok"])
        with self.assertRaises(ValueError):
            e.run_window(p,1,[2,4],lambda:None,lambda:events.append("end"),events.append)
        self.assertEqual(events[-1],"end")

    def test_q26_reader(self):
        from baselines.q26 import read_runs
        self.assertFalse(list(read_runs("PHASE live")))
        with self.assertRaises(ValueError):
            list(read_runs("PHASE live\nCOMPLETE 144"))
