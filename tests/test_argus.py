import unittest
import json
from pathlib import Path

from baselines import argus
from baselines.data import window


class Signals(unittest.TestCase):
    def setUp(self):
        self.x = json.loads(Path("examples/argus.json").read_text())
        self.rows = self.x["rows"]

    def test_jitter(self):
        r = argus.iterations(self.x["times"])
        self.assertEqual(r["jitter"], [[12,13]])
        self.assertIsNone(r["change"])

    def test_stable_change(self):
        r = argus.iterations([10]*12+[20]*12)
        self.assertEqual(r["change"], 12)
        self.assertEqual(r["regression_ratio"], 2)

    def test_invalid_times(self):
        with self.assertRaises(ValueError):
            argus.iterations([1, float("nan")])

    def test_wait_is_not_cause(self):
        r = argus.phases(self.rows, range(4), [0])
        self.assertEqual(r["suspects"], {3:["compute"]})
        self.assertEqual(r["peer_supported"], [3])
        self.assertEqual(r["wait_candidates"], [0,1,2])
        self.assertAlmostEqual(r["phase_stats"]["compute"]["z"][3], 1.5)

    def test_communication_alone(self):
        for row in self.rows:
            row["compute_ms"] = 12
        self.assertEqual(argus.phases(self.rows, range(4))["status"], "unresolved")

    def test_partition(self):
        groups=[dict(id="a", members=[0,1]),dict(id="b", members=[2,3])]
        r=argus.by_role(self.rows,groups)
        self.assertEqual(r["a"]["phase_stats"]["compute"]["cv"],0)
        self.assertEqual(r["b"]["status"], "insufficient_group")
        self.assertEqual(r["b"]["suspects"], {})

    def test_invalid_window(self):
        for rows in [self.rows[:-1], self.rows+[self.rows[0]],
                     [dict(r, segment=r["rank"]) for r in self.rows],
                     [dict(r, observer_ms=1.) for r in self.rows]]:
            with self.assertRaises(ValueError):
                window(rows,range(4),[0])
        with self.assertRaises(ValueError):
            window(self.rows,range(4),[0,1])

    def test_missing_column(self):
        del self.rows[0]["fetch_ms"]
        self.assertIn("fetch",argus.phases(self.rows,range(4))["missing"])

    def test_distributions(self):
        r=argus.kernels(self.x["clusters"])
        self.assertEqual(r["outliers"],["3"])
        self.assertEqual(r["matrix"]["0"]["1"],0)
        self.assertGreater(r["matrix"]["0"]["3"],39)
        self.assertAlmostEqual(r["matrix"]["0"]["3"],r["matrix"]["3"]["0"])

    def test_constant_distributions(self):
        r=argus.kernels({i:[dict(count=3,p50=i,p99=i)] for i in [1,2]})
        self.assertAlmostEqual(r["matrix"][1][2],1.,places=2)
        self.assertEqual(r["outliers"],[])

    def test_reject_invalid_quantiles(self):
        with self.assertRaises(ValueError):
            argus.kernels({i:[dict(count=1,p50=2,p99=1)] for i in [1,2]})
