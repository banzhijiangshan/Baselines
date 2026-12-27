import json
import os
import unittest
from pathlib import Path
from baselines import upstream


class Upstream(unittest.TestCase):
    @unittest.skipUnless(os.getenv("HESP_DIR"), "configure HESP_DIR")
    def test_information_per_cost(self):
        x=json.loads(Path("examples/hesp.json").read_text())
        r=upstream.hesp(**x,directory=os.environ["HESP_DIR"])
        self.assertEqual(r["choice"],"local")
        self.assertAlmostEqual(r["rankings"][0]["expected_information_gain_bits"],1.)
        self.assertIsNone(upstream.hesp(**x,directory=os.environ["HESP_DIR"],budget=0)["choice"])

    @unittest.skipUnless(os.getenv("SCOUT_C3"), "configure SCOUT_C3 and PyTorch")
    def test_c3(self):
        source=os.environ["SCOUT_C3"]
        self.assertEqual(list(upstream.scout([10.,10.1,9.9,60.],source)["bitmap"]),[0,0,0,1])
        self.assertEqual(upstream.scout([2,4],source,True)["status"].lower(),"inconclusive")
