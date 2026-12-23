import itertools
import json
from pathlib import Path
import unittest
from iasp.core import dove, parse, candidates, edit, joint_score, with_label
from iasp.__main__ import process


class Tests(unittest.TestCase):
    def setUp(self):
        self.row = json.loads(Path(__file__).with_name("example.jsonl").read_text())
        self.base = self.row["base"]

    def test_votes(self):
        for v,p,d,a in itertools.product(["real","fake"], repeat=4):
            self.assertEqual(dove(v,p,d,a), p if v!=p and p==d==a else v)

    def test_fixed(self):
        self.assertEqual(list(candidates(self.base,[self.base.replace("Fake","Real")])),[])
        self.assertEqual(edit(self.base,self.row["donors"],lambda *_:0),self.base)
        self.assertEqual(edit(self.base,self.row["donors"],lambda *_:-1),self.base)

    def test_single(self):
        result=process(self.row)
        self.assertEqual(result["report"],self.base.replace("Quiet floor.","Low hiss."))
        self.assertIn("Fake",result["messages"][-1]["content"])
        self.assertNotIn("Fake",self.row["messages"][-1]["content"])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            parse(self.base.replace("Noise","Missing"))
        with self.assertRaises(ValueError):
            process(dict(self.row,veri="real",arena="real"))

    def test_metric(self):
        self.assertAlmostEqual(joint_score([("real","fake",1.),("real","real",.8),("fake","fake",.9)]),65.)
