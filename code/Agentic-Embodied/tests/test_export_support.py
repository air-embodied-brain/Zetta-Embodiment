import importlib.util
from pathlib import Path
import unittest
import numpy as np
spec=importlib.util.spec_from_file_location('support',Path(__file__).resolve().parents[1]/'export'/'support.py')
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
class SupportTests(unittest.TestCase):
 def test_measured_geometry(self):
  desk=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
  base=s.bounds_corners([-.2,-.2,.8],[.2,.2,.82])
  for offset,expected in [([0,0,0],True),([0,0,.1],False),([3,0,0],False),([0,0,-.1],False)]:
   with self.subTest(offset=offset):self.assertEqual(s.support_test(base+offset,desk,.8)['on_support'],expected)
 def test_partial_overlap(self):
  desk=np.array([[0,0],[1,0],[1,1],[0,1]])
  base=s.bounds_corners([.75,.25,0],[1.25,.75,.02])
  result=s.support_test(base,desk,0)
  self.assertAlmostEqual(result['support_overlap_fraction'],.5)
  self.assertTrue(result['on_support'])
  self.assertFalse(s.support_test(base+[.01,0,0],desk,0)['on_support'])
 def test_invalid(self):
  with self.assertRaises(ValueError):s.support_test([[float('nan'),0,0]],[[0,0],[1,0],[0,1]],0)
if __name__=='__main__':unittest.main()
