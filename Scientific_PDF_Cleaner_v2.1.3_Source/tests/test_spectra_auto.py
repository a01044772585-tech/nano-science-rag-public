"""Run with the MinerU Python environment. No paper data is required."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/chiral_rag/spectra'))
try:
    import auto
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest('Optional spectrum runtime missing') from exc


class SpectrumTests(unittest.TestCase):
    def test_reversed_axis(self):
        f=auto.fit([(0,'900'),(50,'600'),(100,'300'),(150,'0'),(200,'−300')],0,200)
        self.assertAlmostEqual(f(125),150)

    def test_reject_inconsistent_ticks(self):
        for labels in [['1','10','100'],['1','2','2'],['1','2','?'],['0','1','9','3']]:
            self.assertIsNone(auto.fit([(i*50,v) for i,v in enumerate(labels)],0,150))

    def test_frame_and_palette(self):
        g=np.full((520,800),255,np.uint8)
        auto.cv.rectangle(g,(100,75),(690,425),0,2)
        self.assertEqual(len(list(auto.frames(g))),1)
        rgb=np.full((350,590,3),255,np.uint8)
        for y,color in [(80,(255,0,0)),(160,(0,0,255))]:
            auto.cv.line(rgb,(0,y),(589,y+95),color,3)
        auto.cv.line(rgb,(25,30),(80,30),(0,150,0),3)
        self.assertEqual(set(auto.palette(rgb)),{'#ff0000','#0000ff'})

    def test_linepilot_checks_observed_columns_only(self):
        import linepilot
        rgb=np.full((11,4,3),255,np.uint8)
        rgb[3,:,:]=[255,0,0]
        curve={'color':'#ff0000','points':[[0,7],[1,None],[2,1],[3,7]]}
        linepilot.compare(rgb,[curve],[0,3,0,10],[(3,0,3,10)])
        self.assertEqual(curve['check']['shared'],2)
        self.assertEqual(curve['check']['within3'],1)

    def test_local_ocr(self):
        g=np.full((52,160),255,np.uint8)
        auto.cv.putText(g,'1200',(4,41),auto.cv.FONT_HERSHEY_SIMPLEX,1.5,0,3)
        self.assertEqual(auto.read(g),'1200')


if __name__=='__main__':
    unittest.main()
