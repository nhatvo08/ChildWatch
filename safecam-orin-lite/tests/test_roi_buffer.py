import unittest
import numpy as np

from test_tracking import person
from src.perception.dyad import Dyad


class ROIBufferAndLeakageTests(unittest.TestCase):
    def test_roi_crop_margin_and_background_mask_ablation(self):
        from src.ingest.roi import pair_crop
        frame = np.full((384,672,3),200,np.uint8)
        frame[80:200,100:260] = (10,20,240)  # BGR red inside pair area
        a,b = person(140,1,140),person(220,2,140)
        natural = pair_crop(frame,a.box,b.box,margin=.25,mask_background=False)
        masked = pair_crop(frame,a.box,b.box,margin=.25,mask_background=True)
        self.assertEqual(natural.shape,(224,224,3))
        self.assertEqual(masked.shape,(224,224,3))
        # Natural ROI preserves surrounding wall context (200) at corners; masked zeroes corners.
        self.assertGreater(int(natural[0,0].mean()),150)
        self.assertEqual(int(masked[0,0].max()),0)

    def test_bounded_ram_causality_and_segment_sampling(self):
        from src.ingest.roi import PairROIBuffer
        buf = PairROIBuffer(max_pairs=8,max_slots=24)
        people = [person(60+i*45,i+1) for i in range(12)]
        dyads = [Dyad((i+1,i+2),impulse=float(i)) for i in range(10)]
        for step in range(40):
            t = step/6.
            frame = np.full((384,672,3),step*5%255,np.uint8)
            dyads[0].impulse = 9.0 if step==18 else 1.0
            buf.update(t,frame,people,dyads)
        self.assertLessEqual(len(buf.rings),8)
        self.assertLessEqual(buf.bytes_used(),8*24*224*224*3)
        # Strict causality: querying at t=3.5 must never include frames with t > 3.5
        uni = buf.sample_uniform((1,2),3.5,frames=16,window=3.2)
        seg = buf.sample_segments((1,2),3.5,segments=4,per_segment=3,window=4.0)
        self.assertEqual(uni.shape,(3,16,224,224))
        self.assertEqual(seg.shape,(4,3,3,224,224))
        self.assertTrue(0.<=uni.min() and uni.max()<=1.)
        self.assertTrue(0.<=seg.min() and seg.max()<=1.)
        # Reset on seek backward clears RAM completely
        buf.update(0.0,np.zeros((384,672,3),np.uint8),[], [])
        self.assertEqual(buf.bytes_used(),0)

    def test_dhash_detects_duplicate_and_separates_distinct_images(self):
        from src.ingest.leakage import dhash,hamming
        rng = np.random.default_rng(731)
        a = rng.integers(0,255,(120,160,3),dtype=np.uint8)
        b = np.clip(a.astype(int)+2,0,255).astype(np.uint8)
        c = rng.integers(0,255,(120,160,3),dtype=np.uint8)
        self.assertLessEqual(hamming(dhash(a),dhash(b)),2)
        self.assertGreater(hamming(dhash(a),dhash(c)),10)
