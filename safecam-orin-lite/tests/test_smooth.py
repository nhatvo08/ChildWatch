from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import numpy as np
from test_tracking import person


class SmoothTests(unittest.TestCase):
    def test_batches_tail_order_and_bounded_pause(self):
        from src.perception.playback import Buffered,detect_batches
        class Fake:
            def batch(self,images):
                return [[person(100,int(i[0,0,0]))] for i in images]
        total = []
        def frames():
            for i in range(73):
                total.append(i)
                yield i/12,np.full((384,672,3),i,np.uint8)
        stream = Buffered(detect_batches(frames(),Fake()))
        try:
            a = next(stream)
            self.assertEqual(a[2][0].track,0)
            self.assertLessEqual(len(total),24)
            self.assertEqual([p[0].track for _,_,p in stream],list(range(1,73)))
        finally:
            stream.close()
        stream.close()

    def test_reader_propagates_failure_and_stops(self):
        from src.perception.playback import Buffered
        def batches():
            yield [(1,2,3)]
            raise ValueError("video lỗi")
        stream = Buffered(batches())
        try:
            self.assertEqual(next(stream),(1,2,3))
            with self.assertRaisesRegex(ValueError,"video lỗi"):
                next(stream)
        finally:
            stream.close()

    def test_threshold_and_pair_are_unambiguous(self):
        from test_review import app
        from src.ops.ui import Window
        with TemporaryDirectory() as tmp:
            w = Window(Path(tmp))
            try:
                w.display_score(None,(),.5)
                self.assertIn("Chưa",w.indicator.text())
                self.assertIn("50%",w.threshold_label.text())
                w.display_score(.499,(2,10),.5)
                self.assertIn("Dưới",w.indicator.text())
                w.display_score(.5,(3,41),.5)
                self.assertIn("xác minh",w.indicator.text().lower())
                self.assertIn("#41",w.indicator.text())
                self.assertEqual(w.vault.rows(),[])
            finally:
                w.close()

    def test_zoom_hysteresis_avoids_pingpong_but_switches_on_sustained_shift(self):
        from src.perception.detail import choose_quadrant
        def crowd(quad,count):
            row,col = quad
            xs = [col*336+30+i*42 for i in range(count)]
            y = row*192+55
            out = []
            for idx,x in enumerate(xs):
                p = person(x,idx,y,.35)
                p.box = np.array([x-16,y-45,x+16,y+45],np.float32)
                out.append(p)
            return out
        activity = np.zeros((2,2))
        state = {}
        # Establish quadrant (0,1)
        for _ in range(10):
            q = choose_quadrant(crowd((0,1),5)+crowd((1,0),3),activity,state)
        self.assertEqual(q,(0,1))
        # Brief 2-frame dip should NOT switch away from (0,1)
        for _ in range(2):
            q = choose_quadrant(crowd((0,1),2)+crowd((1,0),5),activity,state)
            self.assertEqual(q,(0,1))
        # Sustained shift to (1,0) eventually switches cleanly
        switched = False
        for _ in range(30):
            q = choose_quadrant(crowd((0,1),1)+crowd((1,0),6),activity,state)
            if q==(1,0):
                switched = True
                break
        self.assertTrue(switched)

    def test_false_positive_filters_preserve_real_and_occluded_cases(self):
        from src.temporal.inference import Monitor
        from src.perception.dyad import Dyad
        from test_inference import series
        # 1) Transient single-window spike across 4 observed windows -> NORMAL
        scores = iter([.62,.31,.12,.04])
        m = Monitor(lambda x:next(scores))
        events = []
        for t,d in series():
            events.extend(m.tick(t,[d]))
        self.assertEqual(events[0].stage,"NORMAL")
        # 2) Stationary distant pair after K flick -> PLAY_VETOED
        m2 = Monitor(lambda x:.85)
        d = Dyad((1,2))
        events = []
        for i in range(26):
            d.trigger = "K" if i==0 else ""
            a,b = person(90),person(175)  # 85 / 40 = 2.125 torso heights apart, stationary
            d.history.append((i/10,np.stack([a.joints,b.joints])))
            events.extend(m2.tick(i/10,[d]))
        self.assertEqual(events[0].stage,"PLAY_VETOED")
        # 3) Co-walking veto still works even if briefly interrupted early in the window
        m3 = Monitor(lambda x:.92)
        d3 = Dyad((1,2))
        events = []
        for i in range(26):
            d3.trigger = "K" if i==0 else ""
            a,b = person(90+2*i),person(160+2*i)
            d3.history.append((i/10,np.stack([a.joints,b.joints])))
            # Drop at t=0.4..0.7 to trigger s.interrupted, then continuous co-walking 0.8..2.5
            events.extend(m3.tick(i/10,[] if 4<=i<=7 else [d3]))
        self.assertEqual(events[0].stage,"PLAY_VETOED")

    def test_vault_cache_avoids_redundant_decrypt_and_reflects_external_updates(self):
        from src.notify import store
        from test_review import event,images
        with TemporaryDirectory() as tmp:
            v = store.Vault(Path(tmp))
            photos = images()
            k1 = v.add("src",event(1,"YELLOW_LOG"),photos)
            k2 = v.add("src",event(8,"YELLOW_LOG"),photos)
            with patch.object(store,"decode",wraps=store.decode) as dec:
                rows = v.rows()
                self.assertEqual(len(rows),2)
                self.assertEqual(dec.call_count,0)
                k3 = v.add("src",event(16,"YELLOW_LOG"),photos)
                self.assertEqual(dec.call_count,0)
            # External Vault instance updates k1 -> cache invalidates automatically
            other = store.Vault(Path(tmp))
            other.decide(k1,"no","kiểm tra")
            self.assertEqual(v.read(k1)["decision"],"no")
            self.assertEqual(len(v.rows()),3)
            self.assertTrue(k2 and k3)
