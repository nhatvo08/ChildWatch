"""Smoke benchmark including file decode, UI, pose, tracking, privacy and review."""
import json
from pathlib import Path
import tempfile
from time import perf_counter
import numpy as np
import torch
from PySide6.QtWidgets import QApplication

from src.ops.lab import RUN,device_info
from src.ops.ui import Window,SAMPLE
from src.temporal.inference import network
from src.ingest.external import excerpt,EXCERPTS


def run(app,w,video):
    times = []
    start = perf_counter()
    w.open_video(video)
    network()
    app.processEvents()
    warm = perf_counter()-start
    while w.advance.isEnabled():
        start = perf_counter()
        w.step()
        app.processEvents()
        if w.advance.isEnabled():
            times.append((perf_counter()-start)*1000)
    if not times or "hết video" not in w.status.text():
        raise RuntimeError(w.status.text())
    return dict(name=video.name,frames=len(times),warmup_s=round(warm,3),
                fps=round(1000/np.mean(times),2),p95_ms=round(float(np.percentile(times,95)),2),
                mean_ms=round(float(np.mean(times)),2),pending=len(w.vault.rows()))


def main():
    app = QApplication.instance() or QApplication([])
    report = dict(gpu=device_info(),clips=[],external={})
    with tempfile.TemporaryDirectory() as tmp:
        w = Window(vault_dir=Path(tmp))
        w.show()
        app.processEvents()
        torch.cuda.reset_peak_memory_stats()
        for path in [SAMPLE,SAMPLE.parents[2]/"violent/cam1/8.mp4"]:
            stats = run(app,w,path)
            print(stats,flush=True)
            report["clips"].append(stats)
        for name,(file,*_) in EXCERPTS.items():
            if not (SAMPLE.parents[3]/file).exists():
                continue
            w.open_video(SAMPLE)
            w.stream.close()
            w.stream = excerpt(name)
            w.source = "BEHAVE-"+name
            w.tracker.__init__()
            w.pairs.__init__()
            w.monitor.__init__()
            w.buffer.__init__()
            w.privacy.__init__()
            peak,seen = 0,0
            while w.advance.isEnabled():
                w.step()
                peak = max(peak,w.count)
                seen += bool(w.ranked)
            if "hết video" not in w.status.text():
                raise RuntimeError(w.status.text())
            report["external"][name] = dict(peak_people=peak,frames_with_pairs=seen,
                pending=sum(row["source"]==w.source for row in w.vault.rows()))
        report["torch_peak_mib"] = round(torch.cuda.max_memory_allocated()/2**20,1)
        w.close()
    print(report)
    (RUN/"benchmark.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
