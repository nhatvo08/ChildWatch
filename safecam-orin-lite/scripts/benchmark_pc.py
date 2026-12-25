"""Smoke benchmark including file decode, UI, pose, tracking, privacy and review."""
from pathlib import Path
import tempfile
from time import perf_counter
import numpy as np
import torch
from PySide6.QtWidgets import QApplication

from src.ops.lab import device_info
from src.ingest.rwf import ROOT
from src.temporal.train import V2,write_report
from src.ops.ui import Window,SAMPLE
from src.temporal.inference import network
from src.ingest.manifest import ACTION_SAMPLE


def run(app,w,video):
    times = []
    start = perf_counter()
    w.open_video(video)
    if w.model_box.currentIndex():
        network(V2)
    else:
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
    report = dict(gpu=device_info(),clips=[])
    torch.cuda.reset_peak_memory_stats()
    for model,fall in (("baseline",False),("candidate",False),("candidate",True)):
        for path in (SAMPLE,ACTION_SAMPLE):
            with tempfile.TemporaryDirectory() as tmp:
                w = Window(vault_dir=Path(tmp))
                try:
                    w.model_box.setCurrentIndex(int(model=="candidate"))
                    w.fall_toggle.setChecked(fall)
                    w.show()
                    app.processEvents()
                    stats = dict(model=model,fall=fall,**run(app,w,path))
                    print(stats,flush=True)
                    report["clips"].append(stats)
                finally:
                    w.close()
    report["torch_peak_mib"] = round(torch.cuda.max_memory_allocated()/2**20,1)
    write_report(ROOT/"benchmark.json",report)


if __name__=="__main__":
    main()
