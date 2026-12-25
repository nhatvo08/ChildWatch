"""Two short BEHAVE excerpts for a separate qualitative smoke test, never training."""
import cv2

from src.ops.lab import DATA

# University of Edinburgh markup.txt, 25 Hz. Multi-person frame labels only.
EXCERPTS = {"WalkTogether": ("1-11200.avi",1,4992,5260),
            "Fight": ("35450-47160.avi",35450,41899,41999)}


def excerpt(name):
    path,offset,first,last = EXCERPTS[name]
    video = cv2.VideoCapture(str(DATA / "raw" / path))
    try:
        if not video.isOpened() or video.get(cv2.CAP_PROP_FPS) != 25:
            raise ValueError("Cần nguồn BEHAVE 25 fps")
        start = first-offset-40
        video.set(cv2.CAP_PROP_POS_FRAMES,start)
        for i in range(start,last-offset+41):
            ok,image = video.read()
            if not ok:
                raise ValueError("Thiếu khung BEHAVE")
            if (i-start)%2 == 0:
                yield (i-start)/25,cv2.resize(image,(672,384))
    finally:
        video.release()
