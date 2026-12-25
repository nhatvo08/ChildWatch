"""Offline PC viewer. All track IDs are local to the current video."""
import json
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from functools import cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QFontDatabase, QImage, QPixmap
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFileDialog,
    QFrame, QHBoxLayout, QLabel, QPushButton, QStackedWidget, QVBoxLayout, QWidget)

from src.ops.lab import DATA, config
from src.notify.review import Review
from src.temporal.train import REPORT
from src.temporal.inference import Monitor
from src.privacy.privacy import Privacy,Buffer
from src.perception.pose import Pose, read_video
from src.perception.tracking import Tracker
from src.perception.dyad import Pairs

SAMPLE = DATA / "raw/violence-detection-dataset/non-violent/cam1/1.mp4"
STYLE = """
QWidget {font: 14px "Segoe UI"; color:#203f40; background:#f3f6f4}
QFrame#rail {background:#132f37}
#rail QLabel {background:transparent;color:#afd0c8}
#rail #brand {font-size:23px;font-weight:700;color:white}
#rail QPushButton {text-align:left;background:transparent;color:#d7e8e4;padding:12px}
#rail QPushButton:checked,#rail QPushButton:hover {background:#27534f;color:#87edd0}
#card {background:white;border-radius:16px}
#card QLabel, QCheckBox {background:transparent}
#title {font-size:26px;font-weight:700}
#label {color:#10745e;font-weight:700;letter-spacing:1px;font-size:12px}
#metric {font-size:19px;font-weight:600}
#muted {color:#55706c}
QPushButton,QComboBox {background:#e5efeb;font-weight:600;border:none;border-radius:8px;padding:9px 13px}
QPushButton:hover {background:#cde5dc}
QPushButton#primary {background:#116757;color:white}
QPushButton#primary:hover {background:#0a5344}
QPushButton:disabled, QPushButton#primary:disabled {color:#798b87;background:#eef2ef}
QListWidget,QLineEdit {background:white;border:1px solid #dee7e4;border-radius:10px;padding:5px}
QListWidget::item {height:32px;padding-left:8px}
QListWidget::item:selected {background:#d6f0e6;color:#145549;border-radius:6px}
#card #canvas {background:#112c33;color:#aff1da;font-size:18px;border-radius:10px}
QCheckBox {spacing:5px}
QCheckBox::indicator:checked {background:#18765e;border:3px solid #b7e6d6;border-radius:4px}
QCheckBox::indicator:unchecked {border:1px solid #9dbcb3;border-radius:4px;background:white}
"""
BONES = [(0,5),(0,6),(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),
         (11,12),(11,13),(13,15),(12,14),(14,16)]


def label(text, kind=""):
    w = QLabel(text)
    w.setObjectName(kind)
    w.setTextFormat(Qt.PlainText)
    return w


def button(text, action, primary=False):
    w = QPushButton(text)
    w.setCursor(Qt.PointingHandCursor)
    w.clicked.connect(lambda checked=False: action())
    if primary:
        w.setObjectName("primary")
    return w


def panel(layout, name="card", pad=18):
    w = QFrame()
    w.setObjectName(name)
    box = layout(w)
    box.setContentsMargins(pad, pad, pad, pad)
    box.setSpacing(14)
    return w, box


def pixmap(frame):
    img = np.ascontiguousarray(frame)
    h,w = img.shape[:2]
    return QPixmap.fromImage(QImage(img.data, w, h, w*3, QImage.Format_BGR888).copy())


@cache
def detector():
    return Pose()


class Window(Review,QWidget):
    def __init__(self,vault_dir=None):
        super().__init__()
        if "Segoe UI" not in QFontDatabase.families():
            for name in ("segoeui", "segoeuib", "seguisym"):
                QFontDatabase.addApplicationFont(f"C:/Windows/Fonts/{name}.ttf")
        cv2.setNumThreads(1)
        self.face_pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix="YuNet")
        self.setWindowTitle("ChildWatch  ·  Phòng thử nghiệm PC")
        self.resize(1310, 800)
        self.setStyleSheet(STYLE)
        self.fps = config()["fps"]
        self.path = self.stream = self.original = None
        self.playing = self.busy = False
        self.time, self.count = 0., 0
        self.timer = QTimer(self, singleShot=True)
        self.timer.timeout.connect(self.step)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0,0,0,0)
        rail, self.nav = panel(QVBoxLayout,"rail")
        rail.setFixedWidth(218)
        self.nav.addWidget(label("◉  ChildWatch", "brand"))
        self.nav.addSpacing(24)
        self.nav.addWidget(label("THỬ NGHIỆM  /  PC", "label"))
        self.buttons = QButtonGroup(self)
        self.pages = QStackedWidget()
        self.pages.setContentsMargins(18,15,24,18)
        outer.addWidget(rail)
        outer.addWidget(self.pages,1)
        self.viewer = self.page("Phân tích video")
        heading = QHBoxLayout()
        heading.addWidget(label("Phân tích video","title"))
        heading.addStretch()
        heading.addWidget(button("Dùng video mẫu",lambda:self.open_video(SAMPLE)))
        heading.addWidget(button("+  Mở video", self.browse, True))
        self.viewer.addLayout(heading)
        self.status = label("Chọn video trên máy để bắt đầu.","muted")
        self.viewer.addWidget(self.status)
        body = QHBoxLayout()
        body.setSpacing(16)
        self.viewer.addLayout(body,1)
        video, stack = panel(QVBoxLayout)
        body.addWidget(video,1)
        self.canvas = label("◎\n\nChờ video  ·  672 × 384","canvas")
        self.canvas.setMinimumSize(565,320)
        self.canvas.setAlignment(Qt.AlignCenter)
        self.canvas.setSizePolicy(self.canvas.sizePolicy().Policy.Ignored,
                                  self.canvas.sizePolicy().Policy.Ignored)
        stack.addWidget(self.canvas,1)
        self.trace = label("")
        self.trace.setFixedHeight(44)
        self.trace.setScaledContents(True)
        stack.addWidget(self.trace)
        control = QHBoxLayout()
        self.play = button("Phát", self.toggle, True)
        self.rewind = button("Về đầu",lambda:self.open_video(self.path))
        self.advance = button("Tiến 1 khung",self.step)
        self.speed = QComboBox()
        self.speed.addItems(["0.5×","1×","2×"])
        self.speed.setCurrentIndex(1)
        self.clock = label("0.00 s","muted")
        for b in (self.play,self.rewind,self.advance,self.speed,self.clock):
            control.addWidget(b)
        stack.addLayout(control)
        side, self.details = panel(QVBoxLayout)
        side.setFixedWidth(265)
        body.addWidget(side)
        self.details.addWidget(label("THEO DÕI  /  TỨC THỜI","label"))
        self.totals = label("0 người  ·  0 cặp","metric")
        self.details.addWidget(self.totals)
        self.performance = label("Chưa có phép đo","muted")
        self.details.addWidget(self.performance)
        self.details.addWidget(label("CẶP ƯU TIÊN  /  K · B","label"))
        self.pair_info = label("Đang chờ dữ liệu")
        self.details.addWidget(self.pair_info)
        self.indicator = label("Chưa có điểm mô hình","muted")
        self.indicator.setWordWrap(True)
        self.details.addWidget(self.indicator)
        self.details.addStretch()
        self.details.addWidget(label("LỚP HIỂN THỊ","label"))
        self.toggles = {}
        for key, title in [("bone","Khung xương"),("track","ID tạm thời"),
                           ("trail","Quỹ đạo"),("box","Khung người"),("pair","Liên kết cặp"),
                           ("video","Hình ảnh video"),("safe","Che mặt khi xem")]:
            check = QCheckBox(title)
            check.setChecked(key!="safe")
            check.toggled.connect(self.render)
            self.toggles[key] = check
            self.details.addWidget(check)
        self.viewer.addWidget(label("K   Xung lực tay       B   Tiếp xúc kéo dài / vây quanh       •   Cần người xác minh", "muted"))
        self.training = self.page("Huấn luyện")
        self.training.addWidget(label("Kết quả huấn luyện","title"))
        self.training.addWidget(label("AIRTLab   /   Nghiên cứu trên PC   /   Chưa có tập kiểm thử độc lập theo người", "muted"))
        results, summary = panel(QVBoxLayout)
        self.training.addWidget(results,1)
        self.quality = label("Chưa có kết quả","metric")
        self.quality.setWordWrap(True)
        summary.addWidget(self.quality)
        self.chart = label("")
        self.chart.setScaledContents(True)
        self.chart.setFixedHeight(180)
        summary.addWidget(self.chart)
        summary.addWidget(label("Xanh   F1 trên tập chọn mô hình       •       Cam   Hàm mất mát khi train (chuẩn hóa theo đỉnh)", "muted"))
        self.confusion = label("")
        summary.addWidget(self.confusion)
        summary.addWidget(button("Đọc lại báo cáo",self.reload_metrics))
        self.reload_metrics()
        self.setup_review(vault_dir)
        self.nav.addStretch()
        self.nav.addWidget(label("●   Chế độ quan sát\n     Chỉ lưu trên máy"))
        self.buttons.button(0).click()
        self.controls(False)

    def reload_metrics(self):
        if not REPORT.exists():
            return
        stats = json.loads(REPORT.read_text("utf8"))
        test = stats["test"]["scene"]
        history = stats["history"]
        self.quality.setText(
            f"DyadGCN-Lite    /    {stats['parameters']:,} tham số    /    Chọn vòng {stats['best_epoch']} trên {len(history)}\n\n"
            f"Theo cảnh    ·    F1 {test['f1']:.1%}     Precision {test['precision']:.1%}     Recall {test['recall']:.1%}")
        self.confusion.setText(
            f"Dương đúng   {test['tp']}       Âm đúng   {test['tn']}       Báo nhầm   {test['fp']}       Bỏ sót   {test['fn']}\n\n"
            "Điểm trung bình theo cảnh ở ngưỡng 0,5. Kết quả chưa đo toàn bộ quy trình cảnh báo.")
        chart = np.full((180,700,3),(247,249,246),np.uint8)
        for y in range(10,171,40):
            cv2.line(chart,(0,y),(700,y),(228,233,224))
        for key,color in (("loss",(37,140,221)),("val_f1",(103,114,16))):
            peak = max(r["loss"] for r in history) if key=="loss" else 1
            xy = np.int32([(8+i*684/max(1,len(history)-1),170-r[key]*160/peak)
                           for i,r in enumerate(history)])
            cv2.polylines(chart,[xy],False,color,3,cv2.LINE_AA)
        self.chart.setPixmap(pixmap(chart))

    def page(self, name):
        page = QWidget()
        index = self.pages.addWidget(page)
        btn = button(name, lambda:self.select(index))
        btn.setCheckable(True)
        self.buttons.addButton(btn,index)
        self.nav.insertWidget(index+3,btn)
        layout = QVBoxLayout(page)
        layout.setSpacing(14)
        return layout

    def select(self,index):
        self.pause()
        self.pages.setCurrentIndex(index)
        if index==2:
            self.refresh()

    def browse(self):
        self.pause()
        path,_ = QFileDialog.getOpenFileName(self,"Mở video","","Video (*.mp4 *.avi *.mov *.mkv)")
        if path:
            self.open_video(Path(path))

    def pause(self):
        self.timer.stop()
        self.playing = False
        self.play.setText("Phát")

    def toggle(self):
        if self.playing:
            self.pause()
        else:
            self.playing = True
            self.play.setText("Tạm dừng")
            self.timer.start(0)

    def controls(self, ready):
        for b in (self.play,self.advance):
            b.setEnabled(ready)
        self.rewind.setEnabled(bool(self.path))

    def open_video(self,path):
        self.pause()
        if self.stream:
            self.stream.close()
        self.source = self.original = None
        self.previews.clear()
        for photo in self.photos:
            photo.clear()
        self.missed.setEnabled(False)
        self.tracker, self.pairs = Tracker(self.fps), Pairs()
        self.people, self.ranked = [], []
        self.monitor,self.privacy,self.buffer = Monitor(),Privacy(),Buffer()
        self.safe = np.zeros((384,672,3),np.uint8)
        self.signal = deque(maxlen=120)
        self.path, self.stream = path, read_video(path,self.fps)
        self.canvas.clear()
        self.trace.clear()
        self.count,self.time = 0,0
        self.totals.setText("0 người  ·  0 cặp")
        self.pair_info.setText("Đang chờ dữ liệu")
        self.status.setText("Đang nạp video và mô hình…")
        self.controls(False)
        self.busy = True
        self.step()

    def step(self):
        self.busy = True
        start = perf_counter()
        try:
            self.time, image = next(self.stream)
            self.original = image
            need_mask = self.time+1e-6 >= self.buffer.due or self.toggles["safe"].isChecked()
            pending = self.face_pool.submit(self.privacy.faces,image) if need_mask else None
            boxes = self.boxes = detector()(image)
            if need_mask:
                self.safe = self.privacy.apply(image,boxes,pending)
            else:
                self.safe = None
                # Age the previous masks even if this frame is never recorded.
                self.privacy.recent.append(np.zeros(image.shape[:2],np.uint8))
            self.people = self.tracker.update(self.time,boxes)
            self.buffer.add(self.time,self.safe,self.people,preview=image)
            self.count = len(self.people)
            self.ranked = self.pairs.step(self.time,self.people)
            self.events = self.monitor.tick(self.time,self.ranked)
            scores = [s.scores[-1] for s in [*self.monitor.states.values(),*self.events]
                      if s.scores and s.scores[-1] is not None]
            self.indicator.setText(f"Điểm cao nhất   {max(scores):.2f} / 1" if scores else
                                   "Đang quan sát" if self.monitor.states else "Chưa có điểm mô hình")
            self.update_review()
            if any(s.stage=="YELLOW_WATCH" for s in self.monitor.states.values()):
                self.indicator.setText("Vượt ngưỡng · Đang kiểm tra thêm")
            if self.privacy.failed:
                self.indicator.setText("Lỗi che mặt · Đã chặn ảnh lưu")
            self.signal.append((max((p.impulse for p in self.ranked),default=0),
                                max(scores,default=0)))
            self.render()
            self.clock.setText(f"{self.time:.2f} s")
            self.status.setText(f"{self.path.name[:52]}    /    {self.fps} fps    /    Xanh   Xung lực tay     •     Cam   Điểm mô hình")
            self.totals.setText(f"{self.count} người  ·  {len(self.ranked)} cặp")
            self.pair_info.setText("\n".join(
                f"#{p.key[0]} ↔ #{p.key[1]}    {p.distance:.2f} thân    {p.trigger or '·'}"
                for p in self.ranked) or "Chưa có cặp phù hợp")
            ms = (perf_counter()-start)*1000
            self.performance.setText(f"{ms:.1f} ms / khung")
            self.controls(True)
            if self.playing:
                period = 1000/self.fps/[.5,1,2][self.speed.currentIndex()]
                self.timer.start(max(1,round(period-ms)))
        except StopIteration:
            self.pause()
            self.controls(False)
            self.status.setText("Đã phát hết video")
            for event in self.monitor.finish():
                self.capture_event(event,event.start)
        except Exception as error:
            self.pause()
            self.controls(False)
            self.status.setText(f"Không thể phân tích · {str(error)[:100]}")
        finally:
            self.busy = False

    def render(self):
        if not self.stream:
            return
        img = np.full((384,672,3),(51,44,17),np.uint8)
        show = {k:w.isChecked() for k,w in self.toggles.items()}
        if show["video"] and self.original is not None:
            if show["safe"] and self.safe is None:
                self.safe = self.privacy.apply(self.original,self.boxes)
            img = self.safe.copy() if show["safe"] else self.original.copy()
        centers = {}
        for p in self.people:
            color = [(156,234,84),(88,190,255),(245,173,148)][p.track%3]
            a,b,c,d = p.box.astype(int)
            centers[p.track] = ((a+c)//2,(b+d)//2)
            if show["box"]:
                cv2.rectangle(img,(a,b),(c,d),color,1)
            if show["track"]:
                cv2.putText(img,f"#{p.track}",(a,max(b-6,16)),0,.55,color,2,cv2.LINE_AA)
            if show["trail"]:
                xy = np.int32([(x,y) for _,x,y in self.tracker.trails[p.track]])
                cv2.polylines(img,[xy],False,color,1,cv2.LINE_AA)
            if show["bone"]:
                xy = p.joints[:,:2].astype(int)
                for i,j in BONES:
                    if min(p.joints[[i,j],2]) >= .25:
                        cv2.line(img,tuple(xy[i]),tuple(xy[j]),color,2,cv2.LINE_AA)
                for point in xy[p.joints[:,2] >= .25]:
                    cv2.circle(img,tuple(point),3,(244,245,245),-1,cv2.LINE_AA)
        if show["pair"]:
            for p in self.ranked:
                a,b = (centers[i] for i in p.key)
                cv2.line(img,a,b,(40,151,255) if p.trigger else (159,151,97),2,cv2.LINE_AA)
        self.canvas.setPixmap(pixmap(img).scaled(self.canvas.size(),Qt.KeepAspectRatio,Qt.SmoothTransformation))
        chart = np.full((44,600,3),(245,248,245),np.uint8)
        for i,(x,score) in enumerate(self.signal):
            cv2.line(chart,(5*i,43),(5*i,int(42-min(x,8)*5)),(95,128,23),3)
            if score:
                cv2.circle(chart,(5*i,int(42-40*score)),2,(36,130,226),-1)
        self.trace.setPixmap(pixmap(chart))

    def closeEvent(self,event):
        self.pause()
        if self.stream:
            self.stream.close()
        self.sweep.stop()
        self.original = None
        self.canvas.clear()
        self.previews.clear()
        for photo in self.photos:
            photo.clear()
        if hasattr(self,"buffer"):
            self.buffer.local.clear()
        self.face_pool.shutdown(wait=True,cancel_futures=True)
        super().closeEvent(event)
