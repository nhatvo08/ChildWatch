"""Offline PC viewer. All track IDs are local to the current video."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from functools import cache
from pathlib import Path
from time import perf_counter,time

import cv2
import numpy as np
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QFontDatabase, QImage, QPixmap
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFileDialog,
    QFrame, QHBoxLayout, QLabel, QPushButton, QStackedWidget, QVBoxLayout, QWidget)

from src.ops.lab import config
from src.notify.review import Review
from src.ops.metrics_ui import Metrics,V3_LABEL
from src.ops.training_ui import TrainingUI
from src.temporal import trials
from src.temporal.inference import network,score
from src.temporal.tier2b import Tier2BScorer,VIDEOMAE_CKPT,VIT_SEG4_CKPT,load_tier2b
from src.temporal.train import V2,V3
from src.perception.pipeline import Pipeline
from src.perception.playback import Buffered,detect_batches
from src.privacy.privacy import Privacy,Buffer
from src.perception.pose import Pose, read_video
from src.ingest.sample import choose_sample

from src.ingest.manifest import SAMPLE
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
QComboBox:hover {background:#cde5dc}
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


@cache
def tier2b_runner(index):
    path = (None,VIDEOMAE_CKPT,VIT_SEG4_CKPT)[index]
    if path is None or not path.is_file():
        return None,0.5
    import torch
    model,meta = load_tier2b(path)
    kind = meta["kind"]
    per_seg = int(meta.get("per_segment",3))
    alpha = float(meta.get("alpha",0.5))
    device = next(model.parameters()).device
    shape = (1,3,16,224,224) if kind=="videomae_v2_small" else (1,4,per_seg,3,224,224)
    with torch.inference_mode():
        _ = model(torch.zeros(shape,device=device))
    return Tier2BScorer(model,kind,per_segment=per_seg),alpha


_WARMED = set()


def _warm_model(model):
    ident = id(model)
    if ident not in _WARMED:
        score(np.zeros((7,48,17,2),np.float32),model)
        _WARMED.add(ident)


def _score_bar_pixmap(value,threshold,color):
    w,h = 228,16
    bar = np.full((h,w,3),(232,238,235),np.uint8)
    if value is not None:
        fill = int(round(max(0.,min(1.,float(value)))*w))
        if fill>0:
            bar[:,:fill] = color
    tx = max(1,min(w-2,int(round(max(0.,min(1.,float(threshold)))*w))))
    cv2.line(bar,(tx,0),(tx,h-1),(40,52,64),2)
    return pixmap(bar)


class Window(Review,Metrics,TrainingUI,QWidget):
    def __init__(self,vault_dir=None):
        super().__init__()
        if "Segoe UI" not in QFontDatabase.families():
            for name in ("segoeui", "segoeuib", "seguisym"):
                QFontDatabase.addApplicationFont(f"C:/Windows/Fonts/{name}.ttf")
        cv2.setNumThreads(1)
        self.face_pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix="YuNet")
        self.hash_pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix="Hash")
        self.clip_pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix="Clip")
        self.setWindowTitle("ChildWatch  ·  Phòng thử nghiệm PC")
        self.resize(1310, 800)
        self.setStyleSheet(STYLE)
        self.fps = config()["fps"]
        self.path = self.stream = self.original = None
        self.video_info = {}
        self.step_ms = deque(maxlen=30)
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
        self.viewer.setSpacing(9)
        heading = QHBoxLayout()
        heading.addWidget(label("Phân tích video","title"))
        heading.addStretch()
        self.sample_button = button("Dùng video mẫu",self.random_test)
        self.sample_button.setToolTip("Chọn ngẫu nhiên một video trong tập kiểm tra")
        heading.addWidget(self.sample_button)
        heading.addWidget(button("+  Mở video", self.browse, True))
        self.viewer.addLayout(heading)
        self.status = label("Chọn video trên máy để bắt đầu.","muted")
        self.viewer.addWidget(self.status)
        options = QHBoxLayout()
        options.addWidget(label("Mô hình","muted"))
        self.model_box = QComboBox()
        self.model_box.addItems(["AIRTLab  ·  mặc định","RWF + AIRTLab  ·  thử nghiệm"])
        self.model_box.model().item(1).setEnabled(V2.is_file())
        if V3.is_file():
            self.model_box.addItem(V3_LABEL)
        self.model_box.currentIndexChanged.connect(self.restart_analysis)
        options.addWidget(self.model_box)
        options.addWidget(label("Tầng 2B","muted"))
        self.tier2b_box = QComboBox()
        self.tier2b_box.addItems([
            "Tắt  ·  Lite mặc định",
            "VideoMAE-v2-Small  ·  R&D",
            "ViT-Small 4 đoạn  ·  4s",
        ])
        self.tier2b_box.model().item(1).setEnabled(VIDEOMAE_CKPT.is_file())
        self.tier2b_box.model().item(2).setEnabled(VIT_SEG4_CKPT.is_file())
        self.tier2b_box.currentIndexChanged.connect(self.restart_analysis)
        options.addWidget(self.tier2b_box)
        options.addStretch()
        self.fall_toggle = QCheckBox("Theo dõi té ngã  ·  thử nghiệm")
        self.fall_toggle.toggled.connect(self.restart_analysis)
        options.addWidget(self.fall_toggle)
        for option in (self.model_box,self.tier2b_box,self.fall_toggle):
            option.setToolTip("Thay đổi sẽ phân tích lại video từ đầu.")
        self.viewer.addLayout(options)
        self.review_limit = label("","muted")
        self.review_limit.hide()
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
        side.setFixedWidth(276)
        body.addWidget(side)
        self.details.setSpacing(7)
        self.details.addWidget(label("THEO DÕI  /  TỨC THỜI","label"))
        self.totals = label("0 người  ·  0 cặp","metric")
        self.details.addWidget(self.totals)
        self.performance = label("Chưa có phép đo","muted")
        self.performance.setWordWrap(True)
        self.details.addWidget(self.performance)
        self.details.addWidget(label("MỨC BẤT THƯỜNG  /  NGƯỠNG","label"))
        self.threshold_label = label("Điểm: —  ·  Ngưỡng: 50%","muted")
        self.details.addWidget(self.threshold_label)
        self.score_bar = label("")
        self.score_bar.setFixedHeight(16)
        self.score_bar.setScaledContents(True)
        self.details.addWidget(self.score_bar)
        self.indicator = label("Chưa đủ dữ liệu chấm điểm","muted")
        self.indicator.setWordWrap(True)
        self.details.addWidget(self.indicator)
        self.details.addWidget(label("4 CẶP ƯU TIÊN  /  K · B","label"))
        self.pair_info = label("Đang chờ dữ liệu")
        self.pair_info.setMaximumHeight(96)
        self.details.addWidget(self.pair_info)
        self.details.addStretch()
        self.details.addWidget(label("LỚP HIỂN THỊ","label"))
        self.toggles = {}
        for key, title in [("bone","Khung xương"),("track","ID tạm thời"),
                           ("trail","Quỹ đạo"),("box","Khung người"),("pair","Liên kết cặp"),
                           ("video","Hình ảnh video"),("safe","Che mặt khi xem")]:
            check = QCheckBox(title)
            check.setChecked(key!="safe")
            if key=="safe":
                check.toggled.connect(self._on_safe_toggled)
            else:
                check.toggled.connect(self.render)
            self.toggles[key] = check
            self.details.addWidget(check)
        self.viewer.addWidget(label("K   Xung lực tay       B   Tiếp xúc kéo dài / vây quanh       •   Cần người xác minh", "muted"))
        self.setup_metrics()
        self.setup_review(vault_dir)
        self.trial_guard = None
        self.setup_training()
        self.nav.addStretch()
        self.nav.addWidget(label("●   Chế độ quan sát\n     Chỉ lưu trên máy"))
        self.buttons.button(0).click()
        self.display_score(None,(),.5)
        self.controls(False)

    def display_score(self,value,key=(),threshold=.5,*,stage="",queued=False,observing=False,
                      score_2a=None,score_2b=None):
        thresh_pct = round(threshold*100)
        if value is None:
            self.threshold_label.setText(f"Điểm: —  ·  Ngưỡng: {thresh_pct}%")
            self.indicator.setText("Chưa đủ dữ liệu  ·  Đang theo dõi cặp" if observing else "Chưa đủ dữ liệu chấm điểm")
            self.indicator.setStyleSheet("color:#55706c;font-weight:600")
            self.score_bar.setPixmap(_score_bar_pixmap(None,threshold,(160,175,170)))
            return
        pct = float(value)*100
        pair = f"#{key[0]} ↔ #{key[1]}" if len(key)==2 else "Chưa rõ cặp"
        detail = ""
        if score_2a is not None and score_2b is not None:
            detail = f"\n2A {score_2a*100:.0f}%  ·  2B {score_2b*100:.0f}%"
        self.threshold_label.setText(f"Điểm: {pct:.1f}%  ·  Ngưỡng: {thresh_pct}%")
        if value<threshold:
            self.indicator.setText(f"{pair}  ·  {pct:.1f}%\nDưới ngưỡng kiểm tra{detail}")
            self.indicator.setStyleSheet("color:#0d7a5f;font-weight:600")
            self.score_bar.setPixmap(_score_bar_pixmap(value,threshold,(95,122,13)))
            return
        if queued or stage in ("RED_CONFIRMED","YELLOW_LOG"):
            msg = "Đã chuyển vào danh sách xác minh"
            hex_color,bgr = ("#b44155",(85,65,180)) if stage=="RED_CONFIRMED" else ("#b45b14",(20,91,180))
        elif stage=="YELLOW_WATCH":
            msg = "Vượt ngưỡng, đang kiểm tra thêm  ·  Chờ xác minh"
            hex_color,bgr = "#b45b14",(20,91,180)
        else:
            msg = "Có dấu hiệu bất thường, cần xác minh"
            hex_color,bgr = ("#b44155",(85,65,180)) if value>=max(threshold+.2,.75) else ("#b45b14",(20,91,180))
        self.indicator.setText(f"{pair}  ·  {pct:.1f}%\n{msg}{detail}")
        self.indicator.setStyleSheet(f"color:{hex_color};font-weight:700")
        self.score_bar.setPixmap(_score_bar_pixmap(value,threshold,bgr))

    def _on_safe_toggled(self,checked):
        if hasattr(self,"vault"):
            self.vault.audit.record("config.change",detail={"safe_view":bool(checked)})
        self.render()

    def restart_analysis(self):
        if hasattr(self,"vault"):
            self.vault.audit.record("config.change",detail={
                "model_index":self.model_box.currentIndex(),
                "tier2b_index":self.tier2b_box.currentIndex(),
                "fall_enabled":self.fall_toggle.isChecked()})
        if self.path:
            self.open_video(self.path)

    def preview_trial(self,key):
        # A temporary option exists only after a user chooses a saved run.
        rows = {r["id"]:r for r in trials.list_trials(self.vault)}
        if key not in rows:
            raise ValueError("Bản thử không còn khả dụng.")
        trials.load_trial(self.vault,key)
        trial = rows[key]
        self.model_box.blockSignals(True)
        try:
            if self.model_box.itemData(self.model_box.count()-1):
                self.model_box.removeItem(self.model_box.count()-1)
            self.model_box.addItem(f"Thử {key[-6:]}  ·  Vòng {trial['epoch']}/{trial['epochs']}",key)
            self.model_box.setCurrentIndex(self.model_box.count()-1)
        finally:
            self.model_box.blockSignals(False)
        self.buttons.button(0).click()
        if self.path:
            self.open_video(self.path)
        else:
            self.status.setText("Đã chọn bản thử. Mở video trên máy hoặc dùng video mẫu.")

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
        if index!=2:
            self.stop_clip()
        self.pages.setCurrentIndex(index)
        if index==2:
            self._last_viewed_case = None
            self.refresh()
        if index==3:
            self.refresh_training()

    def browse(self):
        self.pause()
        path,_ = QFileDialog.getOpenFileName(self,"Mở video","","Video (*.mp4 *.avi *.mov *.mkv)")
        if path:
            self.open_video(Path(path))

    def random_test(self):
        self.pause()
        try:
            path = choose_sample(self.path)
        except (ValueError,OSError) as exc:
            self.status.setText(str(exc))
            return
        self.open_video(path)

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
        self.stop_clip()
        self._paused_for_review = False
        if self.stream and hasattr(self.stream,"close"):
            self.stream.close()
        self.stream = None
        self.source = self.original = None
        self._source_future = None
        self.video_info = {}
        self.step_ms.clear()
        self.previews.clear()
        self.clip_previews.clear()
        for photo in self.photos:
            photo.clear()
        self.missed.setEnabled(False)
        self.clear_overflow()
        self.trial_guard = None
        key = self.model_box.currentData()
        if key:
            try:
                model = trials.load_trial(self.vault,key)
                _warm_model(model)
                trial = next(r for r in trials.list_trials(self.vault) if r["id"]==key)
                self.trial_guard = trials.trial_path(self.vault,key),trial["expires"]
                predict = lambda x,m=model:score(x,m)
            except (ValueError,OSError,RuntimeError,StopIteration,KeyError):
                self.stream = None
                self.canvas.clear()
                self.controls(False)
                self.status.setText("Không mở được bản thử. Kiểm tra lịch sử huấn luyện hoặc chọn bản gốc.")
                return
        else:
            weights = (None,V2,V3)[self.model_box.currentIndex()]
            model = network(weights) if weights is not None else network()
            _warm_model(model)
            predict = lambda x,m=model:score(x,m)
        tier2b,alpha = tier2b_runner(self.tier2b_box.currentIndex())
        self.core = Pipeline(self.fps,predict,fall_enabled=self.fall_toggle.isChecked(),
                             tier2b=tier2b,alpha=alpha)
        self.tracker,self.pairs,self.monitor = self.core.tracker,self.core.pairs,self.core.monitor
        self.people, self.ranked = [], []
        self.privacy,self.buffer = Privacy(),Buffer()
        self.safe = np.zeros((384,672,3),np.uint8)
        self.signal = deque(maxlen=120)
        self.path = path
        if Path(path).is_file():
            self.start_source_hash(Path(path))
        frames = read_video(path,self.fps,portrait_fit=True,info=self.video_info)
        self.stream = Buffered(detect_batches(frames,detector(),
                                              activity=self.core.activity,state=self.core.zoom_state))
        self.canvas.clear()
        self.trace.clear()
        self.count,self.time = 0,0
        self.totals.setText("0 người  ·  0 cặp")
        self.pair_info.setText("Đang chờ dữ liệu")
        self.display_score(None,(),self.monitor.threshold)
        self.status.setText("Đang nạp video và mô hình…")
        self.controls(False)
        self.busy = True
        self.step(warmup=True)

    def step(self,warmup=False):
        self.busy = True
        self._paused_for_review = False
        start = perf_counter()
        try:
            if self.trial_guard is not None:
                file,expires = self.trial_guard
                if not file.is_file() or (expires is not None and time()>=expires):
                    self.monitor.predict = score
                    raise ValueError("Bản thử đã bị thu hồi hoặc hết hạn. Chọn lại mô hình.")
            self.time, image, boxes = next(self.stream)
            self.original = image
            self.boxes = boxes
            need_mask = self.time+1e-6 >= self.buffer.due or self.toggles["safe"].isChecked()
            pending = self.face_pool.submit(self.privacy.faces,image) if need_mask else None
            self.people,self.ranked,self.events = self.core.step(self.time,boxes,frame=image)
            if need_mask:
                self.safe = self.privacy.apply(image,boxes,pending)
            else:
                self.safe = None
                # Age the previous masks even if this frame is never recorded.
                self.privacy.recent.append(np.zeros(image.shape[:2],np.uint8))
            self.buffer.add(self.time,self.safe,self.people,preview=image)
            self.buffer.add_clip(self.time,image,self.people)
            self.count = len(self.people)
            scored = [(s.scores[-1],s.key,s.stage,
                       s.scores_2a[-1] if s.scores_2a else None,
                       s.scores_2b[-1] if s.scores_2b else None)
                      for s in [*self.monitor.states.values(),*self.events]
                      if s.scores and s.scores[-1] is not None]
            if scored:
                peak,key,stage,s2a,s2b = max(scored,key=lambda item:item[0])
                self.display_score(peak,key,self.monitor.threshold,stage=stage,
                                   queued=stage in ("RED_CONFIRMED","YELLOW_LOG"),
                                   score_2a=s2a,score_2b=s2b)
            else:
                peak = None
                self.display_score(None,(),self.monitor.threshold,observing=bool(self.monitor.states))
            self.update_review()
            if self.privacy.failed:
                self.indicator.setText("Lỗi che mặt · Đã chặn ảnh lưu")
                self.indicator.setStyleSheet("color:#b44155;font-weight:700")
            self.signal.append((max((p.impulse for p in self.ranked),default=0),
                                peak))
            self.render()
            self.clock.setText(f"{self.time:.2f} s")
            thresh_pct = round(self.monitor.threshold*100)
            if self._paused_for_review:
                self.status.setText("Đã tạm dừng · Có tình huống cần xác minh — Mở mục Xác minh để xem đoạn video hoặc bấm Phát để xem tiếp")
            else:
                self.status.setText(f"{self.path.name[:44]}  /  Xanh: Xung lực  ·  Cam/Đỏ: Điểm mô hình  ·  Vạch ngang: Ngưỡng {thresh_pct}%")
            self.totals.setText(f"{self.count} người  ·  {len(self.ranked)} cặp")
            details = [
                f"#{p.key[0]} ↔ #{p.key[1]}    {p.distance:.2f} thân    {p.trigger or '·'}"
                for p in self.ranked]
            self.pair_info.setText("\n".join(details[:4]) or "Chưa có cặp phù hợp")
            self.pair_info.setToolTip("\n".join(details))
            ms = (perf_counter()-start)*1000
            if not warmup:
                self.step_ms.append(ms)
            avg_ms = sum(self.step_ms)/len(self.step_ms) if self.step_ms else ms
            proc_fps = 1000/max(avg_ms,.1)
            src_fps = self.video_info.get("source_fps")
            extra = f"  ·  Nguồn {src_fps:.0f} FPS" if src_fps else ""
            self.performance.setText(f"Xử lý: {proc_fps:.1f} FPS ({ms:.1f} ms)\nPhân tích: {self.fps} FPS{extra}")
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
        threshold = self.monitor.threshold if hasattr(self,"monitor") else .5
        ty = int(round(42-40*max(0.,min(1.,threshold))))
        for x in range(0,600,10):
            cv2.line(chart,(x,ty),(min(x+5,599),ty),(120,120,210),1)
        for i,(x,val) in enumerate(self.signal):
            cv2.line(chart,(5*i,43),(5*i,int(42-min(x,8)*5)),(95,128,23),3)
            if val is not None:
                over = val>=threshold
                cv2.circle(chart,(5*i,int(42-40*val)),3 if over else 2,
                           (85,65,205) if over else (36,130,226),-1)
        self.trace.setPixmap(pixmap(chart))

    def closeEvent(self,event):
        self.pause()
        self.stop_clip()
        self.stop_training()
        if self.stream and hasattr(self.stream,"close"):
            self.stream.close()
        self.sweep.stop()
        self.clear_overflow()
        self.original = None
        self.canvas.clear()
        self.clip_view.clear()
        self.previews.clear()
        self.clip_previews.clear()
        for photo in self.photos:
            photo.clear()
        if hasattr(self,"buffer"):
            self.buffer.clear_local()
        if hasattr(self,"core") and self.core.roi_buffer is not None:
            self.core.roi_buffer.clear()
        self.clip_pool.shutdown(wait=True,cancel_futures=True)
        self.face_pool.shutdown(wait=True,cancel_futures=True)
        self.hash_pool.shutdown(wait=True,cancel_futures=True)
        super().closeEvent(event)
