"""Review controls. Opening or acknowledging an observation never decides it."""
from base64 import b64decode
from dataclasses import dataclass,replace
from datetime import datetime
import hashlib
from math import ceil
from time import monotonic
import numpy as np
from PySide6.QtWidgets import QHBoxLayout,QVBoxLayout,QComboBox,QLineEdit,QListWidget,QCheckBox
from PySide6.QtCore import Qt,QTimer
from PySide6.QtGui import QPixmap

from src.ingest.buffer import Buffer,CLIP_FPS
from src.perception.dyad import tensor
from src.temporal.inference import Observation
from src.notify.store import Vault
from src.temporal.feedback import approve,approved_rows,revoke

CHOICES = {"yes":"Có bạo lực","no":"Không có bạo lực","unsure":"Không chắc",
           "fall_yes":"Có té ngã","fall_no":"Không té ngã"}


@dataclass
class PendingReview:
    expires: float
    source: str
    event: Observation
    images: tuple[bytes,...]

    def title(self):
        a,b = self.event.key
        return f"#{a} ↔ #{b}  ·  {self.event.start:.2f} s"


class ReviewPicker(QComboBox):
    def showPopup(self):
        # Freeze playback before a new detection can move the selected row.
        self.window().pause()
        super().showPopup()


class Review:
    def setup_review(self,root):
        from src.ops.ui import button,label,panel
        self.vault = Vault(root)
        self.source = None
        self._source_future = None
        self._all_rows = []
        self.previews = {}
        self.clip_previews = {}
        self._clip_frames = []
        self._clip_index = 0
        self._clip_fps = CLIP_FPS
        self._clip_source = ""
        self._clip_playing = False
        self._clip_privacy = None
        self._last_viewed_case = None
        self._paused_for_review = False
        self.clip_timer = QTimer(self)
        self.clip_timer.timeout.connect(self._advance_clip)
        self.notice = button("",self.open_pending,True)
        self.missed = button("Báo bỏ sót",self.report_missed)
        self.missed.setEnabled(False)
        self.review_pair = QComboBox()
        bar = QHBoxLayout()
        bar.addWidget(self.notice)
        bar.addStretch()
        bar.addWidget(label("Cặp cần xem","muted"))
        bar.addWidget(self.review_pair)
        bar.addWidget(self.missed)
        self.viewer.insertLayout(2,bar)
        self.overflow = []
        self.overflow_timer = QTimer(self,singleShot=True)
        self.overflow_timer.setTimerType(Qt.PreciseTimer)
        self.overflow_timer.timeout.connect(self.expire_overflow)
        self.overflow_box = ReviewPicker()
        self.overflow_box.setPlaceholderText("Chọn cặp cần xem")
        self.overflow_box.setAccessibleName("Cặp và thời điểm chưa lưu")
        self.overflow_box.setToolTip("Tối đa 8 cặp trong 60 giây. Chỉ giữ ảnh đã che trong bộ nhớ.")
        self.overflow_box.activated.connect(self.pause)
        self.overflow_send = button("Báo thủ công",self.submit_overflow)
        self.overflow_send.pressed.connect(self.pause)
        self.overflow_box.currentIndexChanged.connect(lambda i:self.overflow_send.setEnabled(i>=0))
        overflow_bar = QHBoxLayout()
        overflow_bar.addWidget(self.review_limit,1)
        overflow_bar.addWidget(self.overflow_box)
        overflow_bar.addWidget(self.overflow_send)
        self.viewer.insertLayout(4,overflow_bar)
        self.clear_overflow()
        page = self.page("Xác minh")
        head = QHBoxLayout()
        head.addWidget(label("Xác minh tình huống","title"))
        head.addStretch()
        self.filter = QComboBox()
        self.filter.addItems(["Chờ xác minh","Lịch sử",*CHOICES.values()])
        head.addWidget(self.filter)
        page.addLayout(head)
        self.queue = QListWidget()
        self.queue.setMaximumHeight(112)
        page.addWidget(self.queue)
        card,self.review_body = panel(QVBoxLayout)
        self.review_body.setSpacing(10)
        page.addWidget(card,1)
        self.context = label("","metric")
        self.review_body.addWidget(self.context)
        evidence = QHBoxLayout()
        evidence.setSpacing(14)
        clip_col = QVBoxLayout()
        clip_col.setSpacing(6)
        clip_col.addWidget(label("ĐOẠN VIDEO BẰNG CHỨNG  ·  ~6 GIÂY","label"))
        self.clip_view = label("Chưa có đoạn video","canvas")
        self.clip_view.setAlignment(Qt.AlignCenter)
        self.clip_view.setFixedSize(368,207)
        clip_col.addWidget(self.clip_view)
        clip_bar = QHBoxLayout()
        self.clip_play = button("Phát clip",self.toggle_clip,True)
        self.clip_replay = button("Xem lại",self.replay_clip)
        self.clip_info = label("","muted")
        for w in (self.clip_play,self.clip_replay,self.clip_info):
            clip_bar.addWidget(w)
        clip_bar.addStretch()
        clip_col.addLayout(clip_bar)
        evidence.addLayout(clip_col)
        thumbs_col = QVBoxLayout()
        thumbs_col.setSpacing(6)
        thumbs_col.addWidget(label("3 ẢNH MỐC  ·  TRƯỚC / ĐỈNH / SAU","label"))
        strip = QHBoxLayout()
        strip.setSpacing(8)
        self.photos = []
        for _ in range(3):
            photo = label("","canvas")
            photo.setAlignment(Qt.AlignCenter)
            photo.setMinimumSize(172,100)
            photo.setMaximumHeight(124)
            self.photos.append(photo)
            strip.addWidget(photo,1)
        thumbs_col.addLayout(strip)
        thumbs_col.addStretch()
        self.photo_mode = label("","muted")
        self.photo_mode.setWordWrap(True)
        thumbs_col.addWidget(self.photo_mode)
        self.audit_label = label("","muted")
        thumbs_col.addWidget(self.audit_label)
        evidence.addLayout(thumbs_col,1)
        self.review_body.addLayout(evidence)
        self.note = QLineEdit()
        self.note.setMaxLength(400)
        self.note.setPlaceholderText("Ghi chú tình huống, tránh thông tin định danh")
        self.note.setMinimumHeight(36)
        self.review_body.addWidget(self.note)
        actions = QHBoxLayout()
        self.acknowledge = button("Đã xem",self.ack)
        actions.addWidget(self.acknowledge)
        actions.addStretch()
        self.choices = {}
        for k,text in CHOICES.items():
            self.choices[k] = button(text,lambda v=k:self.decide(v))
            actions.addWidget(self.choices[k])
        self.review_body.addLayout(actions)
        consent = QHBoxLayout()
        self.permission = QCheckBox("Có quyền dùng để train")
        self.quality_check = QCheckBox("Đúng cặp và nhãn")
        self.accept = button("Duyệt mẫu",lambda:self.feedback(True),True)
        self.withdraw = button("Thu hồi",lambda:self.feedback(False))
        for w in (self.permission,self.quality_check,self.accept,self.withdraw):
            consent.addWidget(w)
        self.review_body.addLayout(consent)
        self.version = label("","muted")
        self.version.setWordWrap(True)
        self.review_body.addWidget(self.version)
        self.filter.currentIndexChanged.connect(self.refresh)
        self.queue.currentRowChanged.connect(self.show_case)
        self.sweep = QTimer(self)
        self.sweep.timeout.connect(self.expire)
        self.sweep.start(60000)
        self.refresh()

    def clear_overflow(self):
        self.overflow.clear()
        self.overflow_timer.stop()
        self.overflow_box.clear()
        self.review_limit.clear()
        for widget in (self.review_limit,self.overflow_box,self.overflow_send):
            widget.hide()

    def expire_overflow(self,*,newest=False):
        now = monotonic()
        selected = self.overflow_box.currentText()
        self.overflow = [item for item in self.overflow
                         if item.expires>now and item.source==self.source]
        if not self.overflow:
            self.clear_overflow()
            return
        self.overflow_box.clear()
        self.overflow_box.addItems([item.title() for item in self.overflow])
        self.overflow_box.setCurrentIndex(0 if newest else self.overflow_box.findText(selected))
        self.review_limit.setText(f"Đủ 15 mục vàng. Chưa lưu {self.overflow[0].title()}  ·  Giữ tạm 60 s")
        for widget in (self.review_limit,self.overflow_box,self.overflow_send):
            widget.show()
        remaining = min(item.expires for item in self.overflow)-now
        self.overflow_timer.start(max(1,ceil(1000*remaining)))

    def offer_overflow(self,event,images):
        # Never retain raw preview frames here. Use the already masked evidence.
        if len(event.key)!=2:
            return
        features = event.features
        if (event.interrupted or event.missing_pair or not isinstance(features,np.ndarray)
                or features.shape!=(7,48,17,2) or not np.isfinite(features).all()
                or np.abs(features).max()>20 or (features[2]>=.25).mean(axis=(0,1)).min()<.20):
            features = None
        snapshot = replace(event,scores=list(event.scores),
                           features=None if features is None else features.copy())
        item = PendingReview(monotonic()+60,self.source,snapshot,tuple(images))
        self.overflow = [item]+[r for r in self.overflow if r.event.key!=event.key][:7]
        self.expire_overflow(newest=True)

    def submit_overflow(self):
        index = self.overflow_box.currentIndex()
        if index<0:
            return
        item = self.overflow[index]
        if item.expires<=monotonic() or item.source!=self.source:
            self.expire_overflow()
            return
        self.pause()
        manual = replace(item.event,stage="MANUAL",channel="manual")
        if self.receive(manual,item.images):
            self.overflow.pop(index)
            self.expire_overflow(newest=True)

    def expire(self):
        self.vault.purge()
        now = datetime.now().timestamp()
        self.previews = {k:v for k,v in self.previews.items() if v[0]>now}
        self.clip_previews = {k:v for k,v in self.clip_previews.items() if v[0]>now}
        if any(datetime.now().timestamp()>=r["expires"] for r in self.records):
            self.refresh()

    def stop_clip(self):
        self.clip_timer.stop()
        self._clip_playing = False
        if hasattr(self,"clip_play"):
            self.clip_play.setText("Phát clip")

    def _show_clip_frame(self):
        if not self._clip_frames:
            return
        t,pm = self._clip_frames[self._clip_index]
        self.clip_view.setPixmap(pm.scaled(self.clip_view.size(),Qt.KeepAspectRatio,Qt.SmoothTransformation))
        self.clip_info.setText(f"{t:.2f} s  ·  {self._clip_index+1}/{len(self._clip_frames)}  ·  {self._clip_source}")

    def _advance_clip(self):
        if not self._clip_frames:
            self.stop_clip()
            return
        if self._clip_index+1>=len(self._clip_frames):
            self.stop_clip()
            return
        self._clip_index += 1
        self._show_clip_frame()

    def toggle_clip(self):
        if not self._clip_frames:
            return
        if self._clip_playing:
            self.stop_clip()
            return
        if self._clip_index+1>=len(self._clip_frames):
            self._clip_index = 0
            self._show_clip_frame()
        self._clip_playing = True
        self.clip_play.setText("Tạm dừng")
        self.clip_timer.start(max(40,round(1000/max(self._clip_fps,1))))

    def replay_clip(self):
        if not self._clip_frames:
            return
        self.stop_clip()
        self._clip_index = 0
        self._show_clip_frame()
        self._clip_playing = True
        self.clip_play.setText("Tạm dừng")
        self.clip_timer.start(max(40,round(1000/max(self._clip_fps,1))))

    def load_clip(self,row):
        from src.ops.ui import pixmap
        self.stop_clip()
        self._clip_frames = []
        self._clip_index = 0
        self._clip_fps = CLIP_FPS
        self._clip_source = ""
        if not row:
            self.clip_view.clear()
            self.clip_view.setText("Chưa có đoạn video")
            self.clip_info.setText("")
            self.clip_play.setEnabled(False)
            self.clip_replay.setEnabled(False)
            return
        safe_only = self.toggles["safe"].isChecked()
        ram_clip = None if safe_only else self.clip_previews.get(row["id"])
        if ram_clip and ram_clip[1]:
            self._clip_frames = [(t,pixmap(img)) for t,img in ram_clip[1]]
            self._clip_fps = CLIP_FPS
            self._clip_source = "Clip gốc RAM"
        else:
            sealed = None
            try:
                sealed = self.vault.read_clip(row["id"])
            except (OSError,ValueError):
                sealed = None
            if sealed and sealed.get("frames"):
                frames = []
                for t,b64 in sealed["frames"]:
                    p = QPixmap()
                    p.loadFromData(b64decode(b64),"JPG")
                    if not p.isNull():
                        frames.append((float(t),p))
                self._clip_frames = frames
                self._clip_fps = float(sealed.get("fps") or CLIP_FPS)
                self._clip_source = "Clip đã che mặt"
            else:
                preview = None if safe_only else self.previews.get(row["id"])
                base_t = float(row["start"])
                offsets = (max(0.,base_t-.5),base_t+1.,base_t+2.5)
                frames = []
                for idx,t in enumerate(offsets):
                    if preview:
                        p = pixmap(preview[1][idx])
                    else:
                        p = QPixmap()
                        p.loadFromData(b64decode(row["images"][idx]),"JPG")
                    frames.append((t,p))
                self._clip_frames = frames
                self._clip_fps = 1.5
                self._clip_source = "3 ảnh mốc"
        ready = bool(self._clip_frames)
        self.clip_play.setEnabled(ready)
        self.clip_replay.setEnabled(ready)
        if ready:
            self._show_clip_frame()
        else:
            self.clip_view.clear()
            self.clip_info.setText("Chưa có đoạn video")

    def _build_and_save_clip(self,key,snapshot,pair_key):
        try:
            if self._clip_privacy is None:
                from src.privacy.privacy import Privacy
                self._clip_privacy = Privacy()
            self._clip_privacy.recent.clear()
            clip_data = Buffer.encode_masked_clip(snapshot,pair_key,self._clip_privacy)
            if clip_data:
                self.vault.save_clip(key,clip_data)
        except Exception:
            # Fail-closed: never store an unmasked or partial clip on disk.
            return

    def open_pending(self):
        self.filter.setCurrentIndex(0)
        self.buttons.button(2).click()

    def refresh(self):
        rows = self.vault.rows()
        self._all_rows = rows
        pending = sum(r["decision"] is None for r in rows)
        self.notice.setText(f"Cần xác minh   ·   {pending}" if pending else "Không có mục chờ")
        index = self.filter.currentIndex()
        self.records = [r for r in rows if (r["decision"] is None if not index else
                        r["decision"] is not None if index==1 else r["decision"]==list(CHOICES)[index-2])]
        self.queue.blockSignals(True)
        self.queue.clear()
        for row in self.records:
            stamp = datetime.fromtimestamp(row["created"]).strftime("%d/%m  %H:%M:%S")
            text = CHOICES.get(row["decision"],"Đã xem · Chờ xác minh" if row["ack"] else "Cần xác minh")
            kind = "Té ngã" if row["channel"]=="F" else "Tương tác"
            self.queue.addItem(f"  {stamp}      /      {row['start']:.2f} s      /      {kind}      /      {text}")
        self.queue.setCurrentRow(0 if self.records else -1)
        self.queue.blockSignals(False)
        self.show_case(self.queue.currentRow())

    def show_case(self,index):
        row = self.records[index] if index>=0 else None
        self.selected = row
        version,approved = approved_rows(self._all_rows)
        yes = sum(r["decision"]=="yes" for r in approved)
        self.version.setText(f"Tập phản hồi    {version}     /     Có   {yes}    ·    Không   {len(approved)-yes}    /    Chưa tự học")
        fall = bool(row and row["channel"]=="F")
        for key,b in self.choices.items():
            b.setVisible(key=="unsure" or key.startswith("fall_")==fall)
        if fall:
            self.version.setText("Té ngã được xác minh riêng. Mục này không dùng để huấn luyện nhận diện bạo lực.")
        elif row and row["decision"] in ("yes","no"):
            if row.get("approved"):
                self.version.setText("Đã duyệt vào tập phản hồi. Chỉ học khi chạy huấn luyện riêng.")
            elif not row["features"]:
                self.version.setText("Đã lưu nhãn. Thiếu dữ liệu khung xương của cặp nên không thể dùng mẫu này để học.")
            else:
                self.version.setText("Đã lưu nhãn. Kiểm tra quyền sử dụng và đúng cặp rồi chọn Duyệt mẫu. Mô hình chưa tự học.")
        can_train = bool(row and not fall and row["decision"] in ("yes","no") and row["features"] and not row.get("approved"))
        for box in (self.permission,self.quality_check):
            box.setChecked(False)
            box.setEnabled(can_train)
        self.accept.setEnabled(can_train)
        self.withdraw.setEnabled(bool(row and row.get("approved")))
        editable = bool(row and not row["decision"])
        for b in (self.acknowledge,*self.choices.values(),self.note):
            b.setEnabled(editable)
        self.acknowledge.setEnabled(editable and not row["ack"])
        self.note.setText(row["note"] if row else "")
        preview = None if not row or self.toggles["safe"].isChecked() else self.previews.get(row["id"])
        mode = "Ảnh & clip gốc trong RAM" if preview else "Ảnh & clip đã che mặt"
        self.photo_mode.setText(f"{mode}  ·  Lưu đĩa chỉ giữ bản đã che mặt mã hóa" if row else "")
        for i,w in enumerate(self.photos):
            w.clear()
            if row:
                if preview:
                    from src.ops.ui import pixmap
                    p = pixmap(preview[1][i])
                else:
                    p = QPixmap()
                    p.loadFromData(b64decode(row["images"][i]),"JPG")
                w.setPixmap(p.scaled(186,108,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        if self.pages.currentIndex()==2:
            self.load_clip(row)
            ok_audit,audit_count,_ = self.vault.audit.verify()
            self.audit_label.setText(
                f"Nhật ký kiểm toán: {'hợp lệ' if ok_audit else 'CẢNH BÁO SAI LỆCH'}  ·  {audit_count} bản ghi")
        if row:
            if self.pages.currentIndex()==2 and row["id"]!=self._last_viewed_case:
                self.vault.audit.record("case.viewed",row["id"],{"kind":row["kind"]})
                self._last_viewed_case = row["id"]
            name = "Người dùng báo bỏ sót" if row["kind"]=="MANUAL" else "Tình huống cần xem"
            if fall:
                name = "Kiểm tra khả năng té ngã"
            pair = " ↔ ".join("#"+str(i) for i in row["pair"]) or "Chưa rõ cặp"
            if row.get("missing_pair"):
                name += " · Thiếu vị trí ở một số ảnh"
            self.context.setText(f"{name}    ·    {pair}    ·    {row['start']:.2f} s")
        else:
            self._last_viewed_case = None
            self.context.setText("Chưa có tình huống trong danh sách này")

    def feedback(self,allow):
        try:
            if allow:
                approve(self.vault,self.selected["id"],self.permission.isChecked(),self.quality_check.isChecked())
            else:
                revoke(self.vault,self.selected["id"])
            self.refresh()
        except ValueError as exc:
            self.version.setText(str(exc))

    def ack(self):
        self.vault.ack(self.selected["id"])
        self.acknowledge.setEnabled(False)

    def decide(self,value):
        self.vault.decide(self.selected["id"],value,self.note.text())
        has_features = bool(self.selected["features"])
        self.refresh()
        self.queue.setCurrentRow(-1)
        if value in ("yes","no"):
            self.version.setText("Đã lưu nhãn. Mở Lịch sử để duyệt mẫu trước khi huấn luyện." if has_features else
                                 "Đã lưu nhãn. Thiếu dữ liệu khung xương của cặp nên không thể dùng mẫu này để học.")

    def capture_event(self,event,start):
        images = self.buffer.evidence(event,start)
        preview = self.buffer.preview(event,start)
        snapshot = self.buffer.clip_snapshot(start)
        return self.receive(event,images,preview,clip_snapshot=snapshot)

    def _file_hash(self,path):
        with path.open("rb") as file:
            return hashlib.file_digest(file,"sha256").hexdigest()

    def start_source_hash(self,path):
        self._source_future = (path,self.hash_pool.submit(self._file_hash,path))

    def receive(self,event,images,preview=None,*,clip_snapshot=None):
        if event.stage not in ("RED_CONFIRMED","YELLOW_LOG","MANUAL","FALL_REVIEW"):
            return
        if self.source is None:
            if self._source_future is not None and self._source_future[0]==self.path:
                self.source = self._source_future[1].result()
            else:
                self.source = self._file_hash(self.path)
        key = self.vault.add(self.source,event,images,resolve=True)
        if not key:
            if event.stage=="YELLOW_LOG":
                self.offer_overflow(event,images)
            return None
        existing = self.vault.read(key)
        is_new = existing["start"]==event.start and existing["kind"]==event.stage
        if preview and is_new:
            self.previews[key] = (existing["expires"],preview)
            if len(self.previews)>32:
                self.previews.pop(next(iter(self.previews)))
        if clip_snapshot and is_new:
            self.clip_previews[key] = (existing["expires"],Buffer.preview_clip(clip_snapshot,event.key))
            if len(self.clip_previews)>16:
                self.clip_previews.pop(next(iter(self.clip_previews)))
            if hasattr(self,"clip_pool"):
                self.clip_pool.submit(self._build_and_save_clip,key,clip_snapshot,event.key)
        if event.stage=="MANUAL":
            self.buttons.button(2).click()
        self.filter.setCurrentIndex(1 if existing["decision"] else 0)
        self.refresh()
        for index,row in enumerate(self.records):
            if row["id"]==key:
                self.queue.setCurrentRow(index)
                break
        if event.stage in ("RED_CONFIRMED","FALL_REVIEW"):
            self.pause()
            self._paused_for_review = True
        if event.stage=="FALL_REVIEW" and not existing["decision"]:
            self.notice.setText("Có thể té ngã  ·  Cần xác minh")
        return key

    def report_missed(self):
        self.pause()
        key = self.review_pair.currentData()
        d = next((x for x in self.ranked if x.key==key),None)
        x = tensor(d.history) if d and len(d.history)>=10 else None
        event = Observation(key or (),self.time,"manual","MANUAL",features=x)
        self.capture_event(event,max(0,self.time-2.5))

    def update_review(self):
        key = self.review_pair.currentData()
        self.review_pair.clear()
        self.review_pair.addItem("Chưa rõ",None)
        for d in self.ranked:
            self.review_pair.addItem(f"#{d.key[0]} ↔ #{d.key[1]}",d.key)
            if d.key == key:
                self.review_pair.setCurrentIndex(self.review_pair.count()-1)
        self.missed.setEnabled(True)
        for event in self.events:
            if event.stage in ("RED_CONFIRMED","YELLOW_LOG","FALL_REVIEW"):
                self.capture_event(event,event.start)
