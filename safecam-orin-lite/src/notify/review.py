"""Review controls. Opening or acknowledging an observation never decides it."""
from base64 import b64decode
from datetime import datetime
import hashlib
from PySide6.QtWidgets import QHBoxLayout,QVBoxLayout,QComboBox,QLineEdit,QListWidget,QCheckBox
from PySide6.QtCore import Qt,QTimer
from PySide6.QtGui import QPixmap

from src.perception.dyad import tensor
from src.temporal.inference import Observation
from src.notify.store import Vault
from src.temporal.feedback import approve,revoke,dataset

CHOICES = {"yes":"Có bạo lực","no":"Không có bạo lực","unsure":"Không chắc",
           "fall_yes":"Có té ngã","fall_no":"Không té ngã"}


class Review:
    def setup_review(self,root):
        from src.ops.ui import button,label,panel
        self.vault = Vault(root)
        self.source = None
        self.previews = {}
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
        page = self.page("Xác minh")
        head = QHBoxLayout()
        head.addWidget(label("Xác minh tình huống","title"))
        head.addStretch()
        self.filter = QComboBox()
        self.filter.addItems(["Chờ xác minh","Lịch sử",*CHOICES.values()])
        head.addWidget(self.filter)
        page.addLayout(head)
        self.queue = QListWidget()
        self.queue.setMaximumHeight(136)
        page.addWidget(self.queue)
        card,self.review_body = panel(QVBoxLayout)
        page.addWidget(card,1)
        self.context = label("","metric")
        self.review_body.addWidget(self.context)
        strip = QHBoxLayout()
        self.photos = []
        for _ in range(3):
            photo = label("","canvas")
            photo.setAlignment(Qt.AlignCenter)
            photo.setMinimumSize(180,125)
            self.photos.append(photo)
            strip.addWidget(photo,1)
        self.review_body.addLayout(strip)
        self.photo_mode = label("","muted")
        self.review_body.addWidget(self.photo_mode)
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

    def expire(self):
        self.vault.purge()
        now = datetime.now().timestamp()
        self.previews = {k:v for k,v in self.previews.items() if v[0]>now}
        if any(datetime.now().timestamp()>=r["expires"] for r in self.records):
            self.refresh()

    def open_pending(self):
        self.filter.setCurrentIndex(0)
        self.buttons.button(2).click()

    def refresh(self):
        rows = self.vault.rows()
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
        version,_,y = dataset(self.vault)
        self.version.setText(f"Tập phản hồi    {version}     /     Có   {sum(y)}    ·    Không   {len(y)-sum(y)}    /    Chưa tự học")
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
        mode = "Ảnh gốc trong RAM" if preview else "Ảnh đã che mặt"
        self.photo_mode.setText(f"{mode}    ·    Chỉ lưu ảnh đã che mặt    ·    Các mốc có thể trùng khi video ngắn" if row else "")
        for i,w in enumerate(self.photos):
            w.clear()
            if row:
                if preview:
                    from src.ops.ui import pixmap
                    p = pixmap(preview[1][i])
                else:
                    p = QPixmap()
                    p.loadFromData(b64decode(row["images"][i]),"JPG")
                w.setPixmap(p.scaled(262,150,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        if row:
            name = "Người dùng báo bỏ sót" if row["kind"]=="MANUAL" else "Tình huống cần xem"
            if fall:
                name = "Kiểm tra khả năng té ngã"
            pair = " ↔ ".join("#"+str(i) for i in row["pair"]) or "Chưa rõ cặp"
            if row.get("missing_pair"):
                name += " · Thiếu vị trí ở một số ảnh"
            self.context.setText(f"{name}    ·    {pair}    ·    {row['start']:.2f} s")
        else:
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
        return self.receive(event,images,preview)

    def receive(self,event,images,preview=None):
        if event.stage not in ("RED_CONFIRMED","YELLOW_LOG","MANUAL","FALL_REVIEW"):
            return
        if self.source is None:
            with self.path.open("rb") as file:
                self.source = hashlib.file_digest(file,"sha256").hexdigest()
        key = self.vault.add(self.source,event,images,resolve=True)
        if not key:
            if event.stage=="YELLOW_LOG":
                self.review_limit.setText("Đã đủ 15 mục vàng hôm nay. Dùng Báo bỏ sót để ghi nhận thủ công.")
                self.review_limit.show()
            return None
        existing = self.vault.read(key)
        if preview and existing["start"]==event.start and existing["kind"]==event.stage:
            self.previews[key] = (existing["expires"],preview)
            if len(self.previews)>32:
                self.previews.pop(next(iter(self.previews)))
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
