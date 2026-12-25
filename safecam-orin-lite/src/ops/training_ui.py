"""Opt-in PC training. Results stay separate until the user chooses a preview."""
from datetime import datetime
from threading import Event
from time import monotonic

from PySide6.QtCore import Qt,QThread,Signal
from PySide6.QtWidgets import (QCheckBox,QComboBox,QHBoxLayout,QListWidget,
    QListWidgetItem,QProgressBar,QSizePolicy,QSpinBox,QVBoxLayout)

from src.temporal import trials
from src.temporal.feedback import dataset
from src.temporal.train import BEST,V2,V3


class TrainingWorker(QThread):
    progress = Signal(object)

    def __init__(self,parent,vault,base,runs,epochs,feedback):
        super().__init__(parent)
        self.args = vault,base,runs,epochs,feedback
        self.cancel = Event()
        self.completed = 0
        self.error = ""
        self.next_update = 0.

    def report(self,info):
        now = monotonic()
        final = info["run"]==info["runs"] and info["epoch"]==info["epochs"]
        if now>=self.next_update or final:
            self.next_update = now+.15
            self.progress.emit(dict(info))

    def run(self):
        try:
            self.completed = len(trials.run(*self.args,self.report,self.cancel.is_set))
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class TrainingUI:
    def setup_training(self):
        from src.ops.ui import button,label,panel
        self.worker = None
        self._feedback_ready = False
        page = self.page("Huấn luyện")
        page.setSpacing(10)
        header = QHBoxLayout()
        header.addWidget(label("Huấn luyện trên PC","title"))
        header.addStretch()
        self.train_enabled = QCheckBox("Bật huấn luyện")
        header.addWidget(self.train_enabled)
        page.addLayout(header)
        intro = label("Chỉ tinh chỉnh lớp cuối. Mỗi lần chạy độc lập bắt đầu từ cùng bản gốc. Ứng dụng không tự thay mô hình.","muted")
        intro.setWordWrap(True)
        page.addWidget(intro)

        cards = QHBoxLayout()
        cards.setSpacing(14)
        page.addLayout(cards)
        left,settings = panel(QVBoxLayout)
        right,progress = panel(QVBoxLayout)
        for card,layout in ((left,settings),(right,progress)):
            layout.setSpacing(10)
            cards.addWidget(card,1)
        settings.addWidget(label("THIẾT LẬP","label"))
        model = QHBoxLayout()
        model.addWidget(label("Bản gốc"))
        self.train_base = QComboBox()
        self.train_base.setAccessibleName("Bản gốc để huấn luyện")
        self.train_base.addItems(["AIRTLab","RWF + AIRTLab","Bản mới  ·  thêm 3 video"])
        self.train_base.setCurrentIndex(-1)
        model.addWidget(self.train_base,1)
        settings.addLayout(model)
        numbers = QHBoxLayout()
        self.train_runs,self.train_epochs = QSpinBox(),QSpinBox()
        for spin,text,limit,value in ((self.train_runs,"Số lần chạy độc lập",100,1),
                                      (self.train_epochs,"Số vòng mỗi lần",1000,5)):
            group = QVBoxLayout()
            group.addWidget(label(text,"muted"))
            spin.setAccessibleName(text)
            spin.setRange(1,limit)
            spin.setValue(value)
            spin.setMinimumHeight(34)
            spin.setStyleSheet("QSpinBox{background:#f3f7f5;border:1px solid #c9dcd6;"
                               "border-radius:7px;padding-left:10px;font-weight:600}")
            group.addWidget(spin)
            numbers.addLayout(group,1)
        settings.addLayout(numbers)
        self.train_feedback = QCheckBox("Thêm phản hồi đã duyệt")
        settings.addWidget(self.train_feedback)
        self.train_counts = label("","muted")
        self.train_counts.setWordWrap(True)
        settings.addWidget(self.train_counts)

        progress.addWidget(label("TIẾN ĐỘ","label"))
        self.train_total = label("","metric")
        progress.addWidget(self.train_total)
        self.train_progress = QProgressBar()
        self.train_progress.setAccessibleName("Số vòng đã hoàn thành")
        self.train_progress.setTextVisible(False)
        self.train_progress.setFixedHeight(10)
        self.train_progress.setStyleSheet("QProgressBar{background:#e6efeb;border:none;border-radius:5px}"
                                          "QProgressBar::chunk{background:#10745e;border-radius:5px}")
        progress.addWidget(self.train_progress)
        self.train_status = label("")
        self.train_status.setWordWrap(True)
        self.train_status.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        self.train_status.setMaximumHeight(80)
        progress.addWidget(self.train_status,1)
        actions = QHBoxLayout()
        self.train_start = button("Bắt đầu",self.start_training,True)
        self.train_stop = button("Dừng",self.cancel_training)
        actions.addWidget(self.train_start,1)
        actions.addWidget(self.train_stop)
        progress.addLayout(actions)

        card,history = panel(QVBoxLayout)
        history.setSpacing(8)
        page.addWidget(card,1)
        heading = QHBoxLayout()
        self.train_history = label("Các bản thử đã lưu","metric")
        heading.addWidget(self.train_history)
        heading.addStretch()
        self.try_trial = button("Thử trên video",self._try_selected)
        heading.addWidget(self.try_trial)
        history.addLayout(heading)
        helptext = label("Mỗi lần giữ vòng có sai số thấp nhất trên 15 video dùng để chọn mô hình. "
                         "Số video đúng ở đây chỉ dùng để so sánh các vòng học.","muted")
        helptext.setWordWrap(True)
        history.addWidget(helptext)
        self.trial_list = QListWidget()
        self.trial_list.setAccessibleName("Lịch sử huấn luyện")
        self.trial_list.setUniformItemSizes(True)
        history.addWidget(self.trial_list,1)
        self.trial_list.currentRowChanged.connect(self._train_controls)
        self.train_enabled.toggled.connect(self._train_plan)
        self.train_feedback.toggled.connect(self._train_plan)
        self.train_base.currentIndexChanged.connect(self._train_plan)
        self.train_runs.valueChanged.connect(self._train_plan)
        self.train_epochs.valueChanged.connect(self._train_plan)
        self._train_plan()
        self.refresh_training()

    def _train_message(self,text):
        self.train_status.setText(text)
        self.train_status.setToolTip(text)

    def _train_controls(self):
        idle = self.worker is None
        enabled = idle and self.train_enabled.isChecked()
        feedback = self.train_feedback.isChecked()
        self.train_enabled.setEnabled(idle)
        for w in (self.train_runs,self.train_epochs,self.train_base):
            w.setEnabled(enabled)
        self.train_feedback.setEnabled(enabled and (self._feedback_ready or feedback))
        self.train_start.setEnabled(enabled and self.train_base.currentIndex()>=0
                                    and (not feedback or self._feedback_ready))
        self.train_stop.setEnabled(not idle and not self.worker.cancel.is_set())
        self.try_trial.setEnabled(idle and self.trial_list.currentRow()>=0)

    def _train_plan(self):
        if self.worker is not None:
            return
        total = self.train_runs.value()*self.train_epochs.value()
        self.train_total.setText(f"Dự kiến {total} vòng")
        self.train_progress.setRange(0,total)
        self.train_progress.setValue(0)
        self._train_message("Chọn Bắt đầu khi đã sẵn sàng." if self.train_enabled.isChecked()
                            else "Bật huấn luyện để thiết lập lần chạy.")
        self._train_controls()

    def refresh_training(self):
        available = []
        for index,path in enumerate((BEST,V2,V3)):
            exists = path.is_file()
            self.train_base.model().item(index).setEnabled(exists)
            if exists:
                available.append(index)
        if self.worker is None and self.train_base.currentIndex() not in available:
            self.train_base.setCurrentIndex(max(available,default=-1))
        if not available:
            self._train_message("Chưa có mô hình gốc trên máy.")
        try:
            _,_,y = dataset(self.vault)
            yes = int(y.sum())
            no = len(y)-yes
            self._feedback_ready = min(yes,no)>0
            note = "" if self._feedback_ready else "\nCần mẫu đã duyệt ở cả hai nhóm."
            self.train_counts.setText(f"Đã duyệt   ·   {yes} có bạo lực   ·   {no} không có bạo lực{note}")
        except Exception as exc:
            self._feedback_ready = False
            self.train_counts.setText("Không đọc được tập phản hồi.")
            self._train_message(str(exc))
        selected = self.trial_list.currentItem()
        keep = selected.data(Qt.UserRole) if selected else None
        self.trial_list.clear()
        try:
            for row in trials.list_trials(self.vault):
                stamp = datetime.fromtimestamp(row["when"]).strftime("%d/%m/%Y  %H:%M:%S")
                base = self.train_base.itemText(row["base"])
                item = QListWidgetItem(
                    f"{stamp}    ·    {base}    ·    Lần {row['run']}/{row['runs']}    ·    "
                    f"Vòng {row['epoch']}/{row['epochs']}    ·    Đúng {row['correct']}/{row['total']}"
                    f"    ·    {row['feedback']} phản hồi")
                item.setToolTip(f"Sai số {row['loss']:.4f}   ·   Seed {row['seed']}   ·   {row['id']}")
                item.setData(Qt.UserRole,row["id"])
                self.trial_list.addItem(item)
                if row["id"]==keep:
                    self.trial_list.setCurrentItem(item)
        except Exception as exc:
            self.trial_list.clear()
            self._train_message(f"Không đọc được lịch sử. {exc}")
        count = self.trial_list.count()
        if count and self.trial_list.currentRow()<0:
            self.trial_list.setCurrentRow(0)
        self.train_history.setText(f"Các bản thử đã lưu   ·   {count}" if count else "Chưa có bản thử đã lưu")
        self._train_controls()

    def _try_selected(self):
        item = self.trial_list.currentItem()
        if self.worker is None and item:
            try:
                self.preview_trial(item.data(Qt.UserRole))
            except Exception as exc:
                self._train_message(f"Không mở được bản thử. {exc}")

    def start_training(self):
        if self.worker is not None or not self.train_start.isEnabled():
            return
        self.pause()
        self._train_plan()
        self.worker = TrainingWorker(self,self.vault,self.train_base.currentIndex(),
                                     self.train_runs.value(),self.train_epochs.value(),
                                     self.train_feedback.isChecked())
        # PySide does not populate sender() for these Python mixin callbacks.
        # Capture the identity so a late signal cannot finish a newer job.
        job = self.worker
        job.progress.connect(lambda info:self._train_update(job,info),Qt.QueuedConnection)
        job.finished.connect(lambda:self._train_finished(job),Qt.QueuedConnection)
        self._train_controls()
        self._train_message("Đang chuẩn bị dữ liệu…")
        self.worker.start()

    def _train_update(self,job,info):
        if job is not self.worker or job.cancel.is_set():
            return
        done = (info["run"]-1)*info["epochs"]+info["epoch"]
        self.train_progress.setValue(done)
        self.train_total.setText(f"Lần {info['run']}/{info['runs']}   ·   Vòng {info['epoch']}/{info['epochs']}")
        self._train_message(f"Đúng {info['correct']}/{info['total']} video trên tập chọn mô hình."
                            f"\nSai số {info['loss']:.4f}")

    def _train_finished(self,worker):
        if worker is not self.worker:
            return
        self.worker = None
        worker.deleteLater()
        if worker.error:
            self._train_message(f"Huấn luyện gặp lỗi. {worker.error}")
        elif worker.cancel.is_set():
            self._train_message(f"Đã dừng. Hoàn tất {worker.completed} lần chạy.")
        else:
            self.train_progress.setValue(self.train_progress.maximum())
            self._train_message(f"Đã lưu {worker.completed} bản thử. Chọn một bản để thử trên video.")
        if worker.completed:
            self.trial_list.setCurrentRow(-1)
        self.refresh_training()

    def cancel_training(self):
        if self.worker is not None:
            self.worker.cancel.set()
            self._train_message("Đang dừng huấn luyện…")
            self._train_controls()

    def stop_training(self):
        """Wait only during shutdown, never when clicking the Stop button."""
        if self.worker is not None:
            self.worker.cancel.set()
            self.worker.wait()
            self.worker.deleteLater()
            self.worker = None
