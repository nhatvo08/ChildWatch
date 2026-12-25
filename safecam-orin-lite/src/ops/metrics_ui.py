"""Read-only metrics from paired PC evaluation. No model is promoted here."""
import json
import cv2
import numpy as np
from PySide6.QtWidgets import QHBoxLayout,QVBoxLayout,QGridLayout,QComboBox,QProgressBar
from src.temporal.train import V2_REPORT,V2,V3_REPORT,V3,BEST
from src.ingest.rwf import ROOT
from src.ingest.manifest import sha
from src.ops.lab import DATA

COMPARISON = ROOT/"comparison.json"
REPLAY = ROOT/"replay.json"
V3_LABEL = "Bản mới  ·  thêm 3 video"
COLORS = ("#087963","#357497","#b45b14","#b44155")


def percent(n,d):
    return f"{n/d:.1%}".replace(".",",") if d else "—"


def counts(stats,expected):
    result = tuple(stats[k] for k in ("tp","tn","fp","fn"))
    if (any(type(n)!=int or n<0 for n in result)
            or not expected or sum(result)!=expected):
        raise ValueError("Số liệu không khớp")
    return result


def history_image(history,chosen):
    from src.ops.ui import pixmap
    data = np.array([(r["loss"],r["val_f1"]) for r in history],float)
    if (not 1<=chosen<=len(data) or not np.isfinite(data).all()
            or data.min()<0 or data[:,1].max()>1):
        raise ValueError("Lịch sử không hợp lệ")
    data[:,0] /= max(.00001,data[:,0].max())
    chart = np.full((120,960,3),(248,250,247),np.uint8)
    for y in range(10,111,25):
        cv2.line(chart,(0,y),(960,y),(227,234,226))
    for label,y in (("1",14),("0.5",65),("0",114)):
        cv2.putText(chart,label,(2,y),0,.42,(104,110,81),1,cv2.LINE_AA)
    xs = np.linspace(36,950,len(data)).astype(np.int32)
    x = int(xs[chosen-1])
    cv2.line(chart,(x,0),(x,120),(172,187,170),2)
    for series,color in zip(data.T,((44,135,222),(99,121,8))):
        points = np.int32(np.column_stack((xs,110-100*series)))
        cv2.polylines(chart,[points],False,color,3,cv2.LINE_AA)
        cv2.circle(chart,tuple(points[chosen-1]),5,color,-1,cv2.LINE_AA)
    return pixmap(chart)


class Metrics:
    def setup_metrics(self):
        from src.ops.ui import label,button,panel
        page = self.training = self.page("Hiệu quả nhận diện")
        head = QHBoxLayout()
        head.addWidget(label("Hiệu quả nhận diện","title"))
        head.addStretch()
        self.measure,self.edition = QComboBox(),QComboBox()
        self.measure.addItems(["Yêu cầu xác minh","Cảnh đủ dữ liệu cặp"])
        self.edition.addItems(["Bản thử  ·  RWF + AIRTLab","Bản cũ  ·  AIRTLab"])
        if V3.is_file():
            self.edition.addItem(V3_LABEL)
        self.edition.setToolTip("Chỉ đổi báo cáo. Chọn mô hình chạy video ở mục Phân tích video.")
        for box,title in ((self.measure,"Cách đánh giá"),(self.edition,"Bản mô hình cần xem")):
            box.setAccessibleName(title)
            box.currentIndexChanged.connect(self.reload_metrics)
            head.addWidget(box)
        head.addWidget(button("Đọc lại",self.reload_metrics))
        page.addLayout(head)
        self.scope = label("","muted")
        self.scope.setWordWrap(True)
        page.addWidget(self.scope)
        self.summary,summary = panel(QVBoxLayout,"results",0)
        page.addWidget(self.summary,1)
        row = QHBoxLayout()
        row.setSpacing(16)
        summary.addLayout(row,3)
        left,body = panel(QVBoxLayout)
        row.addWidget(left,1)
        body.addWidget(label("TỶ LỆ ĐÚNG  /  SO VỚI NHÃN NGUỒN","label"))
        headline = QHBoxLayout()
        self.accuracy = label("")
        self.accuracy.setStyleSheet("font-size:42px;font-weight:700;color:#106957")
        self.correct = label("","metric")
        headline.addWidget(self.accuracy)
        headline.addStretch()
        headline.addWidget(self.correct)
        body.addLayout(headline)
        self.segments = label("")
        self.segments.setFixedHeight(16)
        self.segments.setScaledContents(True)
        body.addWidget(self.segments)
        self.outcomes = []
        grid = QGridLayout()
        for i,color in enumerate(COLORS):
            w = label("")
            w.setStyleSheet(f"color:{color};font-weight:600;font-size:16px")
            self.outcomes.append(w)
            grid.addWidget(w,i//2,i%2)
        body.addLayout(grid)
        self.comparison = label("","muted")
        self.comparison.setWordWrap(True)
        body.addWidget(self.comparison)
        right,rates = panel(QVBoxLayout)
        row.addWidget(right,1)
        rates.setSpacing(6)
        rates.addWidget(label("ĐỌC KẾT QUẢ","label"))
        self.rates = []
        for name,color in zip(("Tìm thấy","Báo đúng","Điểm F1"),COLORS):
            line = QHBoxLayout()
            caption = label(name,"metric")
            value = label("","metric")
            line.addWidget(caption)
            line.addStretch()
            line.addWidget(value)
            rates.addLayout(line)
            bar = QProgressBar()
            bar.setAccessibleName(name)
            bar.setRange(0,1000)
            bar.setFixedHeight(8)
            bar.setTextVisible(False)
            bar.setStyleSheet("QProgressBar{background:#e8eeeb;border:none;border-radius:4px}"
                              "QProgressBar::chunk{background:"+color+";border-radius:4px}")
            rates.addWidget(bar)
            helptext = label("","muted")
            helptext.setWordWrap(True)
            rates.addWidget(helptext)
            self.rates.append((value,bar,helptext))
        self.quality = self.rates[0][2]
        curve,plot = panel(QVBoxLayout)
        plot.setSpacing(8)
        summary.addWidget(curve,2)
        self.epochs = label("","metric")
        plot.addWidget(self.epochs)
        self.chart = label("")
        self.chart.setScaledContents(True)
        self.chart.setMinimumHeight(80)
        self.chart.setSizePolicy(self.chart.sizePolicy().Policy.Ignored,self.chart.sizePolicy().Policy.Expanding)
        plot.addWidget(self.chart,1)
        plot.addWidget(label("Xanh   F1 trên tập chọn mô hình     •     Cam   Sai số khi học (đã quy về 0–1)     •     Vạch dọc   Vòng được chọn","muted"))
        self.limit = label("","muted")
        self.limit.setWordWrap(True)
        summary.addWidget(self.limit)
        self.reload_metrics()

    def reload_metrics(self):
        from src.ops.ui import pixmap
        self.summary.hide()
        try:
            report = json.loads(COMPARISON.read_text("utf8"))
            edition = self.edition.currentIndex()
            new = edition==2
            fit = json.loads((V3_REPORT if new else V2_REPORT).read_text("utf8"))
            if (report["model_sha"]!={"candidate":sha(V2),"baseline":sha(BEST)}
                    or report["manifest"]!=sha(DATA/"manifest.csv")
                    or report["model_sha"]["candidate"]!=fit["parent" if new else "model"]):
                raise ValueError("Phiên bản đã thay đổi")
            if new and (fit["model"]!=sha(V3) or fit["manifest"]!=report["manifest"]):
                raise ValueError("Báo cáo bản mới không khớp")
            n,covered = len(report["observations"]),report["coverage"]
            scene = self.measure.currentIndex()==1
            total = covered if scene else n
            playback = report
            if not scene and REPLAY.exists():
                playback = json.loads(REPLAY.read_text("utf8"))
                required = dict(report["model_sha"])
                if new:
                    required["local"] = fit["model"]
                if (playback["manifest"]!=report["manifest"]
                        or any(playback["model_sha"].get(k)!=v for k,v in required.items())
                        or [(r["file"],r["y"]) for r in playback["observations"]]!=
                           [(r["file"],r["y"]) for r in report["observations"]]):
                    raise ValueError("Bộ đánh giá thay đổi")

            def measured(name):
                return counts(report["scores"][name]["scene"] if scene else playback["queue"][name],total)

            reference = measured("candidate" if edition else "baseline")
            if new:
                if scene or playback is report:
                    tp,tn,fp,fn = counts(fit["scores"]["scene"] if scene else fit["queue"],total)
                else:
                    tp,tn,fp,fn = measured("local")
                if tp+fn!=reference[0]+reference[3]:
                    raise ValueError("Phân bố nhãn khác bản thử")
            else:
                tp,tn,fp,fn = measured("baseline" if edition else "candidate")
            history,chosen = fit["history"],fit["best_epoch"]
            self.chart.setPixmap(history_image(history,chosen))
            curve_name = "bản mới" if new else "bản thử"
            self.epochs.setText(f"Quá trình học của {curve_name}    ·    Chọn vòng {chosen}/{len(history)}")
            method = (f"Ngưỡng trung bình 0,5 trên {covered}/{n} video đủ dữ liệu cặp."
                      if scene else "Phát lại trên PC. Có ít nhất một yêu cầu xác minh trước khi lọc trùng và áp hạn mức."
                      if playback is not report else "Báo cáo cũ trước khi cập nhật theo dõi. Cần đo lại trên PC.")
            self.scope.setText(f"RWF-2000    /    {tp+fn} video bạo lực  ·  {tn+fp} video bình thường     /     {method}")
            self.accuracy.setText(percent(tp+tn,total))
            self.correct.setText(f"Đúng {tp+tn}/{total} video")
            parts = []
            for w,label,count,color in zip(self.outcomes,("Báo đúng","Không báo là đúng","Báo nhầm","Bỏ sót"),
                                            (tp,tn,fp,fn),COLORS):
                w.setText(f"{count}   {label}")
                parts.extend([tuple(bytes.fromhex(color[1:])[::-1])]*count)
            self.segments.setPixmap(pixmap(np.array([parts],np.uint8).repeat(28,axis=1)))
            other = sum(reference[:2])
            name = "Bản thử" if edition else "Bản cũ"
            diff = tp+tn-other
            comparison = ("Hai bản có cùng số video đúng." if not diff else
                          f"Bản đang xem đúng {'nhiều' if diff>0 else 'ít'} hơn {abs(diff)} video.")
            self.comparison.setText(f"{name} đúng {other}/{total} ({percent(other,total)}). {comparison}")
            values = ((tp,tp+fn,f"Nhận ra {tp}/{tp+fn} video có bạo lực (Recall)."),
                      (tp,tp+fp,f"Có bạo lực trong {tp}/{tp+fp} video được báo (Precision)."),
                      (2*tp,2*tp+fp+fn,"Cân bằng khả năng tìm thấy và báo đúng."))
            for (value,bar,hint),(num,den,note) in zip(self.rates,values):
                value.setText(percent(num,den))
                bar.setValue(round(1000*num/den) if den else 0)
                hint.setText(note if den else "Chưa đủ dữ liệu để tính.")
            context = "Tập kiểm tra chưa có video lớp học." if not report["classroom_clips"] else ""
            self.limit.setText(f"Mẫu nhỏ. {context} Kết quả chỉ dùng để so sánh trên PC. Người xem quyết định nhãn cuối cùng.")
        except (OSError,ValueError,TypeError,KeyError,IndexError,OverflowError):
            self.scope.setText("Chưa có báo cáo hợp lệ cho bộ video và mô hình đã chọn. Hãy đo lại rồi chọn Đọc lại.")
            return
        self.summary.show()
