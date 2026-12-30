"use client";

import { useEffect, useState } from "react";
import { Dialog } from "@/components/Dialog";
import { EventPanel } from "@/components/EventPanel";
import { isSafeMediaPath } from "@/lib/api";
import { formatVietnamTime, getEventKindLabel } from "@/lib/labels";
import { getEventsPage } from "@/lib/operations";
import type { EventRecord } from "@/lib/types";

type Counts = { positive: number; negative: number };
type Metrics = Counts & { recall: number; fpr: number; missed: number; correct?: number; false_positive?: number };
type Version = { id: string; baseline: Metrics; candidate: Metrics; train: number; holdout: number; improved: boolean };
type Sample = { id: string; at: number; features: string; thumbnail: string | null };
export type Learning = {
  policy: { environment: string; consent: boolean; reference: string; minimum: number };
  active: Version | null;
  trial: Version | null;
  previous_version: string | null;
  compare: { days?: number; can_publish?: boolean; shadow?: Metrics | null; old?: Metrics | null };
  readiness: { days: number; train: Counts; holdout: Counts; ready: boolean };
  pending: Sample[];
  profile: Record<string, number[]>;
  rows: { id: string; label: string; day: string }[];
  excluded: Record<string, string>;
  shifted: boolean;
  withdrawn: { id: string } | null;
  decision: { action: string; actor: string; reason: string; at: number; version: string } | null;
};
type Props = {
  data: Learning;
  post: (path: string, payload: unknown, success?: string) => Promise<void>;
  onReviewed: (item: EventRecord) => void;
};

const steps = ["Duyệt ví dụ", "Kiểm tra dữ liệu", "Thử bản mới", "Quyết định"];
const labels: Record<string, string> = {
  fight: "Xô xát", bullying_corner: "Dồn góc", non_fight_playful: "Đùa giỡn", false_positive: "Báo nhầm",
};
const versionName = (id: string | undefined | null) => !id || id === "default" ? "mặc định" : id;
const localTime = (ts: number) => formatVietnamTime(new Date(ts * 1000).toISOString());

function scene(values: number[]) {
  const people = values.slice(2).reduce((sum, v) => sum + v, 0);
  return "Khoảng " + Math.round(people) + " người · Độ sáng " + Math.round(values[0] * 100) + "%";
}

function Example({ src }: { src: string | null }) {
  const [failed, setFailed] = useState(false);
  if (!src || failed) return <span className="cw-muted">{failed ? "Không tải được ảnh" : "Mẫu này chỉ có thống kê"}</span>;
  return <img className="w-full rounded-lg aspect-video object-contain bg-stone-900" loading="lazy"
    alt="Ví dụ đã che mặt" src={src} onError={() => setFailed(true)} />;
}

function ReviewExamples({ data, post, onReviewed }: Props) {
  const [selected, setSelected] = useState<EventRecord>();
  const [events, setEvents] = useState<EventRecord[]>();
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let active = true;
    setFailed(false);
    getEventsPage({ report: true, state: "open", origin: "camera", level: "YELLOW_REVIEW" }, 0, 100)
      .then(page => {
        if (active) setEvents(page.items.filter(e => !e.is_demo && e.environment === data.policy.environment &&
          (e.event_kind === "fight" || e.event_kind === "bullying_corner")).slice(0, 12));
      })
      .catch(() => { if (active) setFailed(true); });
    return () => { active = false; };
  }, [data]);
  return <div className="grid gap-5 lg:grid-cols-2">
    <div className="min-w-0 space-y-2">
      <h3 className="font-semibold">Tình huống cần xác minh</h3>
      <p className="cw-muted">Xem ảnh hoặc đoạn phim rồi chọn kết luận. Nếu chưa chắc, chuyển cho người khác duyệt.</p>
      {failed ? <p role="alert" className="cw-warning">Chưa tải được phiếu. Hãy làm mới.</p>
        : !events ? <p>Đang tìm phiếu…</p> : !events.length && <p>Chưa có phiếu vàng cần duyệt trong nhóm gần đây.</p>}
      <div className="max-h-[28rem] overflow-y-auto space-y-3">
        {events?.map(e => <button key={e.event_id} className="cw-card grid w-full gap-3 p-3 items-center sm:grid-cols-2 text-left"
          onClick={() => setSelected(e)}>
          <Example src={e.privacy.protected_media ? e.privacy.keyframes.find(isSafeMediaPath) ?? null : null} />
          <span className="space-y-1">
            <strong className="block">{getEventKindLabel(e.event_kind)}</strong>
            <span className="cw-muted block">{e.camera_id} · {formatVietnamTime(e.timestamps.onset_utc)}</span>
            <span className="block underline">Xem và xác minh</span>
          </span>
        </button>)}
      </div>
      <a className="inline-block underline" href="/events/">Xem tất cả phiếu</a>
      {selected && <Dialog title="Xác minh sự việc" onClose={() => setSelected(undefined)}>
        <EventPanel initial={selected} onSaved={item => {
          if (item.review.review_state !== "acknowledged") setSelected(undefined);
          onReviewed(item);
        }} />
      </Dialog>}
    </div>
    <div className="min-w-0 space-y-2">
      <h3 className="font-semibold">Cảnh thường ngày</h3>
      <p className="cw-muted">Chọn “Bình thường” nếu mọi việc diễn ra như thường lệ. Camera ghi nhớ độ sáng và mật độ người theo giờ.</p>
      {!data.pending.length && <p>Chưa có cảnh mới để duyệt.</p>}
      <div className="max-h-[28rem] overflow-y-auto space-y-3">
        {data.pending.map(s => <div key={s.id} className="cw-card grid gap-3 p-3 items-center sm:grid-cols-2">
          <Example src={s.thumbnail?.startsWith("/api/v1/camera/") && !s.thumbnail.includes("..") ? s.thumbnail : null} />
          <div className="space-y-2">
            <p>{localTime(s.at)}</p>
            <p className="cw-muted">{scene(JSON.parse(s.features))}</p>
            <div className="flex flex-wrap gap-2">
              <button className="cw-primary" onClick={() => post("/normal/" + encodeURIComponent(s.id) + "?accept=true", {},
                "Đã lưu phản hồi. Cảnh này được dùng để học bối cảnh theo giờ.")}>Bình thường</button>
              <button className="cw-button" onClick={() => post("/normal/" + encodeURIComponent(s.id) + "?accept=false", {},
                "Đã bỏ qua. Cảnh này sẽ không được dùng để học.")}>Bỏ qua</button>
            </div>
          </div>
        </div>)}
      </div>
    </div>
  </div>;
}

function Readiness({ data }: { data: Learning }) {
  const { readiness, policy, rows, profile, excluded } = data;
  const minimum = policy.minimum;
  const missing: string[] = [];
  const groups = [["Học", readiness.train], ["Đối chiếu", readiness.holdout]] as const;
  for (const [name, counts] of groups) {
    if (counts.positive < minimum) missing.push(name + " còn thiếu " + (minimum - counts.positive) + " sự cố đã xác nhận.");
    if (counts.negative < minimum) missing.push(name + " còn thiếu " + (minimum - counts.negative) + " tình huống đùa giỡn hoặc báo nhầm.");
  }
  return <div className="space-y-3">
    <h3 className="font-semibold">{rows.length} mẫu hợp lệ · {readiness.days} ngày có dữ liệu</h3>
    <p>Camera học từ những ngày đầu và đối chiếu bằng các ngày mới hơn. Cần ít nhất 3 ngày riêng biệt.</p>
    <div className="grid sm:grid-cols-2 gap-3">
      {groups.map(([name, counts]) => <div key={name} className="cw-card p-3 space-y-2">
        <h4 className="font-semibold">{name}</h4>
        {([["Sự cố thật", counts.positive], ["Đùa giỡn hoặc báo nhầm", counts.negative]] as const).map(([label, count]) =>
          <label key={label} className="block">
            <span className="flex justify-between gap-2"><span>{label}</span><strong>{count}{minimum > 0 && " / " + minimum}</strong></span>
            {minimum > 0 && <progress className="w-full h-2 accent-emerald-700" max={minimum} value={Math.min(count, minimum)} />}
          </label>)}
      </div>)}
    </div>
    {!minimum && <p className="cw-warning">Cần thiết lập mức tối thiểu trong phần Quyền học.</p>}
    {!!missing.length && <ul className="cw-warning">{missing.map(m => <li key={m}>{m}</li>)}</ul>}
    <details>
      <summary className="cursor-pointer">Xem mẫu hợp lệ và lý do loại {Object.keys(excluded).length} phiếu</summary>
      <div className="max-h-64 overflow-auto mt-2 space-y-2 break-words">
        {rows.map(r => <p key={r.id}>{r.day} · {labels[r.label] ?? "Đã phân loại"} · <a className="underline" href={"/events/?id=" + encodeURIComponent(r.id)}>{r.id}</a></p>)}
        {Object.entries(excluded).map(([id, why]) => <p key={id}>{why} · <a className="underline" href={"/events/?id=" + encodeURIComponent(id)}>{id}</a></p>)}
      </div>
    </details>
    <details>
      <summary className="cursor-pointer">Bối cảnh bình thường theo giờ</summary>
      {!Object.keys(profile).length && <p className="cw-muted">Chưa có cảnh đã xác nhận.</p>}
      {Object.entries(profile).map(([hour, values]) => <p key={hour}>{hour} giờ · {scene(values)}</p>)}
    </details>
  </div>;
}

function Comparison({ title, old, next }: { title: string; old?: Metrics | null; next?: Metrics | null }) {
  if (!old || !next) return <p className="cw-warning">{title} · Chưa đủ để kết luận. Cần cả ca thật và ca báo nhầm hoặc đùa giỡn.</p>;
  return <div className="cw-card overflow-x-auto" tabIndex={0}>
    <table className="cw-table">
      <caption className="text-left px-3 pt-3 font-semibold">{title} · Cùng {old.positive + old.negative} mẫu</caption>
      <thead><tr><th scope="col">Bản</th><th scope="col">Ca đúng</th><th scope="col">Báo nhầm</th><th scope="col">Bỏ sót</th><th scope="col">Phát hiện</th></tr></thead>
      <tbody>{([["Hiện tại", old], ["Bản thử", next]] as const).map(([name, m]) =>
        <tr key={name}><th scope="row">{name}</th><td>{m.correct ?? m.positive - m.missed}</td>
          <td>{m.false_positive ?? Math.round(m.negative * m.fpr)}</td><td>{m.missed}</td><td>{(m.recall * 100).toFixed(1)}%</td></tr>)}</tbody>
    </table>
  </div>;
}

function guidance(data: Learning) {
  if (data.shifted) return "Kiểm tra góc camera trước khi tiếp tục.";
  if (!data.policy.consent) return "Bật quyền học khi có văn bản cho phép.";
  if (data.trial) {
    if (!data.trial.improved) return "Bản thử chưa tốt hơn khi đối chiếu. Nên giữ bản cũ.";
    if (data.compare.can_publish) return "Bản thử tốt hơn trên cả hai nhóm. Có thể áp dụng sau khi duyệt.";
    if ((data.compare.days ?? 0) < 7) return "Tiếp tục xác minh tình huống trong 7 ngày thử im lặng.";
    return data.compare.shadow ? "Bản thử chưa cải thiện trên dữ liệu mới. Nên giữ bản cũ." : "Chưa đủ mẫu mới để kết luận.";
  }
  if (!data.policy.minimum) return "Cần thiết lập mức tối thiểu trong phần Quyền học.";
  if (data.readiness.ready) return "Đủ dữ liệu. Có thể chuẩn bị bản thử.";
  return "Duyệt thêm ví dụ và kiểm tra những nhóm còn thiếu.";
}

export default function LearningSteps(props: Props) {
  const { data, post } = props;
  const { trial, compare, active, policy, previous_version } = data;
  const [step, setStep] = useState(trial ? (compare.can_publish ? 3 : 2) : 0);
  const [reason, setReason] = useState("");
  const canTrain = policy.consent && data.readiness.ready && !trial && !data.shifted;
  const canApprove = policy.consent && trial && compare.can_publish && !data.shifted;
  const days = compare.days ?? 0;
  const decision = (action: string) => {
    void post("/decision", { action, reason: reason.trim(), expected_trial: trial?.id ?? null, expected_active: active?.id ?? null });
    setReason("");
  };
  const needsReason = !!((step === 2 && canTrain) || (step === 3 && (active || trial)));
  const invalid = reason.trim().length < 3;
  return <section className="space-y-4">
    <div className="flex flex-wrap justify-between gap-2">
      <h2 className="font-semibold">Học theo môi trường · {policy.consent ? "Được phép" : "Đang tắt"}</h2>
      <span>{trial ? "Thử im lặng · " + days + "/7 ngày" : "Chưa có bản thử"}</span>
    </div>
    <p className={canApprove ? "cw-info" : "cw-muted"}>{guidance(data)}</p>
    <nav aria-label="Các bước dạy camera" className="grid gap-2 grid-cols-2 md:grid-cols-4">
      {steps.map((label, i) => <button key={label} className={step === i ? "cw-primary" : "cw-button"}
        aria-current={step === i ? "step" : undefined} onClick={() => { setReason(""); setStep(i); }}>{i + 1}. {label}</button>)}
    </nav>
    {step === 0 && (policy.consent && !data.shifted ? <ReviewExamples {...props} />
      : <p>Việc thu mẫu cần quyền học và góc nhìn ổn định. Vẫn có thể <a className="underline" href="/events/">xác minh sự cố</a> khi chưa bật học.</p>)}
    {step === 1 && <Readiness data={data} />}
    {step >= 2 && trial && <>
      <p>Bản thử {trial.id} · {trial.train} mẫu học · {trial.holdout} mẫu đối chiếu</p>
      <p>Chỉ thử gợi ý cho các phiếu vàng. Bản thử không phát thêm cảnh báo. Mỗi ngày cần ít nhất một giờ quan sát.</p>
      <progress className="h-2 w-full accent-emerald-700" aria-label="Ngày thử im lặng" value={Math.min(days, 7)} max={7} />
      <div className="grid xl:grid-cols-2 gap-3">
        <Comparison title="Đối chiếu ban đầu" old={trial.baseline} next={trial.candidate} />
        <Comparison title="Theo dõi im lặng" old={compare.old} next={compare.shadow} />
      </div>
    </>}
    {step === 2 && !trial && <p>{canTrain ? "Có thể tạo ngay hoặc chờ camera tự chuẩn bị khi có mẫu mới. Bản đang dùng giữ nguyên đến khi duyệt." : "Chưa thể thử bản mới. Xem lại quyền học và dữ liệu."}</p>}
    {step === 3 && <p>Đang dùng bản {versionName(active?.id)}. {trial ? "Áp dụng chỉ thay đổi thứ tự ưu tiên kiểm tra phiếu vàng." : "Chưa có bản thử để duyệt."}</p>}
    {needsReason && <label className="cw-field">Lý do quyết định (ít nhất 3 ký tự)
      <input className="cw-input" value={reason} maxLength={200} onChange={e => setReason(e.target.value)} />
    </label>}
    <div className="flex flex-wrap gap-2">
      {step === 2 && canTrain && <button className="cw-primary" disabled={invalid} onClick={() => decision("train")}>Tạo bản thử</button>}
      {step === 3 && trial && <button className="cw-button" disabled={invalid} onClick={() => decision("reject")}>Giữ bản cũ</button>}
      {step === 3 && canApprove && <button className="cw-primary" disabled={invalid} onClick={() => decision("approve")}>Áp dụng bản thử</button>}
      {step === 3 && active && !trial && previous_version && <button className="cw-button" disabled={invalid}
        onClick={() => decision("rollback")}>Quay về bản trước · {versionName(previous_version)}</button>}
      {step === 3 && active && !trial && previous_version !== "default" && <button className="cw-button" disabled={invalid}
        onClick={() => decision("reset")}>Về mặc định</button>}
    </div>
    {data.decision && <p className="cw-muted break-words">Ghi nhận gần nhất · {localTime(data.decision.at)} · {data.decision.actor} · {data.decision.reason} · Bản {versionName(data.decision.version)}</p>}
    {data.withdrawn && <p className="cw-warning">Đã thu hồi bản {data.withdrawn.id} do mẫu hoặc quyền thay đổi.</p>}
  </section>;
}
