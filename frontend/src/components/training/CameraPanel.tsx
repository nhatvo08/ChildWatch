"use client";

import { useEffect, useState } from "react";
import { requestJson } from "@/lib/api";

import { ZoneEditor, type Geometry, type GeometryMeta } from "./ZoneEditor";

import LearningSteps, { type Learning } from "./LearningSteps";

type Camera = Learning & {
  geometry: Geometry;
  geometry_meta: GeometryMeta;
  field: { days: string[]; false_red: number; pending: number; missed: number; ready: boolean };
  quiet: boolean;
  training_available: boolean;
  purge: { deleted: number; errors: number } | null;
};

const base = "/api/v1/camera";
const btn = "cw-button";

export default function CameraPanel({ onCapability, running }: { running?: boolean; onCapability: (available: boolean) => void }) {
  const [data,setData]=useState<Camera>();
  const [reason,setReason]=useState("");
  const [day,setDay]=useState("");
  const [msg,setMsg]=useState("");
  const [busy,setBusy]=useState(false);
  async function refresh() {
    try {
      const r=await requestJson<Camera>(base);
      setData(r); onCapability(r.training_available);
    } catch(e) { setMsg((e as Error).message); }
  }
  useEffect(()=>{ void refresh(); },[]);
  async function post(path:string, payload:unknown, success?:string) {
    setBusy(true); setMsg("");
    try {
      await requestJson(base+path,{ method:"POST",body:JSON.stringify(payload) });
      await refresh(); setMsg(success || "Đã ghi nhận trên thiết bị.");
    } catch(e) { setMsg((e as Error).message); }
    finally { setBusy(false); }
  }
  function decision(action:string) { return post("/decision",{action,reason,day}); }
  if (!data) return <p role="status">{msg || "Đang kiểm tra cấu hình camera…"}</p>;
  const p=data.policy;
  return <section className="rounded-xl border border-cream-border dark:border-graphite-border p-4 space-y-3 text-sm">
    <header className="flex gap-3 items-center flex-wrap">
      <h2 className="font-semibold">Một camera · {data.quiet?"Chạy thử im lặng":"Giám sát"}</h2>
      <span className="cw-muted">Góc {p.environment} · Bản hỗ trợ {data.active?.id ?? "mặc định"}</span>
      <button className={btn+" ml-auto"} onClick={refresh}>Làm mới</button>
    </header>
    {!data.training_available && <p className="cw-warning">Máy này chỉ chạy nhận diện và học bổ sung tại chỗ. Huấn luyện mạng chính cần máy phát triển.</p>}
    {data.shifted && <p className="cw-warning">Góc nhìn có thay đổi. Kiểm tra vị trí trước khi duyệt dữ liệu.</p>}
    <fieldset disabled={busy} className="space-y-3">
    <LearningSteps key={p.environment} data={data} post={post} onReviewed={async item=>{
      const latest=await requestJson<Camera>(base);
      setData(latest);
      const why=latest.excluded[item.event_id];
      setMsg("Đã lưu phản hồi. " + (why || (latest.rows.some(r=>r.id===item.event_id)
        ? "Mẫu đủ điều kiện đối chiếu." : "Chưa đưa vào nhóm học.")));
    }}/>
    <details className="border-t pt-3">
      <summary className="cursor-pointer font-medium">Thiết lập camera · Khu vực</summary>
      <ZoneEditor key={p.environment + ":" + data.geometry_meta.version} geometry={data.geometry} meta={data.geometry_meta} running={running} post={post} />
    </details>
    <details className="border-t pt-3">
      <summary className="cursor-pointer font-medium">Quyền học · {p.consent?"Được phép":"Đang tắt"} · {data.rows.length} mẫu hợp lệ</summary>
      <p className="cw-muted my-2">Mô hình gốc giữ nguyên. Bản bổ sung chỉ gợi ý khi xem ca vàng. Thu hồi quyền sẽ xóa mẫu bổ sung và dừng dùng bản đã học.</p>
      <form key={JSON.stringify(p)} className="flex flex-wrap gap-3 items-end" onSubmit={e=>{
        e.preventDefault();
        const f=new FormData(e.currentTarget);
        const move=f.has("move");
        if ((move || (p.consent && !f.has("consent"))) && !window.confirm("Xác nhận thay đổi phạm vi dữ liệu và trở về bản mặc định?")) return;
        void post("/policy",{consent:f.has("consent"),reference:f.get("reference"),minimum:Number(f.get("minimum")),move});
      }}>
        <label><input name="consent" type="checkbox" defaultChecked={p.consent}/> Cho phép học</label>
        <label className="cw-field">Mã văn bản<input className="cw-input" name="reference" defaultValue={p.reference}/></label>
        <label className="cw-field">Tối thiểu mỗi loại mỗi tập<input className="cw-input" type="number" min={0} max={500} name="minimum" defaultValue={p.minimum}/></label>
        <label><input type="checkbox" name="move"/> Đổi góc camera</label>
        <button className={btn}>Lưu quyền</button>
      </form>
    </details>
    <details className="border-t pt-3">
      <summary className="cursor-pointer font-medium">Vận hành tại trường · {data.field.days.length}/14 ngày học</summary>
      <div className="space-y-3 mt-3">
        <p>Đỏ giả {data.field.false_red}/8 · Còn chờ {data.field.pending} · Bỏ sót {data.field.missed} · Đã xác nhận {data.field.days.join(", ")||"chưa có ngày nào"}</p>
        <label className="cw-field">Lý do hoặc số văn bản phê duyệt<input className="cw-input" value={reason} onChange={e=>setReason(e.target.value)}/></label>
        <div className="flex flex-wrap gap-2">
          <input className="cw-input" aria-label="Ngày học" type="date" value={day} onChange={e=>setDay(e.target.value)}/>
          <button className={btn} disabled={!day} onClick={()=>decision("attest")}>Xác nhận ngày học</button>
          <button className={btn} disabled={data.quiet} onClick={()=>decision("quiet")}>Bật chạy im lặng</button>
          <button className={btn} disabled={!data.quiet||!data.field.ready} onClick={()=>decision("live")}>Bật cảnh báo chính thức</button>
        </div>
        {data.purge && <p>Lượt dọn gần nhất · Đã xóa {data.purge.deleted} · Lỗi {data.purge.errors}</p>}
      </div>
    </details>
    </fieldset>
    {msg && <p role="status">{msg}</p>}
  </section>;
}
