"use client";

import { useEffect, useState } from "react";
import { requestJson } from "@/lib/api";

type Point = [number, number];
type Geometry = { polygons: Point[][]; points: Point[]; width_m: number; depth_m: number };
type Metrics = { positive: number; negative: number; recall: number; fpr: number; missed: number };
type Version = { id: string; baseline: Metrics; candidate: Metrics; train: number; holdout: number; improved: boolean };
type Camera = {
  geometry: Geometry;
  policy: { environment: string; consent: boolean; reference: string; minimum: number };
  active: Version | null;
  trial: Version | null;
  compare: { days?: number; can_publish?: boolean; shadow?: Metrics; old?: Metrics };
  field: { days: string[]; false_red: number; pending: number; missed: number; ready: boolean };
  pending: { id: string; at: number; features: string }[];
  profile: Record<string, number[]>;
  rows: { id: string; label: string; version: string }[];
  excluded: Record<string, string>;
  quiet: boolean;
  shifted: boolean;
  training_available: boolean;
  purge: { deleted: number; errors: number } | null;
  withdrawn: { id: string } | null;
  decision: { actor: string; reason: string; version: string } | null;
};

const base = "/api/v1/camera";
const btn = "cw-button";
function metrics(m?: Metrics) {
  if (!m) return "Thiếu mẫu đối chiếu";
  return m.positive+" ca thật · "+m.negative+" ca âm · Phát hiện "+(100*m.recall).toFixed(1)+"% · Báo nhầm "+(100*m.fpr).toFixed(1)+"% · Bỏ sót "+m.missed;
}
function scene(values: number[]) {
  return "Sáng "+Math.round(values[0]*100)+"% · Chuyển động "+values[1]+" · Mật độ 6 ô "+values.slice(2).join(" / ");
}

export default function CameraPanel({ onCapability }: { onCapability: (available: boolean) => void }) {
  const [data,setData]=useState<Camera>();
  const [geo,setGeo]=useState<Geometry>();
  const [draft,setDraft]=useState<Point[]>([]);
  const [shot,setShot]=useState("");
  const [reason,setReason]=useState("");
  const [day,setDay]=useState("");
  const [msg,setMsg]=useState("");
  const [busy,setBusy]=useState(false);
  async function refresh() {
    try {
      const r=await requestJson<Camera>(base);
      setData(r); setGeo(r.geometry); onCapability(r.training_available);
    } catch(e) { setMsg((e as Error).message); }
  }
  useEffect(()=>{ void refresh(); },[]);
  async function post(path:string, payload:unknown) {
    setBusy(true); setMsg("");
    try {
      await requestJson(base+path,{ method:"POST",body:JSON.stringify(payload) });
      await refresh(); setMsg("Đã ghi nhận trên thiết bị.");
    } catch(e) { setMsg((e as Error).message); }
    finally { setBusy(false); }
  }
  function decision(action:string) { return post("/decision",{action,reason,day}); }
  if (!data || !geo) return <p role="status">{msg || "Đang kiểm tra cấu hình camera…"}</p>;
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
    <details className="border-t pt-3">
      <summary className="cursor-pointer font-medium">Vùng loại trừ và hiệu chuẩn</summary>
      <p className="cw-muted my-2">Lấy hình khi đang chạy, chọn các đỉnh liên tiếp và dừng camera trước khi lưu. Với hiệu chuẩn, chọn bốn góc từ trên trái theo chiều kim đồng hồ.</p>
      <button className={btn} onClick={()=>setShot("/api/v1/stream/mjpeg?max_frames=1&t="+Date.now())}>Lấy ảnh đã che mặt</button>
      <div className="max-w-2xl relative bg-black aspect-video my-2" style={{aspectRatio:"672/384"}}>
        {shot && <img src={shot} alt="Góc camera đã bảo vệ" className="absolute w-full h-full" />}
        <svg className="absolute inset-0 w-full h-full cursor-crosshair" viewBox="0 0 672 384" onClick={e=>{
          const r=e.currentTarget.getBoundingClientRect();
          setDraft([...draft,[Math.round((e.clientX-r.left)*672/r.width),Math.round((e.clientY-r.top)*384/r.height)]]);
        }}>
          {[...geo.polygons,geo.points,draft].map((pts,i)=><polygon key={i} points={pts.join(" ")} fillOpacity=".25" fill={i<geo.polygons.length?"#ef4444":"#00d4af"} stroke="white" strokeWidth={2}/>)}
          {draft.map(([x,y],i)=><circle key={i} cx={x} cy={y} r={4} fill="#fcd34d"/>)}
        </svg>
      </div>
      <div className="flex flex-wrap gap-2">
        <button className={btn} onClick={()=>setDraft(draft.slice(0,-1))}>Lùi một điểm</button>
        <button className={btn} disabled={draft.length<3} onClick={()=>{setGeo({...geo,polygons:[...geo.polygons,draft]});setDraft([]);}}>Thêm vùng loại</button>
        <button className={btn} disabled={draft.length!==4} onClick={()=>{setGeo({...geo,points:draft});setDraft([]);}}>Đặt 4 góc</button>
        <button className={btn} onClick={()=>{setDraft([]);setGeo({...geo,points:[],polygons:[]});}}>Xóa vùng vẽ</button>
        {(["width_m","depth_m"] as const).map(k=><label key={k}>{k==="width_m"?"Rộng":"Sâu"} (m) <input className="cw-input w-20" type="number" step=".1" value={geo[k]} onChange={e=>setGeo({...geo,[k]:Number(e.target.value)})}/></label>)}
        <button className="cw-primary" disabled={draft.length!==0} onClick={()=>post("/geometry",geo)}>Lưu vùng</button>
      </div>
    </details>
    <details className="border-t pt-3">
      <summary className="cursor-pointer font-medium">Học theo môi trường · {p.consent?"Được phép":"Đang tắt"} · {data.rows.length} mẫu hợp lệ</summary>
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
      <div className="max-h-60 overflow-auto space-y-2 mt-3">
      {Object.entries(data.profile).map(([hour,values])=><p key={hour}>{hour} giờ · {scene(values)}</p>)}
      {data.pending.map(s=><div className="flex flex-wrap gap-2 items-center" key={s.id}>
        <span>{new Date(s.at*1000).toLocaleString("vi-VN")} · {scene(JSON.parse(s.features))}</span>
        <button className={btn} onClick={()=>post("/normal/"+s.id+"?accept=true",{})}>Bình thường</button>
        <button className={btn} onClick={()=>post("/normal/"+s.id+"?accept=false",{})}>Loại</button>
      </div>)}
      {data.rows.map(r=><p key={r.id}>{r.id} · {r.label} · {r.version}</p>)}
      {Object.entries(data.excluded).map(([id,why])=><p key={id}>{id} · {why}</p>)}
      </div>
    </details>
    <details className="border-t pt-3">
      <summary className="cursor-pointer font-medium">Đối chiếu và phê duyệt · {data.field.days.length}/14 ngày học</summary>
      <div className="space-y-3 mt-3">
        <p>Đỏ giả {data.field.false_red}/8 · Còn chờ {data.field.pending} · Bỏ sót {data.field.missed} · Đã xác nhận {data.field.days.join(", ")||"chưa có ngày nào"}</p>
        <label className="cw-field">Lý do hoặc số văn bản phê duyệt<input className="cw-input" value={reason} onChange={e=>setReason(e.target.value)}/></label>
        <div className="flex flex-wrap gap-2">
          <input className="cw-input" aria-label="Ngày học" type="date" value={day} onChange={e=>setDay(e.target.value)}/>
          <button className={btn} disabled={!day} onClick={()=>decision("attest")}>Xác nhận ngày học</button>
          <button className={btn} disabled={data.quiet} onClick={()=>decision("quiet")}>Bật chạy im lặng</button>
          <button className={btn} disabled={!data.quiet||!data.field.ready} onClick={()=>decision("live")}>Bật cảnh báo chính thức</button>
        </div>
        {data.trial && <div>
          <p>Bản thử {data.trial.id} · {data.trial.train} mẫu học · {data.trial.holdout} đối chiếu · {data.compare.days}/7 ngày</p>
          <p>Hiện tại · {metrics(data.trial.baseline)}</p><p>Bản thử · {metrics(data.trial.candidate)}</p>
          <p>Đối chiếu tiếp theo · {metrics(data.compare.shadow)}</p>
        </div>}
        <div className="flex flex-wrap gap-2">
          <button className={btn} disabled={!p.consent||!!data.trial} onClick={()=>decision("train")}>Tạo bản thử</button>
          <button className={btn} disabled={!data.compare.can_publish} onClick={()=>decision("approve")}>Duyệt bản thử</button>
          <button className={btn} disabled={!data.trial} onClick={()=>decision("reject")}>Loại bản thử</button>
          <button className={btn} disabled={!data.active} onClick={()=>decision("rollback")}>Quay về bản trước</button>
          <button className={btn} onClick={()=>decision("reset")}>Về mặc định</button>
        </div>
        {data.decision && <p>{data.decision.actor} · {data.decision.reason} · Bản {data.decision.version}</p>}
        {data.withdrawn && <p>Đã thu hồi bản {data.withdrawn.id} do mẫu hoặc quyền thay đổi.</p>}
        {data.purge && <p>Lượt dọn gần nhất · Đã xóa {data.purge.deleted} · Lỗi {data.purge.errors}</p>}
      </div>
    </details>
    </fieldset>
    {msg && <p role="status">{msg}</p>}
  </section>;
}
