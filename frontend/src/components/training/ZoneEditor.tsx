"use client";

import { useState } from "react";
import { stopStream } from "@/lib/api";
import { formatVietnamTime } from "@/lib/labels";

type Point = [number, number];
type Zone = { id: string; name: string; enabled: boolean; points: Point[] };
export type Geometry = {
  polygons: Point[][];
  restricted: Zone[];
  points: Point[];
  width_m: number;
  depth_m: number;
};
export type GeometryMeta = {
  version: number;
  environment: string;
  actor: string;
  at: number;
  can_restore: boolean;
};
type Props = {
  geometry: Geometry;
  meta: GeometryMeta;
  running: boolean | undefined;
  post: (path: string, payload: unknown) => Promise<void>;
};

const width = 672;
const height = 384;
const pixels = ([x, y]: Point): Point => [x * width, y * height];
const relative = ([x, y]: Point): Point => [x / width, y / height];
const tools = { restricted: "Vẽ vùng cấm", excluded: "Vẽ vùng loại trừ", calibration: "Hiệu chuẩn" };
type Tool = keyof typeof tools;

function shapeError(points: Point[], tool: Tool) {
  if (tool === "calibration" && points.length !== 4) return "Cần đủ 4 góc.";
  if (points.length < 3) return "Chọn ít nhất 3 đỉnh.";
  // All other vertices must lie strictly on the same side of each edge.
  let direction = 0;
  for (const [i, [x, y]] of points.entries()) {
    const next = (i + 1) % points.length;
    const [a, b] = points[next];
    for (const [j, [u, v]] of points.entries()) {
      if (i === j || j === next) continue;
      const side = Math.sign((a - x) * (v - y) - (b - y) * (u - x));
      if (!side || (direction && direction !== side)) return "Chọn các đỉnh theo vòng ngoài của đa giác lồi. Tránh trùng điểm hoặc cắt chéo.";
      direction = side;
    }
  }
  return tool === "calibration" && direction < 0 ? "Chọn lại từ trái trên theo chiều kim đồng hồ." : "";
}

export function ZoneEditor({ geometry, meta, running, post }: Props) {
  const [geo, setGeo] = useState(geometry);
  const [tool, setTool] = useState<Tool>("restricted");
  const [draft, setDraft] = useState<Point[]>([]);
  const [editing, setEditing] = useState<string | null>(null);
  const [name, setName] = useState("");
  const [snapshot, setSnapshot] = useState("");
  const [notice, setNotice] = useState("");
  const [stopping, setStopping] = useState(false);

  const dirty = JSON.stringify(geometry) !== JSON.stringify(geo);
  const drafting = !!(draft.length || name || editing);
  const maxPoints = tool === "calibration" ? 4 : 32;
  const error = shapeError(draft, tool);
  const duplicate = geo.restricted.some(z => z.id !== editing && z.name.toLowerCase() === name.trim().toLowerCase());
  const needsName = tool === "restricted" && (!name.trim() || duplicate);
  const blocked = drafting || stopping || running === true;

  function resetDraft() {
    setEditing(null);
    setName("");
    setDraft([]);
  }
  function updateZone(id: string, changes: Partial<Zone>) {
    setGeo({ ...geo, restricted: geo.restricted.map(z => z.id === id ? { ...z, ...changes } : z) });
  }
  function finish() {
    if (error || needsName) return;
    if (tool === "restricted") {
      const zone = { name: name.trim(), points: draft.map(relative) };
      if (editing) updateZone(editing, zone);
      else setGeo({ ...geo, restricted: [...geo.restricted, { ...zone, id: "z-" + Date.now(), enabled: true }] });
    } else if (tool === "excluded") {
      setGeo({ ...geo, polygons: [...geo.polygons, draft] });
    } else setGeo({ ...geo, points: draft });
    resetDraft();
  }

  async function stop() {
    if (!window.confirm("Dừng giám sát cho tất cả người trực? Sau khi lưu, mở lại camera tại trang Giám sát.")) return;
    setStopping(true);
    try {
      await stopStream();
      setNotice("Đã dừng. Sau khi lưu, hãy mở lại camera tại trang Giám sát.");
    } catch (e) {
      setNotice((e as Error).message);
    } finally {
      setStopping(false);
    }
  }

  return <div className="mt-4 space-y-4">
    <p>Vùng cấm báo ngay khi có người vào. Vùng loại trừ bỏ qua phân tích. Phần còn lại giám sát bình thường.</p>
    <div className="flex flex-wrap gap-2 items-center">
      <button className="cw-button" onClick={() => {
        setNotice("");
        setSnapshot("/api/v1/camera/snapshot?t=" + Date.now());
      }}>Lấy ảnh đã che mặt</button>
      <span className="cw-muted">Lấy ảnh khi camera đang chạy. Dừng nguồn trước khi lưu.</span>
    </div>
    {notice && <p role="status" className="cw-warning">{notice}</p>}
    <div className="grid gap-4 xl:grid-cols-[minmax(0,2fr)_minmax(17rem,1fr)]">
      <div className="min-w-0">
        <div className="flex flex-wrap gap-2 mb-3">
          {(Object.keys(tools) as Tool[]).map(t => <button key={t} aria-pressed={t === tool}
            className={t === tool ? "cw-primary" : "cw-button"} disabled={drafting && t !== tool}
            onClick={() => setTool(t)}>{tools[t]}</button>)}
        </div>
        <div className="relative bg-stone-900 rounded-lg overflow-hidden" style={{ aspectRatio: width / height }}>
          {snapshot
            ? <img key={snapshot} src={snapshot} alt="Góc camera đã che mặt" className="absolute w-full h-full"
                onError={() => { setSnapshot(""); setNotice("Chưa lấy được ảnh. Kiểm tra nguồn hình và thử lại."); }} />
            : <span className="absolute top-2 left-3 text-stone-300 text-xs">Sơ đồ · Chưa lấy ảnh</span>}
          <svg className="absolute inset-0 w-full h-full cursor-crosshair" viewBox="0 0 672 384"
            aria-label="Sơ đồ khu vực camera" role="img" onClick={e => {
              if (draft.length >= maxPoints || e.currentTarget.closest("fieldset:disabled")) return;
              const r = e.currentTarget.getBoundingClientRect();
              setDraft([...draft, [Math.round((e.clientX - r.left) * width / r.width), Math.round((e.clientY - r.top) * height / r.height)]]);
            }}>
            {geo.polygons.map((pts, i) => <polygon key={i} points={pts.join(" ")} stroke="#cbd5e1" fill="#cbd5e1" fillOpacity=".32" strokeDasharray="7 4" strokeWidth="3" />)}
            {geo.points.length > 0 && <polygon points={geo.points.join(" ")} stroke="#5eead4" strokeDasharray="2 4" fill="none" strokeWidth="3" />}
            {geo.restricted.filter(z => z.id !== editing).map(z => {
              const pts = z.points.map(pixels);
              const [x, y] = pts[0];
              return <g key={z.id} opacity={z.enabled ? 1 : 0.5}>
                <polygon points={pts.join(" ")} fill="#f43f5e" fillOpacity=".3" stroke="#fb7185" strokeWidth="4" />
                <text x={Math.min(x, 530)} y={Math.max(y, 22)} fontSize="18" stroke="black" strokeWidth="3" paintOrder="stroke" fill="white">{z.name}</text>
              </g>;
            })}
            {draft.length > 1 && <polygon points={draft.join(" ")} fill="#fcd34d" fillOpacity=".25" stroke="#fcd34d" strokeWidth="3" />}
            {draft.map(([x, y], i) => <circle key={i} cx={x} cy={y} r={5} fill="#fcd34d" stroke="black" />)}
          </svg>
        </div>
        <p className="cw-muted mt-2">Đỏ liền · Vùng cấm &nbsp; / &nbsp; Xám đứt · Loại trừ &nbsp; / &nbsp; Xanh chấm · Hiệu chuẩn &nbsp; / &nbsp; Vàng · Đang vẽ</p>
      </div>
      <div className="space-y-3">
        {tool === "restricted" && <label className="cw-field">Tên vùng cấm
          <input className="cw-input" placeholder="Ví dụ, Cầu thang tầng 2" value={name} maxLength={60} onChange={e => setName(e.target.value)} />
        </label>}
        {duplicate && <p className="cw-warning">Tên vùng đã được dùng.</p>}
        <p>{tool === "calibration" ? "Chọn 4 góc từ trái trên theo chiều kim đồng hồ." : "Chấm các góc theo thứ tự. Tránh chồng lên vùng khác."}</p>
        <details>
          <summary className="cursor-pointer cw-muted">Nhập điểm bằng bàn phím</summary>
          <form className="flex items-end mt-2 gap-2" onSubmit={e => {
            e.preventDefault();
            if (draft.length >= maxPoints) return;
            const form = new FormData(e.currentTarget);
            setDraft([...draft, [Number(form.get("x")), Number(form.get("y"))]]);
          }}>
            <label className="cw-field">X (0–672)<input className="cw-input" type="number" min={0} max={width} required name="x" /></label>
            <label className="cw-field">Y (0–384)<input className="cw-input" type="number" min={0} max={height} required name="y" /></label>
            <button className="cw-button" disabled={draft.length >= maxPoints}>Thêm điểm</button>
          </form>
        </details>
        {tool === "calibration" && <div className="flex gap-2">
          {(["width_m", "depth_m"] as const).map(k => <label key={k} className="cw-field">{k === "width_m" ? "Rộng" : "Sâu"} (m)
            <input className="cw-input" type="number" step=".1" min=".2" max={100} value={geo[k]}
              onChange={e => setGeo({ ...geo, [k]: Number(e.target.value) })} />
          </label>)}
        </div>}
        <p aria-live="polite" className={error && draft.length >= 3 ? "cw-warning" : "cw-muted"}>{draft.length}/{maxPoints} điểm · {error || "Có thể xem thử."}</p>
        <div className="flex flex-wrap gap-2">
          <button className="cw-button" disabled={!draft.length} onClick={() => setDraft(draft.slice(0, -1))}>Lùi một điểm</button>
          {editing && <button className="cw-button" onClick={() => setDraft([])}>Vẽ lại</button>}
          <button className="cw-button" disabled={!drafting} onClick={resetDraft}>Hủy vẽ</button>
          <button className="cw-primary" disabled={!!error || needsName} onClick={finish}>Xem thử</button>
        </div>
      </div>
    </div>
    <div className="space-y-2">
      <h3 className="font-semibold">{dirty ? "Bản xem thử · Chưa lưu" : "Cấu hình đã lưu"}</h3>
      {!geo.restricted.length && <p className="cw-muted">Chưa có vùng cấm.</p>}
      {geo.restricted.map(z => <div key={z.id} className="flex flex-wrap items-center gap-2">
        <span className="break-all mr-auto">{z.name} · {z.enabled ? "Bật" : "Tạm tắt"}</span>
        <button className="cw-button" disabled={drafting} onClick={() => {
          setTool("restricted");
          setEditing(z.id);
          setName(z.name);
          setDraft(z.points.map(pixels));
        }}>Sửa vùng</button>
        <button className="cw-button" disabled={drafting} onClick={() => updateZone(z.id, { enabled: !z.enabled })}>{z.enabled ? "Tạm tắt" : "Bật lại"}</button>
        <button className="cw-button" disabled={drafting} onClick={() => setGeo({ ...geo, restricted: geo.restricted.filter(r => r.id !== z.id) })}>Xóa vùng</button>
      </div>)}
      {geo.polygons.map((_, i) => <button key={i} className="cw-button mr-2" disabled={drafting}
        onClick={() => setGeo({ ...geo, polygons: geo.polygons.filter((_, j) => i !== j) })}>Xóa vùng loại trừ {i + 1}</button>)}
      {!!geo.points.length && <button className="cw-button" disabled={drafting} onClick={() => setGeo({ ...geo, points: [] })}>Xóa hiệu chuẩn</button>}
    </div>
    <div className="flex flex-wrap gap-2 items-center">
      {running && <button className="cw-button" disabled={stopping} onClick={stop}>Dừng camera</button>}
      <button className="cw-primary" disabled={blocked || !dirty} onClick={() => post("/geometry", {
        ...geo, environment: meta.environment, version: meta.version,
      })}>Lưu vùng</button>
      {dirty && <button className="cw-button" onClick={() => { setGeo(geometry); resetDraft(); }}>Bỏ thay đổi</button>}
      {meta.can_restore && <button className="cw-button" disabled={blocked || dirty} onClick={() => {
        if (window.confirm("Phục hồi toàn bộ khu vực và hiệu chuẩn của bản trước?")) void post("/geometry/restore", { version: meta.version, environment: meta.environment });
      }}>Phục hồi bản trước</button>}
      <a className="cw-button" href="/" target="_blank" rel="noopener noreferrer">Mở Giám sát ở tab mới</a>
    </div>
    {!!meta.at && <p className="cw-muted">Đã áp dụng bản {meta.version} · {meta.actor} · {formatVietnamTime(new Date(meta.at * 1000).toISOString())}</p>}
  </div>;
}
