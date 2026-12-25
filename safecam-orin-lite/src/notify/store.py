"""Windows per-user DPAPI. Only encrypted payloads enter the local SQLite queue."""
from base64 import b64encode
from contextlib import closing,contextmanager
import ctypes as ct
from datetime import date
import hashlib
import json
import sqlite3
from threading import Lock
import time

import numpy as np

from src.ops.audit import AuditLog
from src.ops.lab import RUN,config

HEX = set("0123456789abcdef")


def _valid_key(key):
    return isinstance(key,str) and len(key)==64 and all(c in HEX for c in key)


class Blob(ct.Structure):
    _fields_ = [("size",ct.c_uint32),("data",ct.c_void_p)]


def protect(data,decrypt=False):
    buf = ct.create_string_buffer(data)
    src = Blob(len(data),ct.addressof(buf))
    dst = Blob()
    crypto = ct.WinDLL("crypt32",use_last_error=True)
    fn = crypto.CryptUnprotectData if decrypt else crypto.CryptProtectData
    if not fn(ct.byref(src),None,None,None,None,1,ct.byref(dst)):
        raise ct.WinError(ct.get_last_error())
    try:
        return ct.string_at(dst.data,dst.size)
    finally:
        ct.windll.kernel32.LocalFree(ct.c_void_p(dst.data))


def encode(row):
    return protect(json.dumps(row,allow_nan=False).encode())


def decode(payload):
    return json.loads(protect(payload,True))


def _copy_row(row):
    out = dict(row)
    for k in ("pair","scores","images"):
        if k in out and isinstance(out[k],list):
            out[k] = list(out[k])
    return out


class Vault:
    def __init__(self,root=None):
        self.root = root or RUN/"private"
        self.root.mkdir(exist_ok=True,parents=True)
        self.file = self.root/"queue.db"
        self.clips_dir = self.root/"clips"
        self.ttl = config()["retention_days"]*86400
        self.audit = AuditLog(self.root)
        self._cache = {}
        self._cache_lock = Lock()
        with self.transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS cases (id TEXT PRIMARY KEY,expires REAL,payload BLOB)")
        self.purge()

    def _decode_cached(self,key,payload):
        with self._cache_lock:
            cached = self._cache.get(key)
            if cached is not None and cached[0]==payload:
                return _copy_row(cached[1])
        row = decode(payload)
        with self._cache_lock:
            self._cache[key] = (payload,row)
        return _copy_row(row)

    @contextmanager
    def transaction(self):
        with closing(sqlite3.connect(self.file)) as db, db:
            db.execute("PRAGMA secure_delete=ON")
            db.execute("BEGIN IMMEDIATE")
            yield db

    def purge(self,now=None):
        cutoff = time.time() if now is None else now
        with self.transaction() as db:
            expired = [k for k, in db.execute("SELECT id FROM cases WHERE expires<=?",(cutoff,))]
            if expired:
                db.execute("DELETE FROM cases WHERE expires<=?",(cutoff,))
                with self._cache_lock:
                    for k in expired:
                        self._cache.pop(k,None)
                for k in expired:
                    self._remove_clip(k)
                self.clear_candidates()
            live = {k for k, in db.execute("SELECT id FROM cases")}
        if self.clips_dir.is_dir():
            for path in self.clips_dir.glob("*.clip"):
                if path.stem not in live:
                    path.unlink(missing_ok=True)
        if expired:
            self.audit.record("case.purge",detail={"count":len(expired)})

    def _clip_path(self,key):
        if not _valid_key(key):
            raise ValueError("Mã tình huống không hợp lệ")
        return self.clips_dir/f"{key}.clip"

    def _remove_clip(self,key):
        if _valid_key(key):
            (self.clips_dir/f"{key}.clip").unlink(missing_ok=True)

    def has_clip(self,key):
        return _valid_key(key) and (self.clips_dir/f"{key}.clip").is_file()

    def save_clip(self,key,clip_data):
        if not isinstance(clip_data,dict):
            raise ValueError("Dữ liệu đoạn video không hợp lệ")
        frames = clip_data.get("frames")
        fps = clip_data.get("fps")
        if (not isinstance(fps,(int,float)) or not 1<=fps<=30
                or not isinstance(frames,list) or not 1<=len(frames)<=60):
            raise ValueError("Đoạn video không đạt chuẩn lưu trữ")
        self.read(key)
        blob = encode({"fps":float(fps),"frames":frames})
        if len(blob)>1_800_000:
            raise ValueError("Đoạn video vượt giới hạn dung lượng")
        self.clips_dir.mkdir(exist_ok=True,parents=True)
        target = self._clip_path(key)
        tmp = target.with_suffix(".tmp")
        try:
            tmp.write_bytes(blob)
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
        self.audit.record("clip.saved",key,{"frames":len(frames),"fps":float(fps)})
        return target

    def read_clip(self,key):
        self.read(key)
        path = self._clip_path(key)
        if not path.is_file():
            return None
        return decode(path.read_bytes())

    def clear_candidates(self):
        for path in self.root.glob("candidate-*.sealed"):
            path.unlink(missing_ok=True)

    def rows(self):
        self.purge()
        with self.transaction() as db:
            items = db.execute("SELECT id,payload FROM cases ORDER BY expires DESC").fetchall()
        live = {k for k,_ in items}
        with self._cache_lock:
            for k in list(self._cache):
                if k not in live:
                    self._cache.pop(k,None)
        return [self._decode_cached(k,p) for k,p in items]

    def add(self,source,event,images,*,resolve=False):
        if event.stage not in ("RED_CONFIRMED","YELLOW_LOG","MANUAL","FALL_REVIEW"):
            return None
        fall = event.stage=="FALL_REVIEW"
        if (event.channel=="F")!=fall or (fall and len(event.key)!=1):
            raise ValueError("Kênh té ngã chỉ theo dõi một người")
        if len(images)!=3 or sum(map(len,images))>105000:
            raise ValueError("Cần ba ảnh đã che mặt")
        now = time.time()
        key = hashlib.sha256(f"{source}-{event.key}-{event.start:.2f}".encode()).hexdigest()
        row = dict(id=key,source=source,created=now,expires=now+self.ttl,start=event.start,
                   pair=list(event.key),missing_pair=event.missing_pair,kind=event.stage,channel=event.channel,scores=event.scores,
                   images=[b64encode(x).decode() for x in images],features=None,ack=None,
                   decision=None,when=None,note="")
        if not fall and event.features is not None:
            row["features"] = b64encode(np.asarray(event.features,"<f4").tobytes()).decode()
        with self.transaction() as db:
            items = db.execute("SELECT id,payload FROM cases WHERE expires>?",(now,)).fetchall()
            records = [self._decode_cached(k,p) for k,p in items]
            matching = [r for r in records if r["source"]==source and r["pair"]==row["pair"]
                        and abs(r["start"]-event.start)<2.5]
            if matching:
                closest = min(matching,key=lambda r:abs(r["start"]-event.start))
                return closest["id"] if resolve else None
            if event.stage=="YELLOW_LOG" and sum(
                    r["kind"]=="YELLOW_LOG" and date.fromtimestamp(r["created"])==date.today()
                    for r in records)>=15:
                return None
            blob = encode(row)
            db.execute("INSERT INTO cases VALUES (?,?,?)",(key,row["expires"],blob))
            with self._cache_lock:
                self._cache[key] = (blob,_copy_row(row))
        self.audit.record("case.created",key,{"kind":event.stage,"channel":event.channel})
        return key

    def _read(self,db,key):
        value = db.execute("SELECT payload FROM cases WHERE id=? AND expires>?",(key,time.time())).fetchone()
        if not value:
            with self._cache_lock:
                self._cache.pop(key,None)
            raise ValueError("Mục đã hết hạn")
        return self._decode_cached(key,value[0])

    def read(self,key):
        with self.transaction() as db:
            return self._read(db,key)

    def change(self,key,update):
        with self.transaction() as db:
            row = self._read(db,key)
            update(row)
            blob = encode(row)
            db.execute("UPDATE cases SET payload=? WHERE id=?",(blob,key))
            with self._cache_lock:
                self._cache[key] = (blob,_copy_row(row))

    def ack(self,key):
        self.change(key,lambda r:r.update(ack=r["ack"] or time.time()))
        self.audit.record("case.ack",key)

    def decide(self,key,decision,note):
        def apply(row):
            choices = ("fall_yes","fall_no","unsure") if row["channel"]=="F" else ("yes","no","unsure")
            if row["decision"] is not None or decision not in choices:
                raise ValueError("Kết quả không hợp lệ hoặc đã xác minh")
            row.update(decision=decision,when=time.time(),note=note.strip()[:400])
        self.change(key,apply)
        self.audit.record("case.decide",key,{"decision":decision})
