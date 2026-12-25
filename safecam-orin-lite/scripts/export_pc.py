"""Offline export. TensorRT engines must be built on the destination Orin."""
import hashlib
import json
import shutil
import numpy as np
import onnx
import onnxruntime as ort
import torch

from src.ops.lab import MODELS
from src.ops.assets import validate,PRETRAINED
from src.temporal.dataset import CORPUS
from src.ingest.manifest import SAMPLE
from src.temporal.train import load_model,REPORT
from src.perception.pose import Pose,read_video

OUT = MODELS/"onnx"
POSE = "pose_672x384.onnx"
DYAD = "dyadgcn_lite.onnx"
YUNET = "yunet_mit.onnx"


def pose_model():
    model = Pose().model.model.float().eval()
    model.fuse(verbose=False)
    head = model.model[-1]
    head.export,head.format,head.dynamic = True,"onnx",False
    return model


def inputs():
    video = read_video(SAMPLE)
    images = np.stack([next(video)[1][:,:,::-1] for _ in range(3)])
    with np.load(CORPUS) as data:
        x = data["x"][data["split"]=="test"][:3]
    return torch.from_numpy(images).permute(0,3,1,2).contiguous().float()/255,torch.from_numpy(x)


def export(model,x,file,name):
    model(x[:1])
    torch.onnx.export(model,x[:1],str(OUT/file),opset_version=17,dynamo=False,
                      input_names=[name],output_names=["output0"],
                      dynamic_axes={name:{0:"batch"},"output0":{0:"batch"}})
    if file==POSE:
        from onnxslim import slim
        onnx.save(slim(onnx.load(OUT/file)),OUT/file)


def session(file):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    return ort.InferenceSession(str(OUT/file),options,providers=["CPUExecutionProvider"])


@torch.no_grad()
def check():
    for file in (POSE,DYAD,YUNET):
        onnx.checker.check_model(str(OUT/file))
    frames,x = inputs()
    results = {}
    for file,model,arg in [(DYAD,load_model().cpu(),x),(POSE,pose_model(),frames)]:
        rt = session(file)
        input_ = rt.get_inputs()[0]
        if input_.shape[1:]!=list(arg.shape[1:]) or isinstance(input_.shape[0],int):
            raise ValueError("Sai kích thước đầu vào")
        for n in (1,2,3):
            ref = model(arg[:n]).numpy()
            actual = rt.run(None,{input_.name:arg[:n].numpy()})[0]
            if ref.shape!=actual.shape or not np.isfinite(actual).all():
                raise ValueError(file)
            if file==POSE:
                # N,56,5292 = xywh, one confidence, 17 triples, before NMS.
                if ref.shape[1]!=56:
                    raise ValueError("Sai định dạng Pose")
                actual,ref = actual.transpose(0,2,1),ref.transpose(0,2,1)
                if not np.array_equal(actual[...,4]>=.1,ref[...,4]>=.1):
                    raise ValueError("ONNX thay đổi số người")
                keep = ref[...,4]>=.1
                diff = np.abs(actual-ref).reshape(-1,56)
                if not keep.any():
                    raise ValueError("Không phát hiện người")
                diff[:,:4] /= [672,384,672,384]
                diff[:,5::3] /= 672
                diff[:,6::3] /= 384
            else:
                diff = np.abs(actual-ref)
            results[f"{file} batch={n}"] = float(diff.max())
    validate(OUT/YUNET)
    return results


@torch.no_grad()
def build():
    OUT.mkdir(exist_ok=True,parents=True)
    (MODELS/"trt").mkdir(exist_ok=True)
    frames,x = inputs()
    export(load_model().cpu(),x,DYAD,"skeleton")
    export(pose_model(),frames,POSE,"images")
    shutil.copyfile(validate(PRETRAINED/YUNET),OUT/YUNET)
    diffs = check()
    print(diffs)
    if not max(diffs.values())<1e-4:
        raise ValueError("Sai số ONNX vượt ngưỡng")
    hashes = {f:hashlib.sha256((OUT/f).read_bytes()).hexdigest() for f in (POSE,DYAD,YUNET)}
    manifest = dict(sha256=hashes,max_abs_diff=diffs,pose_units="normalized xywh and keypoints, all anchors",
                    report=json.loads(REPORT.read_text()),release=False)
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2))
    (OUT/"SHA256SUMS").write_text("".join(f"{digest}  {f}\n" for f,digest in hashes.items()))
    shutil.copyfile(MODELS.parent/"MODEL_CARD.md",OUT/"MODEL_CARD.md")
    print("Verified",list(hashes))


if __name__=="__main__":
    build()
