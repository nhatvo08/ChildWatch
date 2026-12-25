"""Offline export. TensorRT engines must be built on the destination Orin."""
import argparse
import json
import shutil
import numpy as np
import onnx
import onnxruntime as ort
import torch

from src.ops.lab import MODELS,DATA
from src.ops.compatibility import check_contract
from src.ingest.rwf import ROOT
from src.ops.assets import validate,PRETRAINED
from src.temporal.dataset import CORPUS
from src.ingest.manifest import SAMPLE,sha
from src.temporal.train import load_model,REPORT,BEST,V2,V2_REPORT
from src.perception.pose import Pose,read_video

OUT = MODELS/"onnx"
CANDIDATE_OUT = OUT/"rwf-air-v2"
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
    with np.load(CORPUS,allow_pickle=False) as data:
        x = data["x"][data["split"]=="test"][:3]
    return torch.from_numpy(images).permute(0,3,1,2).contiguous().float()/255,torch.from_numpy(x)


def export(model,x,file,name,out):
    model(x[:1])
    torch.onnx.export(model,x[:1],str(out/file),opset_version=17,dynamo=False,
                      input_names=[name],output_names=["output0"],
                      dynamic_axes={name:{0:"batch"},"output0":{0:"batch"}})
    if file==POSE:
        from onnxsim import simplify
        simple,ok = simplify(onnx.load(out/file))
        if not ok:
            raise ValueError("Không rút gọn được đồ thị Pose")
        onnx.save(simple,out/file)


def session(file,out):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    return ort.InferenceSession(str(out/file),options,providers=["CPUExecutionProvider"])


@torch.no_grad()
def check(out=OUT,weights=BEST):
    check_contract()
    for file in (POSE,DYAD,YUNET):
        onnx.checker.check_model(str(out/file))
    frames,x = inputs()
    results = {}
    for file,model,arg in [(DYAD,load_model(weights,device='cpu'),x),(POSE,pose_model(),frames)]:
        graph = onnx.load(out/file)
        if not any(o.version==17 and not o.domain for o in graph.opset_import):
            raise ValueError("Cần opset 17")
        rt = session(file,out)
        input_, = rt.get_inputs()
        output, = rt.get_outputs()
        expected = "images" if file==POSE else "skeleton"
        if (input_.name!=expected or output.name!="output0" or input_.type!="tensor(float)"
                or input_.shape[1:]!=list(arg.shape[1:]) or isinstance(input_.shape[0],int)):
            raise ValueError("Sai kích thước đầu vào")
        for n in (1,2,3):
            ref = model(arg[:n]).numpy()
            actual = rt.run(None,{input_.name:arg[:n].numpy()})[0]
            if ref.shape!=actual.shape or not np.isfinite(actual).all():
                raise ValueError(file)
            if file==POSE:
                # N,56,5292 = xywh, one confidence, 17 triples, before NMS.
                if ref.shape!=(n,56,5292):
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
                if ref.shape!=(n,2):
                    raise ValueError("Sai đầu ra Dyad")
                diff = np.abs(actual-ref)
            results[f"{file} batch={n}"] = float(diff.max())
    validate(out/YUNET)
    return results


@torch.no_grad()
def build(candidate=False):
    check_contract()
    out,weights,path = (CANDIDATE_OUT,V2,V2_REPORT) if candidate else (OUT,BEST,REPORT)
    report = json.loads(path.read_text("utf8"))
    comparison = None
    if candidate:
        comparison = json.loads((ROOT/"comparison.json").read_text("utf8"))
        if (report["corpus"]!=sha(CORPUS) or report["model"]!=sha(weights)
                or comparison["model_sha"]!={"baseline":sha(BEST),"candidate":sha(V2)}
                or comparison["manifest"]!=sha(DATA/"manifest.csv")
                or json.loads(CORPUS.with_suffix(".json").read_text("utf8"))["manifest"]!=comparison["manifest"]):
            raise ValueError("Cần đo lại sau khi thay đổi dữ liệu hoặc mô hình")
    out.mkdir(exist_ok=True,parents=True)
    (MODELS/"trt").mkdir(exist_ok=True)
    frames,x = inputs()
    export(load_model(weights,device="cpu"),x,DYAD,"skeleton",out)
    export(pose_model(),frames,POSE,"images",out)
    shutil.copyfile(validate(PRETRAINED/YUNET),out/YUNET)
    diffs = check(out,weights)
    print(diffs)
    if not max(diffs.values())<1e-4:
        raise ValueError("Sai số ONNX vượt ngưỡng")
    hashes = {f:sha(out/f) for f in (POSE,DYAD,YUNET)}
    manifest = dict(sha256=hashes,max_abs_diff=diffs,pose_units="normalized xywh and keypoints, all anchors",
                    report=report,comparison=comparison,release=False,weights=weights.name,
                    opset_pose_dyad=17,pose_simplifier="onnxsim",batches_checked=[1,2,3])
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    shutil.copyfile(MODELS.parent/"MODEL_CARD.md",out/"MODEL_CARD.md")
    shutil.copyfile(MODELS.parent/"DATA_SOURCES.md",out/"DATA_SOURCES.md")
    sums = "".join(f"{digest}  {f}\n" for f,digest in hashes.items())
    (out/"SHA256SUMS").write_text(sums,encoding="ascii",newline="\n")
    print("Verified",out,list(hashes))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate",action="store_true")
    build(parser.parse_args().candidate)
