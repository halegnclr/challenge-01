import os, sys, glob, json, shutil, numpy as np, onnxruntime as ort
from PIL import Image
W, OUT, TOOLS = sys.argv[1], sys.argv[2], sys.argv[3]
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT + "/model"); os.makedirs(OUT + "/artifacts")
for f in ["config.yaml", "param.yaml", "dataset.yaml"]:
    shutil.copy(f"{W}/{f}", OUT)
onnx = OUT + "/model/model_best.onnx"
shutil.copy(f"{W}/model/model_best.onnx", onnx)
proto_src = f"{W}/model/model_best_qparams.prototxt"
shutil.copy(proto_src, OUT + "/model/model_best_qparams.prototxt")
proto = "/tmp/qparams_kopya.prototxt"; shutil.copy(proto_src, proto)
use_proto = os.environ.get("NOPROTO") is None
opt = {
 "platform": "J7", "tidl_tools_path": TOOLS, "artifacts_folder": OUT + "/artifacts",
 "tensor_bits": 8, "import": "yes", "advanced_options:quantization_scale_type": 4,
 "accuracy_level": 1, "debug_level": 0, "inference_mode": 0,
 "advanced_options:high_resolution_optimization": 0, "advanced_options:pre_batchnorm_fold": 1,
 "advanced_options:calibration_frames": 8, "advanced_options:calibration_iterations": 8,
 "advanced_options:activation_clipping": 1, "advanced_options:weight_clipping": 1,
 "advanced_options:bias_calibration": 1, "advanced_options:add_data_convert_ops": 3,
 "ti_internal_nc_flag": 83886080,
}
if use_proto: opt["advanced_options:quant_params_proto_path"] = proto
print("proto:", use_proto, "tools:", TOOLS)
D = os.path.expanduser("~/data/tugraz_coco")
names = [i["file_name"] for i in json.load(open(D + "/annotations/instances_train.json"))["images"]][:8]
sess = ort.InferenceSession(onnx, providers=["TIDLCompilationProvider", "CPUExecutionProvider"], provider_options=[opt, {}])
ad = sess.get_inputs()[0].name
for i, n in enumerate(names):
    p = n if os.path.isabs(n) else os.path.join(D, "images", os.path.basename(n))
    x = np.asarray(Image.open(p).convert("RGB").resize((512, 512), Image.BILINEAR), dtype=np.uint8).transpose(2, 0, 1)[None]
    sess.run(None, {ad: x}); print("kalib", i + 1)
del sess
print(sorted(os.listdir(OUT + "/artifacts")))
