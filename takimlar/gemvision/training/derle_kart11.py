#!/usr/bin/env python3
"""
Eğitilen modeli kartın SDK'sına (t3-gem-o1-edgeai 11.0) uygun TIDL araçlarıyla 8-bit derler.

Neden gerekli? ModelMaker'ın indirdiği TIDL araçları (11_00_08_00) kartın C7x yazılımının
kabul etmediği bir ağ sürümü yazar (kart "Node kernel init failed" verir). Bu betik aynı modeli,
ModelMaker'ın çıkardığı nicemleme parametreleriyle (qparams.prototxt, böylece kalibrasyon aynı
kalır) 11_00_06_00 araçlarıyla yeniden derler. model/ klasöründeki paket bununla üretildi.

Gerekenler (bilgisayarda, WSL2 Ubuntu 22.04):
  - onnxruntime-tidl (ModelMaker kurulumuyla gelen sürüm) ve numpy, Pillow
  - AM67A için TIDL araçları 11_00_06_00 (tidl_tools klasörü)
  - ModelMaker derleme çalışma klasörü: <run>/compilation/work/ss-8710
    (içinde config.yaml, param.yaml, dataset.yaml, model/model_best.onnx,
     model/model_best_qparams.prototxt bulunur)
  - Kalibrasyon görüntüleri: donustur_tugraz.py çıktısı (images/ ve annotations/instances_train.json)

Kullanım:
  export TIDL_TOOLS_PATH=<tidl_tools yolu>  LD_LIBRARY_PATH=<tidl_tools yolu>
  python3 derle_kart11.py <çalışma klasörü> <çıkış klasörü> <tidl_tools yolu> [--veri ~/data/tugraz_coco]

Çıkış klasörü = model/ yapısı (model/, artifacts/, param.yaml). Doğrulama:
artifacts/subgraph_0_tidl_net.bin dosyasının ilk 4 baytı "29 04 25 20" olmalı
(kartın beklediği ağ sürümü 0x20250429):  xxd -l4 <çıkış>/artifacts/subgraph_0_tidl_net.bin

NOPROTO=1 ortam değişkeniyle qparams kullanılmaz, kalibrasyon baştan yapılır (önerilmez:
denemede doğruluk çok düştü).
"""
import argparse
import json
import os
import shutil

import numpy as np
import onnxruntime as ort
from PIL import Image

ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
ap.add_argument("calisma", help="ModelMaker compilation/work/ss-8710 klasörü")
ap.add_argument("cikis", help="oluşturulacak paket klasörü (varsa silinir)")
ap.add_argument("araclar", help="TIDL araçları (11_00_06_00 tidl_tools)")
ap.add_argument("--veri", default=os.path.expanduser("~/data/tugraz_coco"),
                help="donustur_tugraz.py çıktısı (kalibrasyon görüntüleri için)")
ap.add_argument("--kalibrasyon", type=int, default=8, help="kalibrasyon görüntü sayısı")
args = ap.parse_args()
W, OUT, TOOLS, D = args.calisma, args.cikis, args.araclar, args.veri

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
# ModelMaker'ın derleme ayarlarıyla aynı (param.yaml -> runtime_options)
opt = {
 "platform": "J7", "tidl_tools_path": TOOLS, "artifacts_folder": OUT + "/artifacts",
 "tensor_bits": 8, "import": "yes", "advanced_options:quantization_scale_type": 4,
 "accuracy_level": 1, "debug_level": 0, "inference_mode": 0,
 "advanced_options:high_resolution_optimization": 0, "advanced_options:pre_batchnorm_fold": 1,
 "advanced_options:calibration_frames": args.kalibrasyon, "advanced_options:calibration_iterations": 8,
 "advanced_options:activation_clipping": 1, "advanced_options:weight_clipping": 1,
 "advanced_options:bias_calibration": 1, "advanced_options:add_data_convert_ops": 3,
 "ti_internal_nc_flag": 83886080,
}
if use_proto: opt["advanced_options:quant_params_proto_path"] = proto
print("proto:", use_proto, "tools:", TOOLS)
names = [i["file_name"] for i in json.load(open(D + "/annotations/instances_train.json"))["images"]][:args.kalibrasyon]
sess = ort.InferenceSession(onnx, providers=["TIDLCompilationProvider", "CPUExecutionProvider"], provider_options=[opt, {}])
ad = sess.get_inputs()[0].name
for i, n in enumerate(names):
    p = n if os.path.isabs(n) else os.path.join(D, "images", os.path.basename(n))
    x = np.asarray(Image.open(p).convert("RGB").resize((512, 512), Image.BILINEAR), dtype=np.uint8).transpose(2, 0, 1)[None]
    sess.run(None, {ad: x}); print("kalib", i + 1)
del sess
print(sorted(os.listdir(OUT + "/artifacts")))
