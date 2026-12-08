#!/usr/bin/env python3
"""
Modelin son Resize katmanını (/decoders.0/upsample2/Resize, 128x128 -> 512x512) çıkarır.

Neden? Kartta iki Resize katmanı birlikte C7x'te çalışınca mIoU PC'ye göre ~3 puan düşüyordu
(kart 78.8, PC 82). Son Resize'ı çıkarıp ArgMax'ı 128x128'de almak bu farkı kapattı ve hızlandırdı:
kartta val82 mIoU 0.829, 38 FPS (2026-12-08). Maske 128x128 çıkar; degerlendir.py ve
src/ kodları onu görüntü boyutuna en yakın komşu ile büyütür.

Kullanım:
  python3 son_resize_cikar.py <giriş.onnx> <çıkış.onnx>
Ardından: NOPROTO=1 python3 derle_kart11.py ... (bkz. derle_kart11.py)
"""
import sys

import onnx

AD = "/decoders.0/upsample2/Resize"
giris, cikis = sys.argv[1], sys.argv[2]
m = onnx.load(giris); g = m.graph
up = [n for n in g.node if n.name == AD]
if not up:
    sys.exit(f"{AD} bulunamadı (model zaten değiştirilmiş olabilir)")
up = up[0]
kaynak, hedef = up.input[0], up.output[0]
for n in g.node:
    for i, x in enumerate(n.input):
        if x == hedef:
            n.input[i] = kaynak; print("bağlandı:", n.op_type, n.name)
g.node.remove(up)
for o in g.output:
    d = o.type.tensor_type.shape.dim
    d[2].dim_value = 128; d[3].dim_value = 128
del g.value_info[:]
# şekiller bilinmezse TIDL hiçbir katmanı C7x'e almaz; bu yüzden yeniden çıkarım şart
m = onnx.shape_inference.infer_shapes(m)
onnx.checker.check_model(m)
onnx.save(m, cikis)
print("kaydedildi:", cikis, [(o.name, [x.dim_value for x in o.type.tensor_type.shape.dim]) for o in m.graph.output])
