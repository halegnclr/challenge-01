# model/

Kartta çalışan derlenmiş model (TIDL 11_00_06_00, 8-bit, 512×512).

- `model/model_best.onnx`: Eğitilen DeepLabV3+ MobileNetV2 modeli.
- `model/model_best_qparams.prototxt`: Nicemleme (quantization) parametreleri.
- `artifacts/`: TIDL hızlandırıcısı için derlenmiş dosyalar.
- `param.yaml`: Ön işleme ve çalışma ayarları.
