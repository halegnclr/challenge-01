"""
Kartta (T3 Gemstone O1) ilk deneme: ModelMaker'ın derlediği paketi TIDL ile çalıştırır.

Ne yapar?
  1) Paket klasöründeki model (.onnx) ve TIDL artifacts klasörünü bulur.
  2) ONNX Runtime oturumunu TIDLExecutionProvider ile açar (hızlandırıcı).
  3) Verilen klasördeki görüntüleri 512x512'ye küçültüp (cv2, RGB; param.yaml ile aynı) modele verir.
  4) Her görüntü için süreyi ölçer, çıkan maskeyi PNG olarak kaydeder.
  5) Maske klasörü verilirse mIoU hesaplar (255 = yok say).

Not: test-seti/ üzerinde resmi ölçüm degerlendir.py (degerlendir.sh) ile yapılır; bu betik
kartta hızlı deneme ve --cpu karşılaştırması içindir.

Kullanım (kartta, root olarak):
  sudo su
  source /opt/t3-edgeai-env
  python3 kartta_dene.py --paket <açılmış paket klasörü> --goruntuler <jpg klasörü> \
                         --cikti cikti/ [--maskeler <png klasörü>] [--cpu]

  --cpu: Karşılaştırma için modeli hızlandırıcı olmadan, sadece CPU'da çalıştırır.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from degerlendir import on_isle as on_isle_kare, goruntu_oku, maske_buyut, maske_oku, maske_kaydet  # noqa: E402

GIRIS = 512          # modelin giriş boyutu (param.yaml: 512x512)
SINIF_SAYISI = 6


def paketi_bul(paket):
    """Paket içinde .onnx dosyasını ve artifacts klasörünü arar."""
    onnx = sorted(glob.glob(os.path.join(paket, "**", "*.onnx"), recursive=True))
    onnx = [p for p in onnx if not os.path.basename(p).startswith("_")] or onnx
    art = [d for d in glob.glob(os.path.join(paket, "**", "artifacts"), recursive=True) if os.path.isdir(d)]
    assert onnx, "Pakette .onnx bulunamadı"
    assert art, "Pakette artifacts klasörü bulunamadı"
    return onnx[0], art[0]


def oturum_ac(model, artifacts, sadece_cpu):
    if sadece_cpu:
        return ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    secenekler = {"artifacts_folder": artifacts, "debug_level": 0}
    # PC'de TIDL öykünmesi (emülasyon) için araç yolu gerekir; kartta bu değişken yoksa eklenmez
    if os.environ.get("TIDL_TOOLS_PATH"):
        secenekler["tidl_tools_path"] = os.environ["TIDL_TOOLS_PATH"]
    return ort.InferenceSession(
        model,
        providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
        provider_options=[secenekler, {}],
    )


def on_isle(yol):
    """Görüntü -> ((1, 3, 512, 512) uint8, (genişlik, yükseklik)).

    Ön işleme degerlendir.py / canli.py ile ortaktır (param.yaml: cv2, INTER_LINEAR, RGB).
    """
    kare = goruntu_oku(yol)
    return on_isle_kare(kare), (kare.shape[1], kare.shape[0])


def miou_hesapla(karisiklik):
    iou = {}
    for k in range(SINIF_SAYISI):
        tp = karisiklik[k, k]
        payda = karisiklik[k, :].sum() + karisiklik[:, k].sum() - tp
        if karisiklik[k, :].sum() > 0:            # test setinde bulunmayan sınıf ortalamaya girmez
            iou[k] = tp / payda if payda else 0.0
    return (float(np.mean(list(iou.values()))) if iou else float("nan")), iou


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paket", required=True)
    ap.add_argument("--goruntuler", required=True)
    ap.add_argument("--cikti", default="cikti")
    ap.add_argument("--maskeler", default=None)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--isinma", type=int, default=3, help="ölçüme katılmayan ilk çalıştırma sayısı")
    args = ap.parse_args()

    print("Sağlayıcılar:", ort.get_available_providers())
    model, artifacts = paketi_bul(args.paket)
    print("Model:", model, "\nArtifacts:", artifacts)
    sess = oturum_ac(model, artifacts, args.cpu)
    giris_adi = sess.get_inputs()[0].name
    print("Kullanılan sağlayıcılar:", sess.get_providers())

    os.makedirs(args.cikti, exist_ok=True)
    yollar = sorted(glob.glob(os.path.join(args.goruntuler, "*.jpg")) + glob.glob(os.path.join(args.goruntuler, "*.png")))
    assert yollar, "Görüntü bulunamadı"

    # Isınma: ilk çalıştırmalar (bellek ayırma vb.) yavaş olur, ölçüme katmıyoruz
    x0, _ = on_isle(yollar[0])
    for _ in range(args.isinma):
        sess.run(None, {giris_adi: x0})

    sureler, karisiklik = [], np.zeros((SINIF_SAYISI, SINIF_SAYISI), dtype=np.int64)
    degerler = set()
    for yol in yollar:
        x, boyut = on_isle(yol)
        t0 = time.perf_counter()
        cikis = sess.run(None, {giris_adi: x})[0]
        sureler.append((time.perf_counter() - t0) * 1000)

        maske = np.squeeze(cikis).astype(np.uint8)              # (128, 128) sınıf numaraları (son Resize modelden çıkarıldı)
        degerler.update(np.unique(maske).tolist())
        maske_tam = maske_buyut(maske, boyut[0], boyut[1])
        ad = os.path.splitext(os.path.basename(yol))[0]
        maske_kaydet(maske_tam, os.path.join(args.cikti, ad + ".png"))

        if args.maskeler:
            gt = maske_oku(os.path.join(args.maskeler, ad + ".png"))
            gecerli = gt != 255
            karisiklik += np.bincount(
                gt[gecerli].astype(np.int64) * SINIF_SAYISI + np.clip(maske_tam[gecerli], 0, SINIF_SAYISI - 1),
                minlength=SINIF_SAYISI ** 2).reshape(SINIF_SAYISI, SINIF_SAYISI)

    sonuc = {
        "saglayici": sess.get_providers()[0],
        "goruntu_sayisi": len(yollar),
        "model_gecikme_ms_ortalama": round(float(np.mean(sureler)), 2),
        "model_gecikme_ms_medyan": round(float(np.median(sureler)), 2),
        "model_fps": round(1000 / float(np.median(sureler)), 1),
        "cikti_degerleri": sorted(degerler),
    }
    if args.maskeler:
        miou, iou = miou_hesapla(karisiklik)
        sonuc["mIoU"] = round(miou * 100, 2)
        sonuc["sinif_IoU"] = {str(k): round(v * 100, 2) for k, v in iou.items()}
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))
    with open(os.path.join(args.cikti, "sonuc.json"), "w") as f:
        json.dump(sonuc, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
