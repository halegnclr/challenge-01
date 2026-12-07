#!/usr/bin/env python3
"""GemVision: test-seti/ üzerinde segmentasyon modelini TIDL ile çalıştırıp sonuc.json yazar.

Test seti biçimi: siniflar.txt, goruntuler/*.jpg|png, maskeler/*.png (255 = yok say).
Süre ölçümü yalnızca model çalışma süresini kapsar (ön işleme ve kayıt hariç).
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image
import onnxruntime as ort

GIRIS = 512  # modelin giriş boyutu (512x512)


def uyari(*a):
    print("UYARI:", *a, file=sys.stderr)


def paketi_hazirla(model_dizini, calisma):
    """model/ içinde .tar.gz varsa açar; .onnx dosyasını ve artifacts klasörünü bulur."""
    arsivler = sorted(glob.glob(os.path.join(model_dizini, "*.tar.gz")) + glob.glob(os.path.join(model_dizini, "*.tgz")))
    kok = model_dizini
    if arsivler:
        kok = os.path.join(calisma, "paket")
        os.makedirs(kok, exist_ok=True)
        print("Paket açılıyor:", arsivler[0])
        subprocess.run(["tar", "xzf", arsivler[0], "-C", kok], check=True)
    art = sorted(d for d in glob.glob(os.path.join(kok, "**", "artifacts"), recursive=True) if os.path.isdir(d))
    tum = sorted(glob.glob(os.path.join(kok, "**", "*.onnx"), recursive=True))
    onnx = [p for p in tum if not os.path.basename(p).startswith("_") and "artifacts" not in p.split(os.sep)] or tum
    if not onnx:
        raise SystemExit("HATA: model paketinde .onnx dosyası bulunamadı")
    if not art:
        raise SystemExit("HATA: model paketinde artifacts klasörü bulunamadı")
    return onnx[0], art[0]


def oturum_ac(model, artifacts, sadece_cpu):
    if sadece_cpu:
        return ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    secenekler = {"artifacts_folder": artifacts, "debug_level": 0}
    if os.environ.get("TIDL_TOOLS_PATH"):  # PC'de öykünme için gerekir; kartta olmayabilir
        secenekler["tidl_tools_path"] = os.environ["TIDL_TOOLS_PATH"]
    return ort.InferenceSession(
        model,
        providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
        provider_options=[secenekler, {}],
    )


def on_isle(yol):
    img = Image.open(yol).convert("RGB").resize((GIRIS, GIRIS), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)[None]


def guvenlik_oku(yol, siniflar):
    """src/guvenlik.json: {"guvenli_siniflar": ["sinif_adi", ...]} -> sınıf numaraları."""
    if not os.path.exists(yol):
        uyari(yol, "yok; güvensiz-güvenli metrikleri hesaplanmayacak")
        return None
    with open(yol, encoding="utf-8") as f:
        adlar = json.load(f)["guvenli_siniflar"]
    bilinmeyen = [a for a in adlar if a not in siniflar]
    if bilinmeyen:
        raise SystemExit("HATA: guvenlik.json'da siniflar.txt'de olmayan sınıf: %s" % bilinmeyen)
    return [siniflar.index(a) for a in adlar]


def miou_ve_iou(k, siniflar):
    iou = {}
    for i, ad in enumerate(siniflar):
        gercek = k[i, :].sum()
        if gercek > 0:  # test setinde bulunmayan sınıf ortalamaya girmez
            tp = k[i, i]
            iou[ad] = float(tp / (gercek + k[:, i].sum() - tp))
    return (float(np.mean(list(iou.values()))) if iou else 0.0), iou


def guvenlik_metrikleri(k, guvenli):
    guvensiz = [i for i in range(k.shape[0]) if i not in guvenli]
    cikti = {}
    if not guvensiz:
        return cikti
    toplam = k[guvensiz, :].sum()
    if toplam > 0:
        cikti["guvensiz_guvenli_saniliyor_orani"] = float(k[np.ix_(guvensiz, guvenli)].sum() / toplam)
    tp = k[np.ix_(guvenli, guvenli)].sum()
    fp = k[np.ix_(guvensiz, guvenli)].sum()
    fn = k[np.ix_(guvenli, guvensiz)].sum()
    if tp + fp + fn > 0:
        cikti["guvenli_alan_iou"] = float(tp / (tp + fp + fn))
    return cikti


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dizini", default="model")
    ap.add_argument("--test-seti", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--guvenlik", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "guvenlik.json"))
    ap.add_argument("--cpu", action="store_true", help="hızlandırıcısız karşılaştırma")
    ap.add_argument("--isinma", type=int, default=3)
    args = ap.parse_args()

    with open(os.path.join(args.test_seti, "siniflar.txt"), encoding="utf-8") as f:
        siniflar = [s.strip() for s in f if s.strip()]
    n = len(siniflar)
    guvenli = guvenlik_oku(args.guvenlik, siniflar)

    resimler = sorted(glob.glob(os.path.join(args.test_seti, "goruntuler", "*.jpg")) +
                      glob.glob(os.path.join(args.test_seti, "goruntuler", "*.png")))
    if not resimler:
        raise SystemExit("HATA: test-seti/goruntuler/ içinde görüntü yok")

    os.makedirs(os.path.join(args.cikti, "tahminler"), exist_ok=True)
    print("Sağlayıcılar:", ort.get_available_providers())

    with tempfile.TemporaryDirectory() as calisma:
        model, artifacts = paketi_hazirla(args.model_dizini, calisma)
        print("Model:", model, "\nArtifacts:", artifacts)
        sess = oturum_ac(model, artifacts, args.cpu)
        giris = sess.get_inputs()[0].name
        kullanilan = sess.get_providers()
        print("Kullanılan sağlayıcılar:", kullanilan)
        if not args.cpu and "TIDLExecutionProvider" not in kullanilan:
            uyari("TIDLExecutionProvider etkin değil; model hızlandırıcıda çalışmıyor olabilir")

        x0 = on_isle(resimler[0])
        for _ in range(args.isinma):
            sess.run(None, {giris: x0})

        sureler, atlanan = [], 0
        k = np.zeros((n, n), dtype=np.int64)
        for yol in resimler:
            ad = os.path.splitext(os.path.basename(yol))[0]
            maske_yolu = os.path.join(args.test_seti, "maskeler", ad + ".png")
            if not os.path.exists(maske_yolu):
                uyari("maske yok, atlandı:", ad)
                atlanan += 1
                continue
            x = on_isle(yol)
            t0 = time.perf_counter()
            cikis = sess.run(None, {giris: x})[0]
            sureler.append((time.perf_counter() - t0) * 1000)

            tahmin = np.squeeze(cikis).astype(np.uint8)
            gt = np.array(Image.open(maske_yolu))
            tahmin = np.array(Image.fromarray(tahmin).resize((gt.shape[1], gt.shape[0]), Image.NEAREST))
            Image.fromarray(tahmin).save(os.path.join(args.cikti, "tahminler", ad + ".png"))

            gecerli = (gt != 255) & (gt < n)
            k += np.bincount(
                gt[gecerli].astype(np.int64) * n + np.clip(tahmin[gecerli], 0, n - 1),
                minlength=n * n).reshape(n, n)

    if not sureler:
        raise SystemExit("HATA: hiçbir görüntü için maske bulunamadı")

    miou, iou = miou_ve_iou(k, siniflar)
    ek = {"iou_" + ad: round(v, 4) for ad, v in iou.items()}
    if guvenli is not None:
        ek.update({a: round(v, 4) for a, v in guvenlik_metrikleri(k, guvenli).items()})

    sonuc = {
        "metrik_adi": "mIoU",
        "metrik_degeri": round(miou, 4),
        "fps": round(1000 / float(np.mean(sureler)), 2),
        "gecikme_ort_ms": round(float(np.mean(sureler)), 2),
        "gecikme_p95_ms": round(float(np.percentile(sureler, 95)), 2),
        "ornek_sayisi": len(sureler),
        "ek_metrikler": ek,
    }
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))
    with open(os.path.join(args.cikti, "sonuc.json"), "w", encoding="utf-8") as f:
        json.dump(sonuc, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
