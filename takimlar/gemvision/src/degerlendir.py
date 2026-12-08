#!/usr/bin/env python3
"""GemVision: test-seti/ üzerinde segmentasyon modelini TIDL ile çalıştırıp sonuc.json yazar.

Test seti biçimi: siniflar.txt, goruntuler/*.jpg|png, maskeler/*.png (255 = yok say).
Süre ölçümü yalnızca model çalışma süresini kapsar (ön işleme ve kayıt hariç); uçtan uca
FPS için canli.py'nin ozet.json'una bakın.

Ön işleme model/param.yaml ile aynıdır (cv2, INTER_LINEAR, 512x512, RGB, uint8 NCHW) ve canli.py
de aynı on_isle() işlevini kullanır.

İniş noktası: her tahmin maskesinde inis_noktasi.py ile nokta seçilir ve gerçek maskeyle
denetlenir (ek_metrikler: inis_*). Seçilen noktanın çevresindeki en küçük güvenli dairede
(kısa kenarın %6'sı) gerçekte güvensiz piksel varsa nokta "hatalı" sayılır.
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
import onnxruntime as ort

# Asıl yol OpenCV'dir (referans kartta hazır gelir). Pillow referans kartta kurulu gelmediği için
# isteğe bağlıdır: yalnızca cv2 yoksa ya da maske paletli PNG ise kullanılır.
try:
    import cv2
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from inis_noktasi import inis_noktasi_sec
except ImportError:
    cv2 = None
try:
    from PIL import Image
except ImportError:
    Image = None
if cv2 is None and Image is None:
    raise SystemExit("HATA: OpenCV (cv2) ya da Pillow gerekli; ikisi de bulunamadı")

# Maske büyütme: INTER_NEAREST_EXACT, Pillow'un NEAREST'i ile piksel piksel aynı sonucu verir
# (düz INTER_NEAREST yarım piksel kayar).
_EN_YAKIN = getattr(cv2, "INTER_NEAREST_EXACT", None) if cv2 is not None else None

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


def on_isle(kare_bgr):
    """BGR görüntü (cv2.imread / kamera karesi) -> (1, 3, 512, 512) uint8, RGB.

    model/param.yaml ile aynı: backend cv2, interpolation 1 (INTER_LINEAR), en-boy oranı korunmadan
    512x512, reverse_channels false (RGB). Normalizasyon modelin içinde (derlemede eklendi).
    Önce küçültüp sonra renk çeviriyoruz: aynı sonuç, daha az iş.
    """
    if cv2 is None:   # yedek yol: PIL (biraz farklı yeniden boyutlandırma)
        x = np.asarray(Image.fromarray(kare_bgr[..., ::-1]).resize((GIRIS, GIRIS), Image.BILINEAR))
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])
    x = cv2.resize(kare_bgr, (GIRIS, GIRIS), interpolation=cv2.INTER_LINEAR)
    x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def maske_buyut(maske, genislik, yukseklik):
    """(h, w) sınıf maskesi -> (yukseklik, genislik), en yakın komşu."""
    if _EN_YAKIN is not None:
        return cv2.resize(maske, (genislik, yukseklik), interpolation=_EN_YAKIN)
    if Image is not None:
        return np.array(Image.fromarray(maske).resize((genislik, yukseklik), Image.NEAREST))
    return cv2.resize(maske, (genislik, yukseklik), interpolation=cv2.INTER_NEAREST)


def maske_oku(yol):
    """Tek kanallı 8-bit PNG maske -> (H, W) uint8 sınıf numaraları."""
    if cv2 is not None:
        m = cv2.imread(yol, cv2.IMREAD_UNCHANGED)
        if m is not None and m.ndim == 2:
            return m
    if Image is not None:   # paletli PNG gibi durumlar: Pillow indeksleri olduğu gibi verir
        return np.array(Image.open(yol))
    raise SystemExit("HATA: maske tek kanallı 8-bit PNG değil ya da okunamadı: " + yol)


def maske_kaydet(maske, yol):
    if cv2 is not None:
        cv2.imwrite(yol, maske)
    else:
        Image.fromarray(maske).save(yol)


def goruntu_oku(yol):
    """Görüntü -> BGR uint8 (H, W, 3)."""
    if cv2 is None:
        return np.asarray(Image.open(yol).convert("RGB"))[..., ::-1].copy()
    kare = cv2.imread(yol, cv2.IMREAD_COLOR)
    if kare is None:
        raise SystemExit("HATA: görüntü okunamadı: " + yol)
    return kare


def inis_denetle(tahmin, gt, guvenli, min_yaricap_orani=0.06):
    """Tahmin maskesinde iniş noktası seçer, gerçek maskeyle denetler.

    Dönüş: (nokta bulundu mu, daire içindeki gerçek güvensiz piksel oranı ya da None, süre ms)
    """
    t0 = time.perf_counter()
    sonuc = inis_noktasi_sec(tahmin, min_yaricap_orani=min_yaricap_orani)
    sure = (time.perf_counter() - t0) * 1000
    if sonuc is None:
        return False, None, sure
    r = min_yaricap_orani * min(gt.shape)
    yy, xx = np.ogrid[:gt.shape[0], :gt.shape[1]]
    daire = (yy - sonuc.y) ** 2 + (xx - sonuc.x) ** 2 <= r * r
    etiketli = daire & (gt != 255)
    if not etiketli.any():
        return True, None, sure
    guvensiz = etiketli & ~np.isin(gt, guvenli)
    return True, float(guvensiz.sum() / etiketli.sum()), sure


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
    if cv2 is None:
        uyari("OpenCV (cv2) yok: ön işleme PIL ile yapılacak, iniş noktası metrikleri hesaplanmayacak")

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

        x0 = on_isle(goruntu_oku(resimler[0]))
        for _ in range(args.isinma):
            sess.run(None, {giris: x0})

        sureler, atlanan = [], 0
        inis_bulunan, inis_oranlari, inis_sureler = 0, [], []
        k = np.zeros((n, n), dtype=np.int64)
        for yol in resimler:
            ad = os.path.splitext(os.path.basename(yol))[0]
            maske_yolu = os.path.join(args.test_seti, "maskeler", ad + ".png")
            if not os.path.exists(maske_yolu):
                uyari("maske yok, atlandı:", ad)
                atlanan += 1
                continue
            x = on_isle(goruntu_oku(yol))
            t0 = time.perf_counter()
            cikis = sess.run(None, {giris: x})[0]
            sureler.append((time.perf_counter() - t0) * 1000)

            tahmin = np.squeeze(cikis).astype(np.uint8)
            gt = maske_oku(maske_yolu)
            tahmin = maske_buyut(tahmin, gt.shape[1], gt.shape[0])
            maske_kaydet(tahmin, os.path.join(args.cikti, "tahminler", ad + ".png"))

            if guvenli is not None and cv2 is not None:
                bulundu, oran, sure = inis_denetle(tahmin, gt, guvenli)
                inis_bulunan += bulundu
                inis_sureler.append(sure)
                if oran is not None:
                    inis_oranlari.append(oran)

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
    if inis_sureler:
        ek["inis_noktasi_bulunan_orani"] = round(inis_bulunan / len(sureler), 4)
        if inis_oranlari:
            ek["inis_dairesi_tamamen_guvenli_orani"] = round(float(np.mean(np.array(inis_oranlari) == 0)), 4)
            ek["inis_dairesi_guvensiz_piksel_orani_ort"] = round(float(np.mean(inis_oranlari)), 4)
        ek["inis_sure_ms_medyan"] = round(float(np.median(inis_sureler)), 2)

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
