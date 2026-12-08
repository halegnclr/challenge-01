"""
İniş noktası seçimi: segmentasyon maskesinden drone için en güvenli iniş noktasını bulur.

Fikir:
  1) Güvenli sınıflar (0 düz zemin, 1 çim) dışındaki her piksel "tehlike"dir.
  2) Her piksel için en yakın tehlikeye olan uzaklık hesaplanır (OpenCV distanceTransform).
     Bazı sınıflar daha tehlikeli olduğu için onlara ek pay (margin) eklenir:
     canlı/araç > yapı/engel > su > bitki örtüsü. Görüntü kenarı da tehlike sayılır
     (kenarın ötesini göremiyoruz).
  3) Bu "boşluk" (clearance) değeri en büyük olan nokta seçilir; merkeze yakın noktalar
     hafifçe tercih edilir (drone'un daha az yana kayması için).
  4) Boşluk, istenen en küçük yarıçaptan (drone boyutu + güvenlik payı) küçükse
     güvenli nokta yok denir (None).

Kullanım (kod içinden, ör. cikarim.py):
    from inis_noktasi import inis_noktasi_sec, ciz
    sonuc = inis_noktasi_sec(maske)            # maske: (H, W) uint8 sınıf numaraları
    if sonuc is not None:
        print(sonuc.x, sonuc.y, sonuc.yaricap, sonuc.skor)
    goruntu_ciz = ciz(goruntu_bgr, maske, sonuc)   # demo videosu için

Kullanım (komut satırı, maske klasörü üzerinde deneme ve süre ölçümü):
    python3 inis_noktasi.py --maskeler cikti/ --goruntuler <jpg klasörü> --cikti inis_cikti/

Bağımlılık: yalnızca numpy ve OpenCV (cv2).
"""
import argparse
import glob
import json
import math
import os
import time
from collections import namedtuple
from functools import lru_cache

import numpy as np
import cv2

# Sınıf numaraları (README'deki tablo ile aynı)
DUZ_ZEMIN, CIM, BITKI, SU, YAPI, CANLI_ARAC = 0, 1, 2, 3, 4, 5
GUVENLI_SINIFLAR = (DUZ_ZEMIN, CIM)

# Tehlikeli sınıflara eklenen pay, görüntünün KISA kenarına oranla.
# Ör. 512x512 maskede 0.08 -> yaklaşık 41 piksel ek uzaklık istenir.
# Listede olmayan güvensiz değerler (bitki örtüsü, 255 = bilinmiyor vb.) için pay 0'dır.
VARSAYILAN_PAYLAR = {
    SU: 0.02,
    YAPI: 0.03,
    CANLI_ARAC: 0.08,   # insan / araç hareket edebilir: en büyük pay
}

# Sınıf renkleri (BGR), görselleştirme için
RENKLER = np.array([
    (128, 128, 128),   # 0 düz zemin: gri
    (0, 200, 0),       # 1 çim: yeşil
    (0, 100, 0),       # 2 bitki örtüsü: koyu yeşil
    (255, 120, 0),     # 3 su: mavi
    (0, 0, 200),       # 4 yapı / engel: kırmızı
    (0, 220, 255),     # 5 canlı + araç: sarı
], dtype=np.uint8)

# Çizim için sınıf -> renk tablosu (cv2.LUT); 6 ve üstü (tanımsız) siyah
_RENK_LUT = np.zeros((256, 1, 3), dtype=np.uint8)
_RENK_LUT[:len(RENKLER), 0] = RENKLER

# Piksel değeri -> güvenli mi? tablosu (0-255 tüm değerler için)
_GUVENLI_LUT = np.zeros(256, dtype=bool)
_GUVENLI_LUT[list(GUVENLI_SINIFLAR)] = True

InisNoktasi = namedtuple("InisNoktasi", ["x", "y", "yaricap", "skor"])
InisNoktasi.__doc__ = """Seçilen iniş noktası (koordinatlar verilen maskenin pikselleri cinsinden).
x, y    : noktanın sütun / satır koordinatı (int)
yaricap : bu noktanın çevresindeki güvenli dairenin yarıçapı, piksel (float).
          Sınıflara eklenen paylar düşülmüş hâlidir.
skor    : yaricap / min_yaricap. 1'den büyükse nokta kabul edilmiştir; ne kadar büyükse o kadar rahat."""


def metreden_piksele(yaricap_m, irtifa_m, yatay_gorus_acisi_derece, genislik_px):
    """Yerdeki bir uzunluğu (metre) görüntüdeki piksele çevirir (kamera tam aşağı bakıyorsa).

    Ör. drone 0.5 m + 0.5 m güvenlik payı = 1.0 m yarıçap, 20 m irtifa, 70° yatay görüş açısı,
    512 piksel genişlik:  metreden_piksele(1.0, 20, 70, 512) ≈ 18 piksel.
    """
    yer_genisligi_m = 2 * irtifa_m * math.tan(math.radians(yatay_gorus_acisi_derece) / 2)
    return yaricap_m * genislik_px / yer_genisligi_m


def bosluk_haritasi(maske, paylar=None, kenar_guvensiz=True):
    """Her piksel için 'en yakın tehlikeye uzaklık - o tehlikenin payı' değerini (piksel) döndürür.

    Güvensiz piksellerde değer 0 ya da negatiftir. Dönüş: (H, W) float32.
    """
    if paylar is None:
        paylar = VARSAYILAN_PAYLAR
    h, w = maske.shape
    kisa = min(h, w)

    guvenli = _GUVENLI_LUT[maske]          # np.isin'den ~80 kat hızlı
    # distanceTransform: sıfır OLMAYAN her pikselin en yakın SIFIR piksele uzaklığını verir.
    # Bu yüzden tehlikeli pikselleri 0, diğerlerini 1 yapıyoruz.
    bosluk = cv2.distanceTransform(guvenli.astype(np.uint8), cv2.DIST_L2, 5)

    # Paylı sınıflar: o sınıfa uzaklıktan payı düşüp en küçüğünü alıyoruz
    for sinif, oran in paylar.items():
        sinif_var = maske == sinif
        if oran <= 0 or not sinif_var.any():
            continue
        uzaklik = cv2.distanceTransform((~sinif_var).astype(np.uint8), cv2.DIST_L2, 5)
        np.minimum(bosluk, uzaklik - oran * kisa, out=bosluk)

    if kenar_guvensiz:
        # Kenara uzaklık (0. pikselden ölçülür, kenar pikseli de 0.5 sayılmasın diye +1 yok)
        satir = np.minimum(np.arange(h), h - 1 - np.arange(h)).astype(np.float32)
        sutun = np.minimum(np.arange(w), w - 1 - np.arange(w)).astype(np.float32)
        np.minimum(bosluk, np.minimum(satir[:, None], sutun[None, :]), out=bosluk)

    return bosluk


@lru_cache(maxsize=4)
def _merkeze_uzaklik(h, w):
    """(H, W) her pikselin görüntü merkezine uzaklığı. Aynı boyut için bir kez hesaplanır."""
    yy = (np.arange(h, dtype=np.float32) - (h - 1) / 2) ** 2
    xx = (np.arange(w, dtype=np.float32) - (w - 1) / 2) ** 2
    return np.sqrt(yy[:, None] + xx[None, :])


def inis_noktasi_sec(maske, min_yaricap=None, min_yaricap_orani=0.06, paylar=None,
                     merkez_agirligi=0.05, kenar_guvensiz=True, onceki=None,
                     onceki_tolerans=0.85, isleme_boyutu=256):
    """Maskedeki en güvenli iniş noktasını seçer.

    maske             : (H, W) uint8, her pikselde sınıf numarası (0-5; başka değerler güvensiz sayılır).
    min_yaricap       : kabul için gereken en küçük güvenli daire yarıçapı (piksel, maskenin boyutunda).
                        Verilmezse min_yaricap_orani * kısa kenar kullanılır. İrtifa biliniyorsa
                        metreden_piksele() ile hesaplayın.
    min_yaricap_orani : min_yaricap verilmediğinde kullanılan oran (varsayılan kısa kenarın %6'sı).
    paylar            : {sınıf: kısa kenara oranla ek pay}. Varsayılan VARSAYILAN_PAYLAR.
    merkez_agirligi   : merkeze uzaklığın cezası. 0.05 => merkezden 20 piksel uzaklık, 1 piksellik
                        boşluk kaybına denk sayılır. 0 verilirse merkez hiç önemsenmez.
    kenar_guvensiz    : True ise görüntü kenarı da engel sayılır.
    onceki            : bir önceki karede seçilen InisNoktasi (video için). Eski nokta hâlâ yeterince
                        iyiyse (yeni en iyinin onceki_tolerans katı kadar) korunur; böylece daire
                        kareden kareye zıplamaz.
    isleme_boyutu     : hız için maskeyi bu kısa kenara küçültüp öyle hesaplar (varsayılan 256;
                        512x512 maskede ~4 kat hızlı, konum hatası ~1-2 piksel).
                        None ise maske olduğu gibi kullanılır. Sonuç yine orijinal piksellerle döner.

    Dönüş: InisNoktasi(x, y, yaricap, skor) ya da güvenli nokta yoksa None.
    """
    maske = np.asarray(maske)
    if maske.ndim != 2:
        raise ValueError("maske (H, W) boyutlu olmalı, gelen: %s" % (maske.shape,))
    h0, w0 = maske.shape
    if min_yaricap is None:
        min_yaricap = min_yaricap_orani * min(h0, w0)

    # İsteğe bağlı küçültme (en yakın komşu: sınıf numaraları karışmasın)
    olcek = 1.0
    if isleme_boyutu and min(h0, w0) > isleme_boyutu:
        olcek = isleme_boyutu / min(h0, w0)
        maske = cv2.resize(maske, (round(w0 * olcek), round(h0 * olcek)), interpolation=cv2.INTER_NEAREST)
    h, w = maske.shape

    bosluk = bosluk_haritasi(maske, paylar, kenar_guvensiz)
    en_buyuk = float(bosluk.max())
    if en_buyuk / olcek < min_yaricap:
        return None

    # Puan = boşluk - merkez_agirligi * merkeze uzaklık
    if merkez_agirligi > 0:
        puan = bosluk - merkez_agirligi * _merkeze_uzaklik(h, w)
        puan[bosluk * (1 / olcek) < min_yaricap] = -np.inf
    else:
        puan = bosluk
    y, x = np.unravel_index(int(np.argmax(puan)), puan.shape)
    yaricap = float(bosluk[y, x]) / olcek

    # Video için kararlılık: önceki nokta hâlâ yeterince iyiyse onu koru
    if onceki is not None:
        oy = min(max(int(round(onceki.y * olcek)), 0), h - 1)
        ox = min(max(int(round(onceki.x * olcek)), 0), w - 1)
        onceki_yaricap = float(bosluk[oy, ox]) / olcek
        if onceki_yaricap >= min_yaricap and onceki_yaricap >= onceki_tolerans * yaricap:
            return InisNoktasi(int(onceki.x), int(onceki.y), onceki_yaricap, onceki_yaricap / min_yaricap)

    # Küçültülmüş koordinatı orijinal maskeye geri çevir (piksel merkezi)
    x0 = min(int((x + 0.5) / olcek), w0 - 1)
    y0 = min(int((y + 0.5) / olcek), h0 - 1)
    return InisNoktasi(x0, y0, yaricap, yaricap / min_yaricap)


def ciz(goruntu, maske, sonuc, saydamlik=0.45, min_yaricap=None):
    """Demo için: görüntünün üstüne renkli maskeyi ve iniş dairesini çizer.

    goruntu : (H, W, 3) BGR uint8 ya da None (None ise yalnızca maske çizilir).
              Boyutu maskeden farklıysa maskenin boyutuna getirilir.
    sonuc   : inis_noktasi_sec() çıktısı (None olabilir).
    Dönüş   : (H, W, 3) BGR uint8.
    """
    h, w = maske.shape
    m = np.ascontiguousarray(maske, dtype=np.uint8)
    renkli = cv2.LUT(cv2.merge([m, m, m]), _RENK_LUT)   # numpy indekslemeden ~3 kat hızlı
    if goruntu is None:
        cikis = renkli.copy()
    else:
        if goruntu.shape[:2] != (h, w):
            goruntu = cv2.resize(goruntu, (w, h), interpolation=cv2.INTER_AREA)
        cikis = cv2.addWeighted(goruntu, 1 - saydamlik, renkli, saydamlik, 0)

    kalinlik = max(2, round(min(h, w) / 250))
    yazi_olcek = min(h, w) / 700
    if sonuc is None:
        cv2.putText(cikis, "GUVENLI INIS NOKTASI YOK", (10, int(40 * yazi_olcek) + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, yazi_olcek * 1.2, (0, 0, 255), kalinlik, cv2.LINE_8)
        return cikis

    merkez = (int(sonuc.x), int(sonuc.y))
    if min_yaricap:
        cv2.circle(cikis, merkez, int(min_yaricap), (255, 255, 255), max(1, kalinlik // 2), cv2.LINE_AA)
    cv2.circle(cikis, merkez, int(sonuc.yaricap), (0, 255, 0), kalinlik, cv2.LINE_AA)
    cv2.drawMarker(cikis, merkez, (0, 255, 0), cv2.MARKER_CROSS, int(min(h, w) * 0.04), kalinlik)
    yazi = "INIS (%d, %d)  r=%.0f px  skor=%.2f" % (sonuc.x, sonuc.y, sonuc.yaricap, sonuc.skor)
    cv2.putText(cikis, yazi, (10, int(40 * yazi_olcek) + 10), cv2.FONT_HERSHEY_SIMPLEX,
                yazi_olcek * 1.2, (0, 0, 0), kalinlik + 3, cv2.LINE_8)
    cv2.putText(cikis, yazi, (10, int(40 * yazi_olcek) + 10), cv2.FONT_HERSHEY_SIMPLEX,
                yazi_olcek * 1.2, (0, 255, 0), kalinlik, cv2.LINE_8)
    return cikis


def main():
    ap = argparse.ArgumentParser(description="Maske klasöründeki her görüntü için iniş noktası seçer.")
    ap.add_argument("--maskeler", required=True, help="sınıf maskeleri (PNG, piksel değeri = sınıf)")
    ap.add_argument("--goruntuler", default=None, help="isteğe bağlı: aynı adlı JPG/PNG görüntüler (çizim için)")
    ap.add_argument("--cikti", default=None, help="isteğe bağlı: çizimlerin ve inis.json'un yazılacağı klasör")
    ap.add_argument("--boyut", type=int, default=512,
                    help="maskeyi kartta modelin verdiği boyuta (512x512) getirip öyle ölç; 0 = olduğu gibi")
    ap.add_argument("--min-yaricap-orani", type=float, default=0.06)
    ap.add_argument("--merkez-agirligi", type=float, default=0.05)
    ap.add_argument("--isleme-boyutu", type=int, default=256, help="hız için iç küçültme; 0 = kapalı (tam çözünürlük)")
    ap.add_argument("--tekrar", type=int, default=5, help="süre ölçümü için her maskede tekrar sayısı")
    args = ap.parse_args()

    yollar = sorted(glob.glob(os.path.join(args.maskeler, "*.png")))
    assert yollar, "Maske bulunamadı: " + args.maskeler
    if args.cikti:
        os.makedirs(args.cikti, exist_ok=True)

    sureler, sonuclar, bulunamadi = [], {}, 0
    for yol in yollar:
        ad = os.path.splitext(os.path.basename(yol))[0]
        maske = cv2.imread(yol, cv2.IMREAD_UNCHANGED)
        if args.boyut:
            maske = cv2.resize(maske, (args.boyut, args.boyut), interpolation=cv2.INTER_NEAREST)

        for _ in range(args.tekrar):
            t0 = time.perf_counter()
            sonuc = inis_noktasi_sec(maske, min_yaricap_orani=args.min_yaricap_orani,
                                     merkez_agirligi=args.merkez_agirligi,
                                     isleme_boyutu=args.isleme_boyutu or None)
            sureler.append((time.perf_counter() - t0) * 1000)

        if sonuc is None:
            bulunamadi += 1
            sonuclar[ad] = None
        else:
            sonuclar[ad] = {"x": sonuc.x, "y": sonuc.y, "yaricap": round(sonuc.yaricap, 1),
                            "skor": round(sonuc.skor, 2)}

        if args.cikti:
            goruntu = None
            if args.goruntuler:
                for uzanti in (".jpg", ".png", ".jpeg"):
                    aday = os.path.join(args.goruntuler, ad + uzanti)
                    if os.path.exists(aday):
                        goruntu = cv2.imread(aday)
                        break
            min_r = args.min_yaricap_orani * min(maske.shape)
            cv2.imwrite(os.path.join(args.cikti, ad + "_inis.jpg"), ciz(goruntu, maske, sonuc, min_yaricap=min_r))

    ozet = {
        "maske_sayisi": len(yollar),
        "nokta_bulunamayan": bulunamadi,
        "maske_boyutu": list(maske.shape),
        "sure_ms_ortalama": round(float(np.mean(sureler)), 2),
        "sure_ms_medyan": round(float(np.median(sureler)), 2),
        "sure_ms_p95": round(float(np.percentile(sureler, 95)), 2),
    }
    print(json.dumps(ozet, indent=2, ensure_ascii=False))
    if args.cikti:
        with open(os.path.join(args.cikti, "inis.json"), "w") as f:
            json.dump({"ozet": ozet, "noktalar": sonuclar}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
