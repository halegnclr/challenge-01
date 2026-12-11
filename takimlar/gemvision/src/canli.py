#!/usr/bin/env python3
"""
GemVision canlı uygulama: kameradan (ya da videodan) gelen her kareyi kartta TIDL ile
segmente eder, iniş noktasını seçer ve sonucu ekrana çizer / kaydeder. FPS ekranda görünür.

Akış (her aşama ayrı iş parçacığında, böylece model beklerken diğerleri çalışır):
  kamera/video ──> ön işleme (cv2.resize 512x512, BGR->RGB) ──> model (C7x/MMA, TIDL)
      ──> maske ──> iniş noktası (inis_noktasi.py) ──> çizim + FPS ──> ekran / video kaydı

Ön işleme model/param.yaml ile aynıdır: backend cv2, interpolation 1 (INTER_LINEAR),
512x512'ye en-boy oranı korunmadan yeniden boyutlandırma, RGB sıra, uint8 NCHW.
Normalizasyon modelin içindedir.

Kullanım (kartta, root olarak, takım klasöründen):
  sudo su
  source /opt/t3-edgeai-env
  # USB kamera (/dev/video2 örnek; `v4l2-ctl --list-devices` ile bakın):
  python3 src/canli.py --kaynak /dev/video2
  # Ekran bağlıysa pencerede göster:
  python3 src/canli.py --kaynak /dev/video2 --goster
  # Kartta ekran yoksa: görüntüyü aynı ağdaki bilgisayarın tarayıcısına ver
  # (tarayıcıda http://<kartın-ip-adresi>:8080 açın):
  python3 src/canli.py --kaynak /dev/video2 --web 8080
  # Kamera yoksa / PC'de deneme: video dosyası ya da görüntü klasörü
  python3 src/canli.py --kaynak ornek.mp4
  # GStreamer boru hattı (ör. CSI kamera). appsink ile bitmeli, BGR vermeli:
  python3 src/canli.py --gst "v4l2src device=/dev/video2 ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1"

Çıktılar (--cikti, varsayılan canli_cikti/): canli.mp4 (çizimli video), ozet.json (FPS ve
aşama süreleri). Durdurmak için q (pencere açıksa) ya da Ctrl+C; model çalışırken zorla
öldürmeyin (kill -9), C7x takılıp kalabiliyor.

Bağımlılık: numpy, OpenCV (cv2), onnxruntime (kartta TIDL'li sürüm hazır gelir).
"""
import argparse
import glob
import json
import os
import queue
import signal
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import time
from collections import deque

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inis_noktasi import inis_noktasi_sec, ciz  # noqa: E402
from degerlendir import GIRIS, on_isle, paketi_hazirla, oturum_ac  # noqa: E402

GORUNTU_UZANTILARI = (".jpg", ".jpeg", ".png", ".bmp")
ISINMA_KARE = 10                 # özetteki istatistiklere katılmayan ilk kareler


# ---------------------------------------------------------------------------
# Kaynak: kamera, GStreamer, video dosyası ya da görüntü klasörü
# ---------------------------------------------------------------------------
class Kaynak:
    """Kareleri ayrı bir iş parçacığında okur ve ön işler.

    Canlı kaynakta (kamera / GStreamer) yalnızca EN SON kare tutulur: model yetişemezse eski
    kareler atılır, gecikme birikmez. Dosya / klasörde hiçbir kare atlanmaz.
    """

    def __init__(self, args, dur):
        self.dur = dur
        self.klasor = None
        self.cap = None
        self.canli = False
        self.dongu = args.dongu

        if args.gst:
            self.cap = cv2.VideoCapture(args.gst, cv2.CAP_GSTREAMER)
            self.canli = True
            ad = "GStreamer"
        elif os.path.isdir(args.kaynak):
            self.klasor = sorted(p for p in glob.glob(os.path.join(args.kaynak, "*"))
                                 if p.lower().endswith(GORUNTU_UZANTILARI))
            if not self.klasor:
                raise SystemExit("HATA: klasörde görüntü yok: " + args.kaynak)
            ad = "klasör (%d görüntü)" % len(self.klasor)
        elif args.kaynak.isdigit() or args.kaynak.startswith("/dev/video"):
            kamera = int(args.kaynak) if args.kaynak.isdigit() else args.kaynak
            self.cap = cv2.VideoCapture(kamera, cv2.CAP_V4L2)
            if args.mjpg:   # USB kameralarda YUYV genelde 720p'de 25 FPS'in altında kalır
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.genislik)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.yukseklik)
            self.cap.set(cv2.CAP_PROP_FPS, args.kamera_fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.canli = True
            ad = "kamera " + args.kaynak
        elif os.path.isfile(args.kaynak):
            self.cap = cv2.VideoCapture(args.kaynak)
            ad = "video " + args.kaynak
        else:
            raise SystemExit("HATA: kaynak bulunamadı: " + args.kaynak)

        if self.cap is not None and not self.cap.isOpened():
            raise SystemExit("HATA: kaynak açılamadı (%s). cv2 derleme bilgisinde V4L2/GStreamer/FFMPEG "
                             "desteğine bakın: python3 -c \"import cv2; print(cv2.getBuildInformation())\"" % ad)

        self.fps = 0.0
        if self.cap is not None:
            self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0)
            w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc = int(self.cap.get(cv2.CAP_PROP_FOURCC))
            fourcc = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)) if fourcc > 0 else "?"
            print("Kaynak: %s, %dx%d, %.1f FPS, biçim %s" % (ad, w, h, self.fps, fourcc))
        else:
            print("Kaynak:", ad)

        self.kuyruk = queue.Queue(maxsize=1 if self.canli else 4)
        self.bitti = False
        self.is_parcacigi = threading.Thread(target=self._calis, name="kaynak", daemon=True)

    def basla(self):
        self.is_parcacigi.start()

    def _kare_oku(self, i):
        if self.klasor is not None:
            if i >= len(self.klasor):
                if not self.dongu:
                    return None
                i %= len(self.klasor)
            return cv2.imread(self.klasor[i])
        ok, kare = self.cap.read()
        if not ok and self.dongu and not self.canli:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, kare = self.cap.read()
        return kare if ok else None

    def _calis(self):
        i = 0
        ardisik_hata = 0
        while not self.dur.is_set():
            t0 = time.perf_counter()
            kare = self._kare_oku(i)
            t1 = time.perf_counter()
            if kare is None:
                if self.canli and ardisik_hata < 50:   # kamera bir anlık kare veremeyebilir
                    ardisik_hata += 1
                    time.sleep(0.01)
                    continue
                break
            ardisik_hata = 0
            x = on_isle(kare)
            t2 = time.perf_counter()
            oge = {"no": i, "kare": kare, "x": x, "t_yakala": t1,
                   "okuma_ms": (t1 - t0) * 1000, "on_isleme_ms": (t2 - t1) * 1000}
            i += 1
            if self.canli:
                # Yalnızca en son kare kalsın: eskisini at, yenisini koy
                try:
                    self.kuyruk.get_nowait()
                except queue.Empty:
                    pass
                self.kuyruk.put_nowait(oge)
            else:
                while not self.dur.is_set():
                    try:
                        self.kuyruk.put(oge, timeout=0.1)
                        break
                    except queue.Full:
                        pass
        self.bitti = True

    def al(self, zaman_asimi=0.1):
        """Sıradaki kareyi döndürür; kaynak bittiyse ve kuyruk boşsa None."""
        while not self.dur.is_set():
            try:
                return self.kuyruk.get(timeout=zaman_asimi)
            except queue.Empty:
                if self.bitti and self.kuyruk.empty():
                    return None
        return None

    def kapat(self):
        if self.is_parcacigi.is_alive():
            self.is_parcacigi.join(timeout=2)
        if self.cap is not None:
            self.cap.release()


# ---------------------------------------------------------------------------
# Model iş parçacığı
# ---------------------------------------------------------------------------
def model_dongusu(sess, giris_adi, kaynak, sonuclar, dur):
    """Kaynaktan kare alır, modeli çalıştırır, sonucu ana iş parçacığına verir.

    Model çalışırken (sess.run) Python GIL bırakılır; bu sırada ön işleme ve çizim sürer.
    Durma isteği yalnızca iki çalıştırma ARASINDA kontrol edilir: C7x işi yarıda kesilmez.
    """
    try:
        while not dur.is_set():
            oge = kaynak.al()
            if oge is None:
                break
            t0 = time.perf_counter()
            cikis = sess.run(None, {giris_adi: oge["x"]})[0]
            oge["model_ms"] = (time.perf_counter() - t0) * 1000
            oge["maske"] = np.squeeze(cikis).astype(np.uint8)       # (512, 512) sınıf numaraları
            del oge["x"]
            while not dur.is_set():
                try:
                    sonuclar.put(oge, timeout=0.1)
                    break
                except queue.Full:
                    pass
    finally:
        sonuclar.put(None)          # sonraki aşamaya "bitti" işareti


# Maske büyütme: INTER_NEAREST_EXACT, degerlendir.py ile aynı (düz INTER_NEAREST yarım piksel kayar)
EN_YAKIN = getattr(cv2, "INTER_NEAREST_EXACT", cv2.INTER_NEAREST)


def gorunum_boyutu(kare, istenen_genislik):
    """Çizim / kayıt boyutu: en-boy oranı korunur, yükseklik çift sayı (video kodlayıcılar için)."""
    h, w = kare.shape[:2]
    gw = min(istenen_genislik, w) if istenen_genislik > 0 else w
    return gw, max(2, round(h * gw / w / 2) * 2)


def inis_dongusu(girdi, cikti, dur, args):
    """Maske -> iniş noktası. Kendi iş parçacığında: modelle ve çizimle aynı anda çalışır.

    Maskeyi görüntünün en-boy oranına geri getirip seçiyoruz (model 512x512 kare görüyor),
    böylece güvenli dairenin uzaklıkları her yönde aynı ölçekte olur.
    """
    onceki = None
    try:
        while True:
            oge = girdi.get()
            if oge is None or dur.is_set():
                break
            t0 = time.perf_counter()
            boyut = gorunum_boyutu(oge["kare"], args.gorunum_genislik)
            oge["maske_g"] = cv2.resize(oge["maske"], boyut, interpolation=EN_YAKIN)
            oge["inis"] = inis_noktasi_sec(oge["maske_g"], min_yaricap_orani=args.min_yaricap_orani,
                                           onceki=onceki, isleme_boyutu=args.isleme_boyutu or None)
            onceki = oge["inis"]
            oge["inis_ms"] = (time.perf_counter() - t0) * 1000
            while not dur.is_set():
                try:
                    cikti.put(oge, timeout=0.1)
                    break
                except queue.Full:
                    pass
    finally:
        cikti.put(None)


# ---------------------------------------------------------------------------
# Kayıt: video dosyası (ayrı iş parçacığında; yetişemezse kare atar, ana döngüyü yavaşlatmaz)
# ---------------------------------------------------------------------------
class Kaydedici:
    def __init__(self, yol, fps, boyut, jpeg_klasoru, jpeg_her):
        self.yazici = cv2.VideoWriter(yol, cv2.VideoWriter_fourcc(*"mp4v"), fps, boyut)
        self.jpeg_klasoru = None
        if self.yazici.isOpened():
            print("Kayıt:", yol)
        else:
            self.yazici = None
            self.jpeg_klasoru, self.jpeg_her = jpeg_klasoru, max(1, jpeg_her)
            os.makedirs(jpeg_klasoru, exist_ok=True)
            print("UYARI: video yazıcı açılamadı; her %d karede bir JPEG kaydedilecek: %s"
                  % (self.jpeg_her, jpeg_klasoru))
        self.kuyruk = queue.Queue(maxsize=8)
        self.atilan = 0
        self.yazilan = 0
        self.t = threading.Thread(target=self._calis, name="kayit", daemon=True)
        self.t.start()

    def ekle(self, no, goruntu):
        try:
            self.kuyruk.put_nowait((no, goruntu))
        except queue.Full:
            self.atilan += 1

    def _calis(self):
        while True:
            oge = self.kuyruk.get()
            if oge is None:
                break
            no, goruntu = oge
            if self.yazici is not None:
                self.yazici.write(goruntu)
                self.yazilan += 1
            elif no % self.jpeg_her == 0:
                cv2.imwrite(os.path.join(self.jpeg_klasoru, "%06d.jpg" % no), goruntu)
                self.yazilan += 1

    def kapat(self):
        self.kuyruk.put(None)
        self.t.join(timeout=10)
        if self.yazici is not None:
            self.yazici.release()


def ozet_cikar(degerler):
    if not degerler:
        return None
    a = np.asarray(degerler)
    return {"ort": round(float(a.mean()), 2), "medyan": round(float(np.median(a)), 2),
            "p95": round(float(np.percentile(a, 95)), 2)}


def fps_yazisi_ciz(goruntu, satirlar):
    """Görüntünün sol altına FPS ve süre satırlarını yazar."""
    h, w = goruntu.shape[:2]
    olcek = min(h, w) / 700
    kalinlik = max(1, round(min(h, w) / 300))
    adim = int(32 * olcek) + 6
    y = h - 10 - adim * (len(satirlar) - 1)
    for s in satirlar:
        cv2.putText(goruntu, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, olcek, (0, 0, 0), kalinlik + 3, cv2.LINE_8)   # LINE_AA kartta ~3 kat yavaş
        cv2.putText(goruntu, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, olcek, (255, 255, 255), kalinlik, cv2.LINE_8)   # LINE_AA kartta ~3 kat yavaş
        y += adim


class WebYayin:
    """Çizilen kareleri tarayıcıya MJPEG olarak verir (kartta ekran yoksa). Yalnızca standart
    kütüphane + cv2. İzleyen yokken JPEG sıkıştırma yapılmaz, CPU harcanmaz."""

    SAYFA = (b"<!doctype html><meta charset=utf-8><title>GemVision</title>"
             b"<body style='margin:0;background:#111'><img src='/akis' style='width:100%;height:auto'></body>")

    def __init__(self, port):
        self.jpeg, self.no, self.izleyici = None, 0, 0
        self.kosul = threading.Condition()
        yayin = self

        class Isleyici(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path != "/akis":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(WebYayin.SAYFA)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                with yayin.kosul:
                    yayin.izleyici += 1
                with yayin.kosul:
                    son = yayin.no      # yalnızca bundan sonraki yeni kareleri gönder
                try:
                    while True:
                        with yayin.kosul:
                            yayin.kosul.wait_for(lambda: yayin.no != son, timeout=2)
                            if yayin.no == son or yayin.jpeg is None:
                                continue
                            veri, son = yayin.jpeg, yayin.no
                        self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(veri))
                        self.wfile.write(veri)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with yayin.kosul:
                        yayin.izleyici -= 1

        self.sunucu = ThreadingHTTPServer(("0.0.0.0", port), Isleyici)
        self.sunucu.daemon_threads = True
        threading.Thread(target=self.sunucu.serve_forever, name="web", daemon=True).start()
        print("Web görüntüsü: tarayıcıda http://<kartın-ip-adresi>:%d açın (ip için: hostname -I)" % port)

    def guncelle(self, cizim):
        if self.izleyici == 0:
            return
        ok, buf = cv2.imencode(".jpg", cizim, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self.kosul:
                self.jpeg, self.no = buf.tobytes(), self.no + 1
                self.kosul.notify_all()

    def kapat(self):
        self.sunucu.shutdown()
        self.sunucu.server_close()


def main():
    takim = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description="Canlı iniş bölgesi segmentasyonu (kamera / video).")
    ap.add_argument("--kaynak", default="0",
                    help="kamera numarası (0) ya da /dev/videoN, video dosyası ya da görüntü klasörü")
    ap.add_argument("--gst", default=None, help="GStreamer giriş boru hattı (appsink ile biten, BGR); --kaynak yerine")
    ap.add_argument("--paket", default=os.path.join(takim, "model"), help="model klasörü (onnx + artifacts)")
    ap.add_argument("--cpu", action="store_true", help="hızlandırıcısız, yalnız CPU (karşılaştırma için)")
    ap.add_argument("--genislik", type=int, default=1280, help="kameradan istenen genişlik")
    ap.add_argument("--yukseklik", type=int, default=720, help="kameradan istenen yükseklik")
    ap.add_argument("--kamera-fps", type=int, default=30)
    ap.add_argument("--mjpg", action=argparse.BooleanOptionalAction, default=True,
                    help="USB kamerada MJPG iste (varsayılan açık; --no-mjpg ile kapatılır)")
    ap.add_argument("--dongu", action="store_true", help="video / klasör bitince başa dön (kamerasız demo)")
    ap.add_argument("--gorunum-genislik", type=int, default=640,
                    help="çizim / kayıt genişliği (yükseklik en-boy oranından). Büyüdükçe CPU yükü artar")
    ap.add_argument("--goster", action="store_true", help="pencerede göster (ekran ve GUI'li cv2 gerekir)")
    ap.add_argument("--ekran-gst", default=None,
                    help="çizimi GStreamer ile ekrana ver, ör. \"appsrc ! videoconvert ! kmssink sync=false\"")
    ap.add_argument("--web", type=int, default=0, metavar="PORT",
                    help="çizimi tarayıcıya ver (ör. 8080; kartta ekran yoksa, aynı ağdaki bilgisayardan izlenir)")
    ap.add_argument("--cikti", default="canli_cikti", help="kayıt ve ozet.json klasörü")
    ap.add_argument("--kayit-yok", action="store_true", help="video kaydetme")
    ap.add_argument("--kayit-fps", type=float, default=0, help="kayıt FPS'i (0 = kaynağınki, yoksa 30)")
    ap.add_argument("--jpeg-her", type=int, default=30, help="video yazılamazsa her N karede bir JPEG kaydet")
    ap.add_argument("--kare-sayisi", type=int, default=0, help="bu kadar kareden sonra dur (0 = sınırsız)")
    ap.add_argument("--sure", type=float, default=0, help="bu kadar saniye sonra dur (0 = sınırsız)")
    ap.add_argument("--min-yaricap-orani", type=float, default=0.06)
    ap.add_argument("--isleme-boyutu", type=int, default=128,
                    help="iniş noktası hesabında iç küçültme (kısa kenar); kartta 256: 28 ms, 128: 8 ms (2026-12-08 ölçümü); 0 = kapalı")
    ap.add_argument("--isinma", type=int, default=3, help="kaynak açılmadan önce modelin boş çalıştırma sayısı")
    args = ap.parse_args()

    dur = threading.Event()

    def durdur(signum, _frame):
        if dur.is_set():
            print("\nZaten duruyor; model işinin bitmesi bekleniyor...")
        else:
            print("\nDurduruluyor (sinyal %d)..." % signum)
        dur.set()

    signal.signal(signal.SIGINT, durdur)
    signal.signal(signal.SIGTERM, durdur)

    os.makedirs(args.cikti, exist_ok=True)
    calisma = tempfile.TemporaryDirectory()
    kaynak = kaydedici = ekran = web = None
    is_parcaciklari = []
    maskeler = queue.Queue(maxsize=2)    # model -> iniş noktası
    sonuclar = queue.Queue(maxsize=2)    # iniş noktası -> çizim (ana iş parçacığı)
    pencere = False

    # İstatistikler (ilk ISINMA_KARE kare hariç)
    sureler = {k: [] for k in ("okuma_ms", "on_isleme_ms", "model_ms", "inis_ms", "cizim_ms", "gecikme_ms")}
    kare_zamanlari = deque(maxlen=30)   # ekrandaki FPS: son 30 karenin kayan ortalaması
    islenen = 0
    t_olcum_basi = None
    sess = None
    try:
        model, artifacts = paketi_hazirla(args.paket, calisma.name)
        print("Model:", model, "\nArtifacts:", artifacts)
        sess = oturum_ac(model, artifacts, args.cpu)
        giris_adi = sess.get_inputs()[0].name
        saglayicilar = sess.get_providers()
        print("Kullanılan sağlayıcılar:", saglayicilar)
        if not args.cpu and "TIDLExecutionProvider" not in saglayicilar:
            print("UYARI: TIDLExecutionProvider etkin değil; model hızlandırıcıda çalışmıyor", file=sys.stderr)
        bos = np.zeros((1, 3, GIRIS, GIRIS), dtype=np.uint8)
        for _ in range(args.isinma):
            sess.run(None, {giris_adi: bos})

        if args.web:
            web = WebYayin(args.web)
        kaynak = Kaynak(args, dur)
        is_parcaciklari = [
            threading.Thread(target=model_dongusu, args=(sess, giris_adi, kaynak, maskeler, dur),
                             name="model", daemon=True),
            threading.Thread(target=inis_dongusu, args=(maskeler, sonuclar, dur, args),
                             name="inis", daemon=True),
        ]
        kaynak.basla()
        for t in is_parcaciklari:
            t.start()

        if args.goster:
            try:
                cv2.namedWindow("GemVision", cv2.WINDOW_AUTOSIZE)
                pencere = True
            except cv2.error:
                print("UYARI: pencere açılamadı (cv2 GUI desteği ya da ekran yok); --goster kapatıldı")

        gorunum = None      # (genişlik, yükseklik)
        t_baslangic = time.perf_counter()
        while True:
            oge = sonuclar.get()
            if oge is None:
                break
            kare, maske_g, sonuc = oge["kare"], oge["maske_g"], oge["inis"]

            if gorunum is None:
                gorunum = (maske_g.shape[1], maske_g.shape[0])
                if not args.kayit_yok:
                    kfps = args.kayit_fps or kaynak.fps or 30
                    kaydedici = Kaydedici(os.path.join(args.cikti, "canli.mp4"), kfps, gorunum,
                                          os.path.join(args.cikti, "kareler"), args.jpeg_her)
                if args.ekran_gst:
                    ekran = cv2.VideoWriter(args.ekran_gst, cv2.CAP_GSTREAMER, 0, 30, gorunum)
                    if not ekran.isOpened():
                        print("UYARI: --ekran-gst boru hattı açılamadı; ekrana verilmeyecek")
                        ekran = None

            t1 = time.perf_counter()
            kare_g = cv2.resize(kare, gorunum, interpolation=cv2.INTER_AREA)
            cizim = ciz(kare_g, maske_g, sonuc, min_yaricap=args.min_yaricap_orani * min(gorunum))
            t_bitis = time.perf_counter()
            kare_zamanlari.append(t_bitis)
            fps = (len(kare_zamanlari) - 1) / (kare_zamanlari[-1] - kare_zamanlari[0]) \
                if len(kare_zamanlari) > 1 else 0.0
            fps_yazisi_ciz(cizim, ["FPS %.1f  model %.1f ms" % (fps, oge["model_ms"]),
                                   "gecikme %.0f ms" % ((t_bitis - oge["t_yakala"]) * 1000)])
            t2 = time.perf_counter()

            if kaydedici is not None:
                kaydedici.ekle(oge["no"], cizim)
            if ekran is not None:
                ekran.write(cizim)
            if web is not None:
                web.guncelle(cizim)
            if pencere:
                cv2.imshow("GemVision", cizim)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    dur.set()

            islenen += 1
            if islenen == ISINMA_KARE + 1:
                t_olcum_basi = t_bitis
            if islenen > ISINMA_KARE + 1:
                for k in ("okuma_ms", "on_isleme_ms", "model_ms", "inis_ms"):
                    sureler[k].append(oge[k])
                sureler["cizim_ms"].append((t2 - t1) * 1000)
                sureler["gecikme_ms"].append((t_bitis - oge["t_yakala"]) * 1000)

            if islenen % 30 == 0:
                print("kare %d  FPS %.1f  model %.1f ms  iniş %s" % (
                    islenen, fps, oge["model_ms"],
                    "yok" if sonuc is None else "(%d, %d) skor %.2f" % (sonuc.x, sonuc.y, sonuc.skor)))
            if (args.kare_sayisi and islenen >= args.kare_sayisi) or \
                    (args.sure and time.perf_counter() - t_baslangic >= args.sure):
                dur.set()
            if dur.is_set():
                break
    finally:
        dur.set()
        # Önce model iş parçacığının elindeki işi bitirmesini bekle (C7x yarıda kesilmesin).
        # Kuyrukları boşaltıyoruz ki "bitti" işaretini koyarken kimse takılmasın.
        while any(t.is_alive() for t in is_parcaciklari):
            for k in (maskeler, sonuclar):
                try:
                    k.get_nowait()
                except queue.Empty:
                    pass
            for t in is_parcaciklari:
                t.join(timeout=0.05)
        if kaynak is not None:
            kaynak.kapat()
        if kaydedici is not None:
            kaydedici.kapat()
        if ekran is not None:
            ekran.release()
        if web is not None:
            web.kapat()
        if pencere:
            cv2.destroyAllWindows()
        calisma.cleanup()

    olculen = max(0, islenen - ISINMA_KARE - 1)
    sure = (kare_zamanlari[-1] - t_olcum_basi) if (t_olcum_basi and olculen) else 0
    ozet = {
        "saglayici": saglayicilar[0] if sess is not None else None,
        "kaynak": args.gst or args.kaynak,
        "islenen_kare": islenen,
        "fps_uctan_uca": round(olculen / sure, 2) if sure > 0 else None,
        "gorunum_boyutu": list(gorunum) if gorunum else None,
        "kayit": None if kaydedici is None else {"yazilan": kaydedici.yazilan, "atilan": kaydedici.atilan},
        "sureler_ms": {k: ozet_cikar(v) for k, v in sureler.items()},
        "not": "ilk %d kare ısınma sayılıp istatistiğe katılmadı; gecikme = kare yakalanmasından "
               "çizimin bitmesine kadar" % (ISINMA_KARE + 1),
    }
    print(json.dumps(ozet, indent=2, ensure_ascii=False))
    with open(os.path.join(args.cikti, "ozet.json"), "w", encoding="utf-8") as f:
        json.dump(ozet, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
