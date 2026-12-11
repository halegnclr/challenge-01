# Drone İniş Bölgesi Segmentasyonu (GemVision)

Drone kamerasından gelen görüntüyü kart üzerinde 6 sınıfa ayırarak güvenli iniş alanlarını (düz zemin, çim) engellerden, sudan ve canlılardan ayıran gerçek zamanlı semantik segmentasyon uygulaması.

## Problem ve kullanım senaryosu

Bir drone'un acil ya da otonom inişte nereye güvenle inebileceğini bilmesi gerekir. Model her pikseli şu sınıflardan birine atar:


| Kod | Sınıf                                          | İniş için            |
| --- | ------------------------------------------------ | ----------------------- |
| 0   | Düz zemin (asfalt, toprak, çakıl vb.)         | Uygun                   |
| 1   | Çim                                             | Uygun                   |
| 2   | Bitki örtüsü (ağaç, çalı)                 | Uygun değil            |
| 3   | Su                                               | Uygun değil            |
| 4   | Yapı / engel (bina, duvar, direk, çit vb.)     | Uygun değil            |
| 5   | Canlı ve araç (insan, hayvan, araba, bisiklet) | Kesinlikle uygun değil |

Uçta (kart üzerinde) çalışmanın gerekçesi: İniş kararı uçuş sırasında, milisaniyeler içinde verilmelidir; havada internet bağlantısı güvenilir değildir ve görüntüyü buluta gönderip yanıt beklemek hem gecikme hem de bağlantı kopması riski yaratır. Ayrıca yerdeki insanların görüntüsü cihaz dışına çıkmadığı için gizlilik korunur. T3-GEM-O1'in C7x/MMA hızlandırıcısı modeli düşük güçle gerçek zamanlı çalıştırmaya yeter.

## Donanım düzeneği

- **Kart:** T3-GEM-O1
- **Kamera:** TODO (kamera modeli ve bağlantı şekli: MIPI CSI / USB)
- **Diğer:** TODO (varsa ekran, güç kaynağı, drone / sabit düzenek)

![Düzenek](docs/duzenek.jpg) <!-- TODO: docs/duzenek.jpg fotoğrafını ekleyin -->

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır. Derlenmiş model (`model/`) repoda olduğu için ayrıca indirme gerekmez.

```bash
# Kurulum: ek paket gerekmez. requirements.txt boştur; apt.txt'deki python3-opencv ve
# numpy, onnxruntime (TIDL'li) referans ortamda hazır gelir. Yine de şablon gereği:
pip install -r requirements.txt

# Kartta, takım klasöründen, root olarak (TIDL ortamı /opt/t3-edgeai-env ile yüklenir)
sudo su
source /opt/t3-edgeai-env

# Canlı uygulama: kamera -> segmentasyon -> iniş noktası, çizim ve FPS
# (/dev/video2 örnektir; kamerayı `v4l2-ctl --list-devices` ile bulun)
python3 src/canli.py --kaynak /dev/video2              # canli_cikti/canli.mp4 + ozet.json kaydeder
python3 src/canli.py --kaynak /dev/video2 --goster     # ekran bağlıysa pencerede de gösterir
python3 src/canli.py --kaynak /dev/video2 --web 8080   # ekran yoksa: aynı ağdaki bilgisayarın tarayıcısında http://<kart-ip>:8080
python3 src/canli.py --kaynak ornek.mp4                # kamerasız deneme: video dosyası ya da görüntü klasörü
# Durdurmak için q ya da Ctrl+C (model işini bitirip düzgün kapanır; kill -9 kullanmayın).

# Görüntü klasörü üzerinde hızlı deneme; --cpu ile hızlandırıcısız karşılaştırma
python3 src/kartta_dene.py --paket model --goruntuler <jpg klasörü> --cikti cikti/ [--cpu]

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim gemvision
```

## Canlı uygulama (`src/canli.py`)

Kameradan (USB / V4L2 ya da `--gst` ile GStreamer boru hattı) gelen her kare:

1. 512×512'ye `cv2.resize` (INTER_LINEAR) ile küçültülür ve RGB'ye çevrilir (`model/param.yaml` ile aynı ön işleme),
2. C7x/MMA hızlandırıcısında TIDL ile segmente edilir,
3. maske görüntünün en-boy oranına geri getirilip `src/inis_noktasi.py` ile iniş noktası seçilir (önceki karenin noktası korunarak, zıplamasın diye),
4. renkli maske, iniş dairesi, FPS ve gecikme görüntünün üstüne çizilip ekrana verilir / `canli_cikti/canli.mp4` olarak kaydedilir.

Okuma, model, iniş noktası ve çizim/kayıt ayrı iş parçacıklarında çalışır; böylece model C7x'te çalışırken CPU diğer kareleri hazırlar ve uçtan uca hız model süresine yaklaşır. Canlı kamerada yalnızca en son kare işlenir, gecikme birikmez. Çıkışta `canli_cikti/ozet.json` uçtan uca FPS'i (kameradan okumadan çizimin bitmesine kadar) ve her aşamanın süresini (ortalama, medyan, p95) verir. Bilgisayarda ölçülen model dışı iş kare başına iniş noktası için yaklaşık 4 ms, çizim için yaklaşık 6 ms; bunlar modelle aynı anda çalıştığı için FPS'i model süresi belirler. Kartta ölçülen uçtan uca hız **26,6 FPS** (2026-12-08; kaynak kartla gelen 1280×768 test videosu `/opt/edgeai-test-data/videos/left-1280x768.h264`, görünüm 640×384; kare başına ortalama okuma 21 ms, ön işleme 16 ms, model 29 ms, iniş noktası 18 ms, çizim 31 ms, kare yakalamadan çizime gecikme ortalama 96 ms). TODO: USB kamerayla ölçün.

## Model

- **Mimari:** DeepLabV3+ (MobileNetV2 omurga, TI "edgeailite" sürümü: `deeplabv3plus_mobilenetv2_tv_edgeailite`), giriş boyutu 512×512
- **Model biçimi:** ONNX + TIDL derlenmiş artifacts (8-bit)
- **Model dosyaları:** `model/model/model_best.onnx`, `model/artifacts/` (TIDL), `model/param.yaml`. Modelin son büyütme (Resize) katmanı çıkarılmıştır: model 128×128 sınıf haritası verir, betikler bunu en yakın komşu ile görüntü boyutuna büyütür (`training/son_resize_cikar.py`, gerekçesi "Sonuçlar" başlığında).
- **Görev türü:** Semantik segmentasyon (6 sınıf)
- **Başarım metriği ve gerekçesi:** mIoU (sınıflar üzerinden ortalama kesişim/birleşim). İniş güvenliği için az görülen ama kritik sınıfların (su, canlı/araç) da iyi bulunması gerekir; piksel doğruluğu büyük alanlı sınıflara (zemin, çim) ağırlık verdiği için yanıltıcı olur, mIoU her sınıfa eşit ağırlık verir. Ek olarak 8-bit nicemlemenin (quantization) getirdiği doğruluk kaybını, aynı modelin bilgisayardaki (float) ve kartta/TIDL öykünmesindeki mIoU farkıyla raporluyoruz.
- **Eğitim verisi:** TU Graz Semantic Drone Dataset: 400 adet yüksek çözünürlüklü, nadir (tepeden) çekilmiş drone görüntüsü, piksel düzeyinde 24 sınıf etiketli (her görüntü için sınıf numaralı PNG maske). Bu 24 sınıfı yukarıdaki 6 sınıfa biz eşledik (`training/donustur_tugraz.py`, COCO biçimine dönüştürme). Kendi eğitim/doğrulama ayrımımızı yaptık: 318 eğitim, 82 doğrulama görüntüsü (adları `training/bolme_*.txt`; sınıf eşlemesi `training/class_mapping.json`). Veri seti lisansı gereği yeniden dağıtılamadığı için repoya konmamıştır (lisans aşağıda).
- **Test verisi:** `test-seti/` içindeki 30 görüntü ve elle etiketlenmiş 30 maske (biçim: [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)). TU Graz'dan değildir ve eğitimde hiç kullanılmamıştır: takım üyelerinin Aralık 2026'da bina pencere ve balkonlarından çektiği 26 fotoğraf (gündüz, gece, kar, bulanık) ve drone videolarından alınmış 4 kare. Etiketler modelin ön tahmininden başlanıp piksel düzeyinde elle düzeltildi, emin olunamayan bölgeler 255 (yok say) bırakıldı. Ayrıntılar `test-seti/README.md`'de.
- **Eğitim süreci:** T3/TI edgeai-tensorlab ModelMaker ile, Windows + WSL2 Ubuntu 22.04 üzerinde NVIDIA GPU'da eğitildi. 150 epoch, batch size 8, öğrenme oranı 0,001 (cosine planı, 1 epoch ısınma), weight decay 0,0001, ImageNet ön eğitimli MobileNetV2 omurgasından ince ayar. Eğitim ve ModelMaker derlemesi NVIDIA RTX 4070'te yaklaşık 50 dakika sürdü. Ayar dosyası: `training/config_segmentation_drone.yaml`; ModelMaker'a yaptığımız küçük ekler `training/edgeai_tensorlab.patch`. Yeniden üretme adımları `training/README.md`'de.
- **Hızlandırıcıya derleme:** ModelMaker'ın derleme adımı (TIDL, 8-bit, kalibrasyon görüntüleri eğitim kümesinden). Kartın SDK'sı 11_00_00 olduğu için TIDL araçlarının **11_00_06_00** sürümü kullanıldı; 11_00_08 ile derlenen artifacts kartta çalışmadı. Son Resize katmanı `training/son_resize_cikar.py` ile çıkarıldıktan sonra model `training/derle_kart11.py` ile yeniden derlendi; grafik değiştiği için ModelMaker'ın nicemleme parametreleri kullanılmadı, kalibrasyon eğitim kümesinden baştan yapıldı (`NOPROTO=1`). Adımlar `training/README.md`'de. Not: `model/param.yaml` ModelMaker derlemesinden kalmıştır ve ön işleme ayarlarını (cv2, INTER_LINEAR, 512×512, RGB) belgelemek için repodadır; içindeki araç sürümü (11.1), alt grafik sayısı (16) ve çıkış boyutu (512×512) bilgileri o derlemeye aittir. Kartta çalışan `model/artifacts/` 11_00_06_00 ile tek alt grafik olarak derlenmiştir ve kod param.yaml'ı okumaz.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Modelin tüm katmanları (123/123 düğüm, tek TIDL alt grafiği; `model/artifacts/allowedNode.txt`) C7x/MMA hızlandırıcısında çalışır. CPU'da yalnızca görüntü okuma, 512×512'ye yeniden boyutlandırma, 128×128 maskenin görüntü boyutuna büyütülmesi, iniş noktası seçimi ve çizim kalır.
- **Hazır model kullanıldıysa:** TI edgeai-tensorlab model zoo'daki `deeplabv3plus_mobilenetv2_tv_edgeailite` mimarisi, ImageNet ön eğitimli omurgadan başlanarak kendi verimizle eğitildi (lisanslar aşağıda).

## İniş noktası seçimi

Segmentasyon maskesinden drone'un inebileceği en güvenli noktayı `src/inis_noktasi.py` seçer (yalnızca numpy + OpenCV, kartta CPU'da çalışır):

1. Düz zemin (0) ve çim (1) güvenli, diğer her şey (bitki örtüsü, su, yapı, canlı/araç, bilinmeyen) tehlike sayılır. Görüntü kenarı da tehlikedir, çünkü ötesi görünmez.
2. Her piksel için en yakın tehlikeye uzaklık (OpenCV `distanceTransform`) hesaplanır. Daha riskli sınıflardan ek pay istenir (kısa kenara oranla): canlı/araç %8, yapı/engel %3, su %2.
3. Bu boşluğun en büyük olduğu nokta seçilir; merkeze yakın noktalar hafifçe tercih edilir. Boşluk, en küçük güvenli yarıçaptan (varsayılan kısa kenarın %6'sı; irtifa biliniyorsa `metreden_piksele()` ile hesaplanır) küçükse "güvenli nokta yok" denir.
4. Videoda nokta kareden kareye zıplamasın diye önceki karenin noktası, hâlâ yeterince iyiyse korunur.

```python
from inis_noktasi import inis_noktasi_sec, ciz
sonuc = inis_noktasi_sec(maske, onceki=onceki_sonuc)   # maske: (H, W) sınıf numaraları
# sonuc: InisNoktasi(x, y, yaricap, skor) ya da None. skor = yaricap / min_yaricap
goruntu_ciz = ciz(goruntu_bgr, maske, sonuc)            # demo videosu için çizim
```

```bash
# Maske klasörü üzerinde deneme ve süre ölçümü
python3 src/inis_noktasi.py --maskeler cikti/ --goruntuler <jpg klasörü> --cikti inis_cikti/
```

İniş noktası hem canlı uygulamada (`src/canli.py`) hem de test seti değerlendirmesinde (`src/degerlendir.py`) çalışır. Değerlendirmede her tahmin maskesinde seçilen noktanın çevresindeki güvenli daire gerçek maskeyle denetlenir ve `sonuc.json`'a `inis_noktasi_bulunan_orani`, `inis_dairesi_tamamen_guvenli_orani` (dairede gerçekte hiç güvensiz piksel olmayan noktaların oranı) ve `inis_dairesi_guvensiz_piksel_orani_ort` yazılır.

Süre (512×512 maske, doğrulama kümesinin 80 maskesi, PC'de tek çekirdek): medyan **1,1 ms**, p95 1,5 ms. Tam çözünürlükte hesaplatınca (`--isleme-boyutu 0`) medyan 4,6 ms. Kartta, canlı uygulamada (`--isleme-boyutu 128`, 640×384 görünüm) kare başına ortalama 18 ms; modelle aynı anda ayrı iş parçacığında çalıştığı için FPS'i düşürmez.

## Sonuçlar

Doğrulama kümesi (82 görüntü, eğitimde kullanılmadı) sonuçları; kart ölçümü `olcum/calistir.py` ile alındı. Kendi test setimizin sonuçları tablonun altında.


| | Değer |
|---|---|
| mIoU, kartta (C7x hızlandırıcı, 8-bit, son model) | **%82,9** |
| mIoU, PC TIDL öykünmesi (8-bit, son model) | %82,9 (kartla aynı) |
| mIoU, PC (float, Resize çıkarılmadan önceki model) | %83,9 |
| FPS (kartta, C7x, yalnız model süresi) | 38,5 |
| Gecikme ortalama / p95 (ms) | 25,97 / 26,07 |
| Canlı uygulama, uçtan uca (kartta, 1280×768 test videosu) | 26,6 FPS |
| İniş dairesi gerçekte tamamen güvenli (kartta) | %96,3 (82 görüntünün 79'u; nokta her görüntüde bulundu) |
| Güvensiz pikseli güvenli sanma oranı (kartta) | %10,1 |

**Kendi test setimiz (`test-seti/`, 30 kare, eğitim alanı dışı):**

| | Değer |
|---|---|
| mIoU (6 sınıf) | **%29,4** |
| mIoU, gündüz (17 kare) / gece (9 kare) | %34,9 / %16,6 |
| mIoU, drone video kareleri (4 kare) | %20,4 |
| Piksel doğruluğu | %56,6 |
| İniş noktası bulunan kare | 27/30 |
| İniş dairesi gerçekte tamamen güvenli | 20/27 |

Bu değerler aynı modelle PC'de (float) ölçüldü; kartta `olcum/calistir.py` ile alınan `sonuc.json` değerleri TODO. Sınıf bazında IoU: düz zemin %43,5, çim %17,2, bitki örtüsü %61,0, su %0,3, yapı/engel %39,1, canlı/araç %15,4. Düşüşün nedeni test setinin eğitim verisinden bilerek farklı seçilmesidir: TU Graz yalnızca gündüz ve tepeden çekilmiş drone görüntüsü içerir; bizim setimizde bina pencerelerinden eğik açı, gece, kar, sokak lambası ışığı ve sıkıştırılmış telefon görüntüsü var. En sık hatalar: gece çimin su sanılması, pervaz/çatı gibi düz gri yüzeylerin zemin, parke taşının yapı sanılması ve eğik açıdaki araçların yapı sanılması. Test verisinin modele avantaj sağlamadığını göstermek için bu seti eğitimden tamamen ayrı tuttuk ve zorlandığı kareleri de bilerek dahil ettik.

**Etiketsiz ek örnekler (`ek-veri/`, 100 kare):** Test setine girmeyen 62 fotoğraf ve 7 drone videosundan 38 kare. Maske olmadığı için mIoU yok; modelin seçtiği iniş dairesi her karede gözle kontrol edildi. Fotoğrafların 57'sinde nokta bulundu, bunların 37'si doğru yerde, 16'sı yanlış (çoğu pervaz, duvar ya da çatı), 4'ü belirsiz; 5'inde nokta bulunamadı. Drone video karelerinin 38'inde de daire açık arazide. Ayrıntılar ve tüm kareler `ek-veri/README.md`'de. Bu bir gözle değerlendirmedir, etiketli test setindeki ölçümün yerine geçmez.

FPS ve gecikme `degerlendir.py`'de yalnızca model çalışma süresidir (ön işleme, iniş noktası ve kayıt hariç). Kamera dahil uçtan uca FPS `canli.py`'nin `ozet.json`'unda ayrıca raporlanır.

**Hızlandırıcı ile yalnız CPU karşılaştırması (kartta, `kartta_dene.py`, aynı 20 doğrulama görüntüsü, 150 epoch model):** Hızlandırıcıda (son model, 8-bit) 35,8 FPS ve mIoU %81,6; yalnız CPU'da (aynı modelin Resize çıkarılmamış float hali) 0,9 FPS ve mIoU %82,4. Hızlandırıcı yaklaşık **40 kat** hızlı, doğruluk farkı 0,8 puan (8-bit nicemleme). Ara bir deneme olarak yalnız Resize katmanlarını CPU'da çalıştırmak 8,8 FPS ve %82,0 verdi; son Resize'ı çıkarmak hem hızı hem doğruluğu korudu.

**Kart ile PC arasındaki fark ve çözümü:** İlk ölçümlerde kartta mIoU, aynı artifacts ile PC'deki TIDL öykünmesinden düşük çıktı. Araç sürümü (11_00_06 ve 11_00_00 aynı sonucu verdi) ve ön işleme (bütün betiklerde `param.yaml` ile aynı: cv2, INTER_LINEAR, RGB) neden değildi. Farkı, modelin sonundaki iki büyütme (Resize) katmanının birlikte C7x'te çalışması yaratıyordu (150 epoch modelde kart %78,8, PC yaklaşık %82). Son Resize katmanını çıkarıp sınıf kararını (ArgMax) 128×128'de almak farkı kapattı ve modeli hızlandırdı: kart ve PC artık aynı sonucu (%82,9) veriyor, model süresi ilk ölçümdeki 34,5 FPS'ten 38,5 FPS'e çıktı.

## Demo videosu

YouTube bağlantısı (30–90 sn, kesintisiz, kurgusuz canlı çalışma; test verisinin avantaj sağlamadığı gösterilmeli).

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. 

## Kullanılan yapay zekâ araçları

Geliştirmede yapay zekâ asistanı olarak Claude (Anthropic) kullanıldı: ortam kurulumundaki hataların ayıklanması, veri dönüştürme, kartta deneme, değerlendirme ve canlı uygulama betiklerinin yazılmasına yardım, README taslağının hazırlanması. Model eğitimi, deneyler, kart üzerindeki ölçümler ve kararlar takım tarafından yapıldı.

## Takım ve lisans

- **Takım:** GemVision
- **Takım Kaptanı:** halegnclr
- **Üyeler:** hadiceerdil, IkbalMeryemKaya 
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın. **Not:** Model ağırlıkları (`model/`) TU Graz Semantic Drone Dataset ile eğitildiği için o veri setinin ticari olmayan kullanım koşuluna da tabidir; ticari amaçla kullanılamaz.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - TU Graz Semantic Drone Dataset, Graz University of Technology, Institute of Computer Graphics and Vision ([https://ivc.tugraz.at/tu\_ivc\_researchproj/semantic-drone-dataset](https://ivc.tugraz.at/tu_ivc_researchproj/semantic-drone-dataset)): yalnızca ticari olmayan amaçlarla (akademik araştırma, eğitim vb.) kullanılabilir, yeniden dağıtılamaz. Repoda bulunmaz; repodaki hiçbir görüntü (docs/, test-seti/) bu veri setinden değildir.
  - TI / T3 edgeai-tensorlab (ModelMaker, edgeai-benchmark, model zoo; https://github.com/t3gemstone/edgeai-tensorlab): BSD-3-Clause.
  - TIDL araçları ve onnxruntime-tidl (Texas Instruments): TI lisansı.
  - ImageNet ön eğitimli MobileNetV2 ağırlıkları (torchvision): BSD-3-Clause.
  - PyTorch, torchvision: BSD-3-Clause. ONNX Runtime: MIT. NumPy: BSD-3-Clause. OpenCV: Apache-2.0. Pillow: MIT-CMU (HPND).
