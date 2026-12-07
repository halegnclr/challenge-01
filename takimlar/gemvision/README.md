<!--
TASLAK (Claude ile hazırlandı). "TODO" yazan yerleri takımca doldurun, sonra bu açıklamayı silin.
Repoda ad soyad gibi kişiyi tanımlayan bilgi olmamalı (şartname md. 8): üyeleri yalnızca GitHub kullanıcı adıyla yazın.
-->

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
# Kurulum
pip install -r requirements.txt        # TODO: requirements.txt'e gereken paketleri sürümleriyle yazın (gerekmiyorsa boş kalabilir)

# Uygulamayı çalıştırma (kartta, root olarak)
sudo su
source /opt/t3-edgeai-env
python3 src/kartta_dene.py --paket model --goruntuler <jpg klasörü> --cikti cikti/
# Yalnız CPU ile karşılaştırma için sona --cpu ekleyin.

# Canlı uygulama: kamera -> segmentasyon -> iniş noktası, çizim ve FPS
# (/dev/video2 örnektir; kamerayı `v4l2-ctl --list-devices` ile bulun)
python3 src/canli.py --kaynak /dev/video2              # canli_cikti/canli.mp4 + ozet.json kaydeder
python3 src/canli.py --kaynak /dev/video2 --goster     # ekran bağlıysa pencerede de gösterir
python3 src/canli.py --kaynak ornek.mp4                # kamerasız deneme: video dosyası ya da görüntü klasörü
# Durdurmak için q ya da Ctrl+C (model işini bitirip düzgün kapanır; kill -9 kullanmayın).

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim gemvision
```

## Canlı uygulama (`src/canli.py`)

Kameradan (USB / V4L2 ya da `--gst` ile GStreamer boru hattı) gelen her kare:

1. 512×512'ye `cv2.resize` (INTER_LINEAR) ile küçültülür ve RGB'ye çevrilir (`model/param.yaml` ile aynı ön işleme),
2. C7x/MMA hızlandırıcısında TIDL ile segmente edilir,
3. maske görüntünün en-boy oranına geri getirilip `src/inis_noktasi.py` ile iniş noktası seçilir (önceki karenin noktası korunarak, zıplamasın diye),
4. renkli maske, iniş dairesi, FPS ve gecikme görüntünün üstüne çizilip ekrana verilir / `canli_cikti/canli.mp4` olarak kaydedilir.

Okuma, model, iniş noktası ve çizim/kayıt ayrı iş parçacıklarında çalışır; böylece model C7x'te çalışırken CPU diğer kareleri hazırlar ve uçtan uca hız model süresine yaklaşır. Canlı kamerada yalnızca en son kare işlenir, gecikme birikmez. Çıkışta `canli_cikti/ozet.json` uçtan uca FPS'i ve her aşamanın süresini (ortalama, medyan, p95) verir. TODO: kartta USB kamerayla ölçülen uçtan uca FPS'i buraya yazın.

## Model

- **Mimari:** DeepLabV3+ (MobileNetV2 omurga, TI "edgeailite" sürümü: `deeplabv3plus_mobilenetv2_tv_edgeailite`), giriş boyutu 512×512
- **Model biçimi:** ONNX + TIDL derlenmiş artifacts (8-bit)
- **Model dosyaları:** `model/model/model_best.onnx`, `model/artifacts/` (TIDL), `model/param.yaml`
- **Görev türü:** Semantik segmentasyon (6 sınıf)
- **Başarım metriği ve gerekçesi:** mIoU (sınıflar üzerinden ortalama kesişim/birleşim). İniş güvenliği için az görülen ama kritik sınıfların (su, canlı/araç) da iyi bulunması gerekir; piksel doğruluğu büyük alanlı sınıflara (zemin, çim) ağırlık verdiği için yanıltıcı olur, mIoU her sınıfa eşit ağırlık verir. Ek olarak 8-bit nicemlemenin (quantization) getirdiği doğruluk kaybını, aynı modelin bilgisayardaki (float) ve kartta/TIDL öykünmesindeki mIoU farkıyla raporluyoruz.
- **Eğitim verisi:** TU Graz Semantic Drone Dataset: 400 adet yüksek çözünürlüklü, nadir (tepeden) çekilmiş drone görüntüsü, piksel düzeyinde 24 sınıf etiketli (her görüntü için sınıf numaralı PNG maske). Bu 24 sınıfı yukarıdaki 6 sınıfa biz eşledik (`training/donustur_tugraz.py`, COCO biçimine dönüştürme). Kendi eğitim/doğrulama ayrımımızı yaptık: 318 eğitim, 82 doğrulama görüntüsü. Veri seti lisansı gereği yeniden dağıtılamadığı için repoya konmamıştır (lisans aşağıda).
- **Test verisi:** TODO. Not: TU Graz verisi lisansı gereği `test-seti/` içine konamayabilir; test için kendi çektiğimiz ya da yeniden dağıtıma izin veren lisanslı drone görüntüleri ve maskeleri kullanılmalı. Biçim: [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats). Eğitim verisinden nasıl ayrıldığını burada belirtin.
- **Eğitim süreci:** T3/TI edgeai-tensorlab ModelMaker ile, Windows + WSL2 Ubuntu 22.04 üzerinde NVIDIA GPU'da eğitildi. 150 epoch, cosine öğrenme oranı planı, ImageNet ön eğitimli MobileNetV2 omurgasından ince ayar. Ayar dosyası: `training/config_segmentation_drone.yaml`. TODO: eğitim süresi, batch size, öğrenme oranı.
- **Hızlandırıcıya derleme:** ModelMaker'ın derleme adımı (TIDL, 8-bit, kalibrasyon görüntüleri eğitim kümesinden). Kartın SDK'sı 11_00_00 olduğu için TIDL araçlarının **11_00_06_00** sürümü kullanıldı; 11_00_08 ile derlenen artifacts kartta çalışmadı. Yeniden derleme betiği: `training/derle_kart11.py`.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Modelin tüm katmanları (124/124 düğüm) C7x/MMA hızlandırıcısında çalışır; CPU'da yalnızca görüntü okuma, 512×512'ye yeniden boyutlandırma ve çıktı maskesini kaydetme gibi ön/son işlemler kalır. (124/124 ölçümü 3 epoch'luk ilk modelde yapıldı; mimari aynı olduğundan 150 epoch'luk modelde de aynı olması beklenir. TODO: kartta doğrulayın.)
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

Süre (512×512 maske, doğrulama kümesinin 80 maskesi, PC'de tek çekirdek): medyan **1,1 ms**, p95 1,5 ms. Tam çözünürlükte hesaplatınca (`--isleme-boyutu 0`) medyan 4,6 ms. TODO: kartta ölçün (`python3 src/inis_noktasi.py --maskeler cikti/`).

## Sonuçlar

Doğrulama kümesi (82 görüntü) sonuçları. TODO: `olcum/calistir.py` ile `test-seti/` üzerinde elde edilen `sonuc.json` değerleriyle güncelleyin.


|                                                 | Değer                                     |
| ----------------------------------------------- | ------------------------------------------ |
| mIoU, 150 epoch model, PC (float)               | %83,9                                      |
| mIoU, 150 epoch model, TIDL öykünmesi (8-bit) | %83,7                                      |
| mIoU, kartta (hızlandırıcı)                 | TODO (150 epoch model kartta ölçülmedi) |
| FPS (kartta, C7x)                               | 34,5 (3 epoch'luk ilk model)               |
| Gecikme ortalama / p95 (ms)                     | 28,95 / TODO                               |

**Hızlandırıcı ile yalnız CPU karşılaştırması (3 epoch'luk ilk model, kartta):** Hızlandırıcıda 34,5 FPS, yalnız CPU'da 0,9 FPS; yaklaşık **38 kat** hızlanma. Aynı modelde mIoU hızlandırıcıda %50,3, CPU'da (float) %60,4 çıktı.

**Bilinen açık sorun:** Kartta ölçülen mIoU, aynı artifacts ile PC'deki TIDL öykünmesinden yaklaşık 10 puan düşük. 150 epoch modelde öykünme ile float arasındaki fark yalnızca 0,2 puan olduğundan bu farkın nicemlemeden değil, kart tarafındaki bir uyumsuzluktan (ör. ön işleme ya da araç sürümü) kaynaklandığını düşünüyoruz; inceleme sürüyor.

## Demo videosu

YouTube bağlantısı (30–90 sn, kesintisiz, kurgusuz canlı çalışma; test verisinin avantaj sağlamadığı gösterilmeli).

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. 

## Kullanılan yapay zekâ araçları

Claude (Anthropic): ortam kurulumundaki hataların ayıklanması, veri dönüştürme ve kartta deneme betiklerinin yazılması, README taslağının hazırlanması.

## Takım ve lisans

- **Takım:** GemVision
- **Takım Kaptanı:** halegnclr
- **Üyeler:** hadiceerdil, IkbalMeryemKaya 
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - TU Graz Semantic Drone Dataset, Graz University of Technology, Institute of Computer Graphics and Vision ([https://ivc.tugraz.at/tu\_ivc\_researchproj/semantic-drone-dataset](https://ivc.tugraz.at/tu_ivc_researchproj/semantic-drone-dataset)): yalnızca ticari olmayan amaçlarla (akademik araştırma, eğitim vb.) kullanılabilir, yeniden dağıtılamaz. Repoda bulunmaz.
  - TI / T3 edgeai-tensorlab (ModelMaker, edgeai-benchmark, model zoo; https://github.com/t3gemstone/edgeai-tensorlab): BSD-3-Clause.
  - TIDL araçları ve onnxruntime-tidl (Texas Instruments): TI lisansı.
  - ImageNet ön eğitimli MobileNetV2 ağırlıkları (torchvision): BSD-3-Clause.
  - PyTorch, torchvision: BSD-3-Clause. ONNX Runtime: MIT. NumPy: BSD-3-Clause. Pillow: MIT-CMU (HPND).
