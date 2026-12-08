# training/

Modeli eğitmek ve hızlandırıcı için derlemek için kullanılan dosyalar. Bunlar kartta değil, bilgisayarda (Windows + WSL2 Ubuntu 22.04, NVIDIA GPU, T3/TI edgeai-tensorlab ModelMaker) çalışır.

- `donustur_tugraz.py`: TU Graz Semantic Drone Dataset'in 24 sınıfını 6 iniş sınıfına eşler ve veriyi ModelMaker'ın beklediği COCO biçimine dönüştürür.
- `class_mapping.json`: 24 kaynak sınıfın (RGB rengiyle) 6 proje sınıfına eşlemesi.
- `bolme_egitim.txt`, `bolme_dogrulama.txt`: Kullandığımız 318 eğitim / 82 doğrulama görüntüsünün adları. `donustur_tugraz.py` doğrulama listesini varsayılan olarak okur, böylece aynı bölme yeniden üretilir.
- `config_segmentation_drone.yaml`: Repodaki modeli üreten ModelMaker ayarları (150 epoch; batch size, öğrenme oranı vb. dosyanın başında).
- `edgeai_tensorlab.patch`: edgeai-tensorlab'a yaptığımız küçük ekler (commit `a27ca9beeaa34c6a062f2ba26fb3cf33ec30c6ed` üzerine). Repodaki model için yalnızca `EGITIM_EK_ARGS` (cosine öğrenme oranı planını eğitime geçirmek için) gerekir. Yamadaki diğer ekler (`SINIF_AGIRLIK`, `COGALTMA`, `OHEM`) ortam değişkeniyle açılan denemelerdir; açılmadıklarında eğitimi değiştirmez.
- `derle_kart11.py`: Eğitilen ONNX modelini kartın SDK'sına (11_00_00) uygun TIDL araçlarıyla (11_00_06_00) 8-bit derler. `DENY`, `DENYNAME`, `NOPROTO` gibi seçenekleri betiğin başında anlatılır.
- `son_resize_cikar.py`: Modelin son Resize katmanını çıkarır (çıkış 128×128 olur). Kartta iki Resize birlikte C7x'te çalışınca mIoU PC'ye göre ~3 puan düşüyordu; bu değişiklikle kart PC ile aynı sonucu verir (val82 mIoU 0.829, 38 FPS). `model/` klasöründeki paket bu iki betikle üretildi.

## Yeniden üretme adımları

```bash
# 1) Veri (TU Graz zip'i https://ivc.tugraz.at/tu_ivc_researchproj/semantic-drone-dataset adresinden indirilir)
python3 donustur_tugraz.py --zip semantic_drone_dataset.zip --cikti ~/data/tugraz_coco
#    -> 400 görüntü, 318 eğitim / 82 doğrulama (bolme_dogrulama.txt)

# 2) ModelMaker (edgeai-tensorlab, yukarıdaki commit + yama)
cd ~/edgeai-tensorlab && git checkout a27ca9beeaa34c6a062f2ba26fb3cf33ec30c6ed && git apply <repo>/training/edgeai_tensorlab.patch
#    config'teki input_data_path'i kendi veri yolunuza göre düzeltin; ilk çalıştırmada dataset.enable: True
#    yapın ya da ~/data/tugraz_coco'yu edgeai-modelmaker/data/projects/drone_landing/dataset/ altına kopyalayın
cd edgeai-modelmaker
EGITIM_EK_ARGS="--scheduler cosine" ./run_modelmaker.sh AM67A <repo>/training/config_segmentation_drone.yaml
#    RTX 4070'te eğitim + ModelMaker derlemesi yaklaşık 50 dakika sürdü

# 3) Kart için derleme (TIDL araçları 11_00_06_00)
export TIDL_TOOLS_PATH=<11_00_06_00/tidl_tools>  LD_LIBRARY_PATH=<11_00_06_00/tidl_tools>
python3 derle_kart11.py <run>/compilation/work/ss-8710 paket $TIDL_TOOLS_PATH

# 4) Son Resize'ı çıkarıp yeniden derleme (repodaki model/ bu adımın çıktısıdır)
cp -r paket paket_ku
python3 son_resize_cikar.py paket/model/model_best.onnx paket_ku/model/model_best.onnx
NOPROTO=1 python3 derle_kart11.py paket_ku paket_son $TIDL_TOOLS_PATH
#    paket_son/ içeriği repodaki model/ klasörüne karşılık gelir
#    (Windows'ta git archive/zip ile taşırken artifacts/*.txt CRLF olursa kart çöker; WSL'de tar kullanın)
```

Eğitim verisi lisansı gereği repoda yoktur; ayrıntılar ana README'nin "Model" başlığında.
