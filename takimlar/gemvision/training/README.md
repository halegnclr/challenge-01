# training/

Modeli eğitmek ve hızlandırıcı için derlemek için kullanılan dosyalar. Bunlar kartta değil, bilgisayarda (Windows + WSL2 Ubuntu 22.04, NVIDIA GPU, T3/TI edgeai-tensorlab ModelMaker) çalışır.

- `donustur_tugraz.py`: TU Graz Semantic Drone Dataset'in 24 sınıfını 6 iniş sınıfına eşler ve veriyi ModelMaker'ın beklediği COCO biçimine dönüştürür.
- `config_segmentation_drone.yaml`: ModelMaker eğitim ve derleme ayarları (model, giriş boyutu, epoch vb.).
- `derle_kart11.py`: Eğitilen ONNX modelini kartın SDK'sına (11_00_00) uygun TIDL araçlarıyla (11_00_06_00) 8-bit derler. `model/` klasöründeki çalışan paket bu betikle üretildi.

Eğitim verisi lisansı gereği repoda yoktur; ayrıntılar ana README'nin "Model" başlığında.
