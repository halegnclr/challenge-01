# TensorLab kurulum notları (WSL2, doğrudan kurulum)

Hedef: Windows + WSL2 Ubuntu 22.04 üzerinde T3 edgeai-tensorlab (ModelMaker + TIDL 11.0 araçları), eğitim RTX GPU'da.

## 1. WSL2 + Ubuntu
```powershell
wsl --install -d Ubuntu-22.04      # PowerShell (Yönetici)
```
Ubuntu içine NVIDIA sürücüsü KURMA; Windows sürücüsü yeterli. `nvidia-smi` Ubuntu içinde GPU'yu göstermeli.

## 2. Hazırlık (Ubuntu terminali)
```bash
cd ~
sudo apt update && sudo apt install -y git curl build-essential python3-venv python3-pip python3-dev libjpeg-dev zlib1g-dev protobuf-compiler graphviz graphviz-dev
git clone https://github.com/t3gemstone/edgeai-tensorlab.git
```
Çalışma dosyaları `~` altında olmalı, `/mnt/c` altında değil (çok yavaş).

## 3. Kurulum
```bash
python3 -m venv ~/.venv/edgeai
source ~/.venv/edgeai/bin/activate
export TIDL_TOOLS_VERSION=11.0
cd ~/edgeai-tensorlab/edgeai-modelmaker
pip3 install --no-input --upgrade pip==24.2 setuptools==73.0.0
./setup_cpu.sh 2>&1 | tee ~/kurulum.log
```

## 4. Bilinen sorunlar ve düzeltmeler (sırayla uygula)

### 4.1 PyTorch CPU sürümü kuruluyor
`setup_cpu.sh` alt klasörlerde de setup_cpu.sh çağırıyor → `torch 2.4.0+cpu`.
```bash
pip install --force-reinstall torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
pip install --force-reinstall --no-deps torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu124
pip install filelock==3.14.0          # openxlab uyumu
pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # 2.4.0+cu124 True
```

### 4.2 TIDL araçları inmiyor (ARM gcc arşivi açılamıyor)
`download-tidl-tools`, arm-gnu-toolchain arşivini Python `tarfile(filter='data')` ile açarken çöküyor → AM67A araçları ve onnxruntime_tidl kurulmuyor, yerine sıradan onnxruntime geliyor. Derleme sessizce CPU'ya düşüyor ("SUCCESS" yazsa bile `artifacts/` boş).
```bash
cd ~/edgeai-tensorlab/edgeai-benchmark/tools/tidl_tools_package
rm -rf arm-gnu-toolchain-13.2.Rel1-x86_64-aarch64-none-linux-gnu
tar xf arm-gnu-toolchain-13.2.rel1-x86_64-aarch64-none-linux-gnu.tar.xz
export TIDL_TOOLS_VERSION=11.0
download-tidl-tools 2>&1 | tee ~/tidl_indir.log
```
AM62A için 404 hatası ve mmdeploy/protobuf uyarısı zararsız.

### 4.3 onnxruntime ile onnxruntime-tidl karışıyor
TI betiğinin "onnxruntime'ı kaldır" adımı paket kuruluysa hiçbir şey yapmıyor. İkisi üst üste kuruluyor.
```bash
pip uninstall -y onnxruntime onnxruntime-tidl
pip uninstall -y onnxruntime onnxruntime-tidl
pip install --no-deps https://software-dl.ti.com/jacinto7/esd/tidl-tools/11_00_08_00/OSRT_TOOLS/X86_64_LINUX/UBUNTU_22_04/onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl
export TIDL_TOOLS_PATH=~/edgeai-tensorlab/edgeai-benchmark/tools/tidl_tools_package/AM67A/tidl_tools
export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH
python -c "import onnxruntime as o; print(o.__version__, o.get_available_providers())"
# Beklenen: 1.15.0 ['TIDLExecutionProvider', 'TIDLCompilationProvider', 'CPUExecutionProvider']
```
Not: `pip install` ile onnxruntime'a bağımlı yeni bir paket kurulursa sorun geri gelebilir; her kurulumdan sonra bu kontrolü tekrarla.

### 4.4 ModelMaker: `min_object_size` hatası (segmentasyon, with_background_class=False)
`edgeai-benchmark/edgeai_benchmark/datasets/modelmaker_datasets.py` içinde değişken tanımlanmadan kullanılıyor.
```bash
F=~/edgeai-tensorlab/edgeai-benchmark/edgeai_benchmark/datasets/modelmaker_datasets.py
cp "$F" "$F.yedek"
sed -i '/super().__init__(num_classes=num_classes, num_frames=num_frames, name=name, \*\*kwargs)/a\        self.min_object_size = min_object_size' "$F"
```

## 5. Veri ve deneme çalıştırması
```bash
mkdir -p ~/data
cp -r "/mnt/c/T3- Edge AI- Gamestone/Data/tugraz_coco" ~/data/
cp "/mnt/c/T3- Edge AI- Gamestone/config/config_segmentation_drone.yaml" ~/edgeai-tensorlab/configs/
source ~/.venv/edgeai/bin/activate
cd ~/edgeai-tensorlab/edgeai-modelmaker
./run_modelmaker.sh AM67A ../configs/config_segmentation_drone.yaml 2>&1 | tee ~/deneme.log
```
Kontrol: `compilation/work/ss-8710/artifacts/` dolu olmalı; `run.log` içinde "Unknown Provider Type" geçmemeli.
Not: ModelMaker veriyi rastgele %80/%20 böler ve `annotations/instances_train/val.json` dosyalarının üzerine yazar.

## 6. Uzun eğitim (2026-12-07)
- `scripts/gece_egitimi.sh` (WSL'de `bash ~/gece/gece_egitimi.sh`): 2 deney × 50 epoch → ModelMaker derleme → `derle_kart11.py` (TIDL 11_00_06) → 82 val görüntüsünde mIoU. Özet: `~/gece/ozet.txt`, `logs/gece_ozet.txt`.
- Ayar: `config/config_segmentation_drone_e50.yaml` (`dataset.enable: False` → bölme korunur).
- Kod yamaları (yedekler `.yedek`): `edgeai-tensorvision/edgeai_tensorvision/xengine/train_pixel2pixel.py` (`SINIF_AGIRLIK="w0,..,w5"` ortam değişkeni = sınıf ağırlıkları), `edgeai-modelmaker/.../training/edgeai_tensorvision/segmentation.py` (`EGITIM_EK_ARGS` = ek eğitim argümanları).
