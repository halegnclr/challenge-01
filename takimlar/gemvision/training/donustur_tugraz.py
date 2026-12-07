"""
TU Graz Semantic Drone Dataset (v1.1 zip) -> proje sınıfları + COCO (ModelMaker)

Ne yapar?
  1) Zip'i açmadan içinden görüntü ve RGB maskeleri okur.
  2) Her RGB rengini class_mapping.json'a göre yeni sınıf numarasına çevirir
     (0 düz zemin, 1 çim, 2 bitki örtüsü, 3 su, 4 yapı/engel, 5 canlı+araç, 255 yok say).
  3) Görüntüyü ve maskeyi küçültür (maske: en yakın komşu, renkler karışmasın diye).
  4) Çıktı:
       <cikti>/images/000.jpg               küçültülmüş görüntü
       <cikti>/masks/000.png                tek kanallı 8 bit maske (değer = sınıf, 255 = yok say)
       <cikti>/annotations/instances.json   COCO (tüm görüntüler)
       <cikti>/annotations/instances_train.json, instances_val.json  (bizim ayırdığımız bölme)

Bölme: modelimiz 318 eğitim / 82 doğrulama görüntüsüyle eğitildi. Doğrulama görüntülerinin
adları bolme_dogrulama.txt dosyasındadır (eğitimdekiler bolme_egitim.txt) ve betik bu listeyi
varsayılan olarak kullanır; böylece aynı bölme yeniden üretilir. Liste yoksa ya da
--dogrulama-listesi "" verilirse son %20'lik ardışık blok doğrulamaya ayrılır.

Kullanım (training/ klasöründen):
  python donustur_tugraz.py --zip semantic_drone_dataset.zip --esleme class_mapping.json --cikti ~/data/tugraz_coco
  (deneme için: --limit 3)

Gereken paketler: numpy, Pillow
"""
import argparse
import io
import json
import os
import zipfile

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # 24 MP görüntülerde Pillow uyarısını kapat

BURASI = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = "semantic_drone_dataset/training_set/images/"
MASK_DIR = "semantic_drone_dataset/training_set/gt/semantic/label_images/"


# ---------------------------------------------------------------- 1) eşleme
def renk_tablosu_olustur(esleme_yolu):
    """RGB rengi -> yeni sınıf numarası için arama tablosu (LUT) kurar.

    Rengi tek bir tamsayıya çeviriyoruz: kod = R*65536 + G*256 + B.
    2^24 elemanlı bir dizi (16 MB) her olası renge bir sınıf numarası tutar.
    Tabloda olmayan renkler 255 (yok say) kalır.
    """
    with open(esleme_yolu, encoding="utf-8") as f:
        cfg = json.load(f)
    lut = np.full(2 ** 24, 255, dtype=np.uint8)
    for s in cfg["source_classes"]:
        r, g, b = s["rgb"]
        lut[(r << 16) | (g << 8) | b] = s["new_id"]
    siniflar = {int(k): v for k, v in cfg["new_classes"].items()}
    return lut, siniflar, cfg


def rgb_maskeyi_cevir(rgb, lut, bilinen_kodlar):
    """(H, W, 3) RGB maske -> (H, W) sınıf maskesi. Bilinmeyen renk sayısını da döner."""
    kod = (rgb[..., 0].astype(np.uint32) << 16) | (rgb[..., 1].astype(np.uint32) << 8) | rgb[..., 2]
    bilinmeyen = int((~np.isin(kod, bilinen_kodlar)).sum())
    return lut[kod], bilinmeyen


# ---------------------------------------------------------------- 2) boyut
def yeni_boyut(w, h, uzun_kenar):
    """En boy oranını koruyarak uzun kenarı `uzun_kenar` piksele indirir."""
    if max(w, h) <= uzun_kenar:
        return w, h
    olcek = uzun_kenar / max(w, h)
    return round(w * olcek), round(h * olcek)


# ---------------------------------------------------------------- 3) COCO RLE
def ikili_maske_rle(ikili):
    """İkili maskeyi COCO 'sıkıştırılmamış RLE' biçimine çevirir.

    COCO kuralı: pikseller SÜTUN SÜTUN (Fortran sırası) okunur, sayım 0'larla başlar.
    Örn. [0,0,1,1,1,0] -> counts [2,3,1]
    Poligon yerine RLE kullanıyoruz çünkü maskedeki delikleri (çatı içindeki
    avlu gibi) kayıpsız saklar.
    """
    duz = ikili.flatten(order="F").astype(np.uint8)
    degisim = np.flatnonzero(np.diff(duz)) + 1           # değerin değiştiği noktalar
    sinirlar = np.concatenate([[0], degisim, [duz.size]])
    counts = np.diff(sinirlar).tolist()
    if duz[0] == 1:                                       # 1 ile başlıyorsa önce 0 uzunluklu koşu
        counts = [0] + counts
    return {"counts": counts, "size": [int(ikili.shape[0]), int(ikili.shape[1])]}


def bbox_hesapla(ikili):
    ys, xs = np.nonzero(ikili)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    return [int(x0), int(y0), int(x1 - x0 + 1), int(y1 - y0 + 1)]


# ---------------------------------------------------------------- 4) ana akış
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--esleme", default=os.path.join(BURASI, "class_mapping.json"), help="class_mapping.json")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--uzun-kenar", type=int, default=1536, help="küçültme sonrası uzun kenar (px)")
    ap.add_argument("--val-orani", type=float, default=0.2, help="liste yoksa: son blokta doğrulama oranı")
    ap.add_argument("--dogrulama-listesi", default=os.path.join(BURASI, "bolme_dogrulama.txt"),
                    help="doğrulama görüntü adları (uzantısız, satır başına bir ad); \"\" = ardışık blok")
    ap.add_argument("--limit", type=int, default=None, help="deneme için ilk N görüntü")
    args = ap.parse_args()

    lut, siniflar, cfg = renk_tablosu_olustur(args.esleme)
    bilinen_kodlar = np.array([(r << 16) | (g << 8) | b for r, g, b in (s["rgb"] for s in cfg["source_classes"])],
                              dtype=np.uint32)

    for alt in ("images", "masks", "annotations"):
        os.makedirs(os.path.join(args.cikti, alt), exist_ok=True)

    # COCO kategori id'leri 1'den başlar: yeni_id 0 -> kategori 1 ... yeni_id 4 -> kategori 5
    categories = [{"id": k + 1, "name": v, "supercategory": v} for k, v in sorted(siniflar.items())]

    z = zipfile.ZipFile(args.zip)
    adlar = sorted(n for n in z.namelist() if n.startswith(IMG_DIR) and n.lower().endswith(".jpg"))
    if args.limit:
        adlar = adlar[: args.limit]

    images, annotations = [], []
    ann_id = 1
    toplam_bilinmeyen = 0
    for img_id, img_ad in enumerate(adlar, start=1):
        kok = os.path.splitext(os.path.basename(img_ad))[0]          # "000"
        maske_ad = f"{MASK_DIR}{kok}.png"

        img = Image.open(io.BytesIO(z.read(img_ad))).convert("RGB")
        rgb = Image.open(io.BytesIO(z.read(maske_ad))).convert("RGB")
        assert img.size == rgb.size, f"{kok}: görüntü ve maske boyutu farklı"

        # Küçült: görüntü yumuşak (LANCZOS), maske en yakın komşu (NEAREST)
        w, h = yeni_boyut(*img.size, args.uzun_kenar)
        img = img.resize((w, h), Image.LANCZOS)
        rgb = rgb.resize((w, h), Image.NEAREST)

        sinif_maske, bilinmeyen = rgb_maskeyi_cevir(np.array(rgb), lut, bilinen_kodlar)
        toplam_bilinmeyen += bilinmeyen

        img.save(os.path.join(args.cikti, "images", f"{kok}.jpg"), quality=95)
        Image.fromarray(sinif_maske, mode="L").save(os.path.join(args.cikti, "masks", f"{kok}.png"))

        images.append({"id": img_id, "file_name": f"{kok}.jpg", "width": w, "height": h})

        # Her görüntüde, var olan her sınıf için TEK bir anotasyon (semantik segmentasyon)
        for yeni_id in sorted(siniflar):
            ikili = sinif_maske == yeni_id
            alan = int(ikili.sum())
            if alan == 0:
                continue
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": yeni_id + 1,
                "segmentation": ikili_maske_rle(ikili),
                "area": alan,
                "bbox": bbox_hesapla(ikili),
                "iscrowd": 0,
            })
            ann_id += 1
        print(f"[{img_id}/{len(adlar)}] {kok}  {w}x{h}", flush=True)

    def coco_yaz(dosya, secili_imgs):
        ids = {im["id"] for im in secili_imgs}
        veri = {
            "info": {"description": "TU Graz Semantic Drone Dataset -> T3 iniş alanı sınıfları",
                     "note": "Kaynak: www.dronedataset.icg.tugraz.at (yeniden dağıtılamaz)"},
            "images": secili_imgs,
            "categories": categories,
            "annotations": [a for a in annotations if a["image_id"] in ids],
        }
        with open(os.path.join(args.cikti, "annotations", dosya), "w", encoding="utf-8") as f:
            json.dump(veri, f)

    # Bölme: rastgele değil, ardışık blok. Ardışık kareler birbirine çok benzer;
    # rastgele bölünce doğrulama skoru olduğundan iyi görünür.
    coco_yaz("instances.json", images)
    if args.dogrulama_listesi and os.path.exists(args.dogrulama_listesi):
        with open(args.dogrulama_listesi, encoding="utf-8") as f:
            val_adlar = {s.strip() for s in f if s.strip()}
        val = [im for im in images if os.path.splitext(im["file_name"])[0] in val_adlar]
        egitim = [im for im in images if os.path.splitext(im["file_name"])[0] not in val_adlar]
        print(f"Bölme listeden: {len(egitim)} eğitim, {len(val)} doğrulama ({args.dogrulama_listesi})")
    else:
        n_val = max(1, round(len(images) * args.val_orani)) if len(images) > 1 else 0
        egitim, val = images[: len(images) - n_val], images[len(images) - n_val:]
    coco_yaz("instances_train.json", egitim)
    coco_yaz("instances_val.json", val)

    print(f"Bitti: {len(images)} görüntü, {len(annotations)} anotasyon, "
          f"tabloda olmayan renkli piksel: {toplam_bilinmeyen}")


if __name__ == "__main__":
    main()
