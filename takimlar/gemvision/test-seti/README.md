# test-seti/

Jüri Heyeti'nin modeli test etmesi için test verisi ([Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats), semantik segmentasyon).

- `siniflar.txt`: 6 sınıf, maske değerleriyle aynı sırada (0 düz zemin ... 5 canlı/araç).
- `goruntuler/`: 30 görüntü (`test_001.jpg` ... `test_030.jpg`).
- `maskeler/`: aynı adlı tek kanallı 8-bit PNG maskeler; piksel değeri sınıf numarası, 255 yok sayılır.

Bu görüntüler eğitimde kullanılmamıştır ve TU Graz veri setinden değildir.

**Kaynak:** Takım üyeleri ve arkadaşlarının Aralık 2026'da çektiği fotoğraflardan oluşur. 26 kare, bina pencere ve balkonlarından tepeye yakın açıyla çekilmiştir. Bunlar gündüz, gece, kar ve hareket bulanıklığı içeren karelerdir. 4 kare ise drone videolarından alınmıştır (eğik açı). Görüntüler telefonla çekilip WhatsApp üzerinden toplandığı için sıkıştırılmıştır. Yapay zekâyla netleştirilmiş ya da iyileştirilmiş görüntü kullanılmamıştır.

**Seçim:** Toplanan yaklaşık 170 fotoğraf ve video karesi bulanıklık, kopya ve bakış açısı açısından elendi. Kalan 135 kareden çeşitliliği kapsayan 30 kare seçildi. Bunlara modelin zorlandığı kareler de bilerek dahil edildi.

**Etiketleme:** Modelin tahmin maskesi ön etiket olarak kullanıldı. Her kare, piksel düzeyinde elle düzeltildi. Emin olunamayan bölgeler 255 (yok say) bırakıldı.
