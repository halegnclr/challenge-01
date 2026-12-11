# ek-veri/

Test setine (`test-seti/`) girmeyen, **etiketsiz** ek örnekler ve modelin bunlarda seçtiği iniş noktaları. Etiket (maske) olmadığı için burada mIoU hesaplanmaz; `olcum/calistir.py` ve `degerlendir.sh` bu klasörü kullanmaz.

- `goruntuler/`: 100 kare (`ek_001.jpg` ... `ek_100.jpg`). 62 fotoğraf, `test-seti/` ile aynı kaynaktan (takım üyeleri ve arkadaşlarının Aralık 2026'da bina pencere ve balkonlarından çektiği fotoğraflar) ve 38 kare 7 drone videosundan. Gizlilik için uzun kenar en fazla 1280 piksele küçültüldü ve kamera bilgileri (EXIF) silindi; dükkân ya da apartman tabelası okunan 5 fotoğraf eklenmedi. Yapay zekâyla iyileştirilmiş görüntü yoktur. Hiçbiri eğitimde kullanılmadı.
- `inis_sonuclari.csv`: her kare için modelin iniş noktası (`x`, `y`, `yaricap`, bu klasördeki görüntü boyutunda piksel) ve gözle kontrol sonucu (`gozle_karar`).
- `inis_kontrol/`: kırmızı daire = modelin seçtiği iniş noktası; kare numarasının yanında gözle kontrol sonucu.

## Gözle kontrol nasıl yapıldı

Etiket olmadığı için her karede seçilen daire fotoğraf üzerinde gözle incelendi:

- `dogru`: dairenin tamamı düz zemin ya da çim üzerinde, engel yok.
- `yanlis`: daire pervaz, duvar, çatı, balkon gibi inilemeyecek bir yüzeyde ya da uzak/puslu bir alanda.
- `belirsiz`: görüntüden karar verilemedi (çoğunlukla gece ve çok karanlık).
- `nokta_yok`: model güvenli nokta bulamadı.

Bu bir **gözle değerlendirmedir, ölçüm değildir**: piksel düzeyinde etiketli `test-seti/` sonucunun (iniş dairesi tamamen güvenli: 27 karenin 20'si) yerine geçmez, onu tamamlar.

## Sonuç

| | Fotoğraf (62) | Drone video karesi (38) |
|---|---|---|
| Nokta bulundu | 57 | 38 |
| Daire gözle doğru yerde | 37 (bulunanların %65'i) | 38 (%100) |
| Daire yanlış yerde | 16 (%28) | 0 |
| Belirsiz | 4 | 0 |
| Nokta bulunamadı | 5 | 0 |

Yanlışların neredeyse hepsi aynı türden: kameraya çok yakın pervaz, duvar ve çatı gibi düz gri yüzeyler zemin sanılıyor. Bu, fotoğrafların drone'dan değil bina pencerelerinden çekilmesinden kaynaklanıyor; gerçek bir drone'un kadrajında bina pervazı olmaz. Drone video karelerinde dairenin hepsi açık tarla ya da boş arazi üzerinde. Not: 38 video karesi yalnızca 7 videodan alındığı için birbirine çok benzer; bu %100'ü 38 bağımsız deneme gibi okumamak gerekir.
