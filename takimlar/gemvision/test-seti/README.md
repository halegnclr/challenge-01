# test-seti/

Jüri Heyeti'nin modeli test etmesi için test verisi ([Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats), semantik segmentasyon).

- `siniflar.txt`: 6 sınıf, maske değerleriyle aynı sırada (0 düz zemin ... 5 canlı/araç).
- `goruntuler/`: drone görüntüleri (`ornek_001.jpg`, ...). TODO
- `maskeler/`: aynı adlı tek kanallı 8-bit PNG maskeler; piksel değeri sınıf numarası, 255 yok sayılır. TODO

Bu görüntüler eğitimde kullanılmamıştır ve TU Graz veri setinden değildir. TODO: kaynağını ve nasıl etiketlendiğini yazın.
