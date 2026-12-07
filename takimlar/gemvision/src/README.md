# src/

Kart (T3-GEM-O1) üzerinde çalışan kod.

- `kartta_dene.py`: Derlenmiş modeli (`../model/`) TIDL hızlandırıcısıyla çalıştırır, her görüntü için segmentasyon maskesi üretir, süreyi ölçer ve maske klasörü verilirse mIoU hesaplar. `--cpu` ile yalnız CPU karşılaştırması yapılır.
- `canli.py`: Canlı uygulama. Kameradan (ya da video dosyasından) gelen kareleri modelle segmente eder, iniş noktasını seçer, sonucu FPS ile birlikte ekrana çizer ve kaydeder.
- `degerlendir.py`: `test-seti/` üzerinde mIoU, FPS ve gecikme ölçüp `sonuc.json` yazar (`degerlendir.sh` çağırır).
- `inis_noktasi.py`: Segmentasyon maskesinden drone için en güvenli iniş noktasını seçer (numpy + OpenCV).

Kullanım ana README'nin "Kurulum ve çalıştırma" başlığındadır.
