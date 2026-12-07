#!/usr/bin/env bash
# GemVision değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe çalıştırır.
# Internet gerekmez. Ortam değişkenleri: TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI
set -euo pipefail

cd "${TAKIM_DIZINI:-$(dirname "$0")}"

python3 src/degerlendir.py \
  --model-dizini model \
  --test-seti "${TEST_SETI:-test-seti}" \
  --cikti "${CIKTI_DIZINI:-cikti}"
