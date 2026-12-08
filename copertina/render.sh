#!/bin/sh
# Rigenera la copertina in due rese dagli stessi G-buffer:
#   copertina_tenia.png       resa da microscopio confocale (principale)
#   copertina_tenia_foto.png  resa da foto allo stereomicroscopio
# Uso: ./render.sh [scala]   (scala 3 = G-buffer 3840x2160, il default)
#      variabili: OUT, OUT_FOTO (file d'uscita), EXTRA (opzioni per
#      componi.py), TMPDIR; ELEV, FOV, TGTY (camera, vedi scolice.c)
set -e
cd "$(dirname "$0")"
SC=${1:-3}
W=$((1280 * SC)); H=$((720 * SC))
TMP=${TMPDIR:-/tmp}
gcc -O3 -march=native -ffast-math -fopenmp -o "$TMP/scolice" scolice.c -lm
"$TMP/scolice" solium "$W" "$H" "$TMP/solium.bin"
"$TMP/scolice" saginata "$W" "$H" "$TMP/saginata.bin"
python3 componi.py "$TMP/solium.bin" "$TMP/saginata.bin" --out "${OUT:-copertina_tenia.png}" ${EXTRA:-}
python3 componi.py "$TMP/solium.bin" "$TMP/saginata.bin" --stile foto --out "${OUT_FOTO:-copertina_tenia_foto.png}" ${EXTRA:-}
