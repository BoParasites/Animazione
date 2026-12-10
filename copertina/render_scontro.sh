#!/bin/sh
# Rigenera la variante "scontro" della copertina (due scolici apice contro apice).
# Uso: ./render_scontro.sh [scala]   (scala 3 = G-buffer 3840x2160, il default)
#      variabili: OUT (file d'uscita), EXTRA (opzioni per componi_scontro.py), TMPDIR;
#      ELEV, FOV, TGTY (camera, vedi scontro.c)
# 4K:  OUT=copertina_scontro_4k.png EXTRA="--size 3840x2160 --work 1.75" ./render_scontro.sh 6
set -e
cd "$(dirname "$0")"
SC=${1:-3}
W=$((1280 * SC)); H=$((720 * SC))
TMP=${TMPDIR:-/tmp}
gcc -O3 -march=native -ffast-math -fopenmp -o "$TMP/scontro" scontro.c -lm
"$TMP/scontro" "$W" "$H" "$TMP/scontro.bin"
python3 componi_scontro.py "$TMP/scontro.bin" --out "${OUT:-copertina_scontro.png}" ${EXTRA:-}
