#!/bin/sh
# Rigenera la copertina. Uso: ./render.sh [scala]   (scala 2 = 2560x1440 interno)
set -e
cd "$(dirname "$0")"
K=${K:-0.85,0.45,-0.10}     # direzione della luce principale (x = lato esterno)
F=${F:-0.50,0.10,0.85}     # luce di riempimento
SC=${1:-2}
W=$((1280 * SC)); H=$((720 * SC))
TMP=${TMPDIR:-/tmp}
gcc -O3 -march=native -ffast-math -fopenmp -o "$TMP/scolice" scolice.c -lm
"$TMP/scolice" solium "$W" "$H" "$TMP/solium.bin" "$K" "$F"
"$TMP/scolice" saginata "$W" "$H" "$TMP/saginata.bin" "$K" "$F"
python3 componi.py "$TMP/solium.bin" "$TMP/saginata.bin" --out "${OUT:-copertina_tenia.png}" ${EXTRA:-}
