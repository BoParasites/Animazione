#!/usr/bin/env bash
# Monta i fotogrammi di Blender (blender/anima.py) e i testi (regia.js --testi) nei due MP4.
#   ./monta.sh cartella_fotogrammi cartella_testi
# Il rumore di scansione è già nei fotogrammi (path tracing senza denoiser).
set -euo pipefail
F=${1:?cartella fotogrammi}; T=${2:?cartella testi}
QUI=$(cd "$(dirname "$0")" && pwd)
GRANA="null"
ffmpeg -v error -y -framerate 30 -i "$F/f%04d.png" -framerate 30 -i "$T/t%04d.png" \
  -filter_complex "[0]$GRANA[b];[b][1]overlay=format=auto" \
  -c:v libx264 -preset slow -crf 16 -pix_fmt yuv420p -movflags +faststart "$QUI/scolici_taenia.mp4"
ffmpeg -v error -y -framerate 30 -i "$F/f%04d.png" -vf "$GRANA" \
  -c:v libx264 -preset slow -crf 16 -pix_fmt yuv420p -movflags +faststart "$QUI/scolici_taenia_senza_testi.mp4"
echo "scritti scolici_taenia.mp4 e scolici_taenia_senza_testi.mp4"
