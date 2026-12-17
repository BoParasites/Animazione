#!/usr/bin/env bash
# Render completo, a prova di interruzioni: rilancia scena.py finché tutti gli strati non ci sono,
# poi compone le dissolvenze, applica il filtro temporale e codifica.
# Lancio staccato: (setsid nohup ./render.sh PYTHON < /dev/null > out/render.log 2>&1 &)
set -u
cd "$(dirname "$0")"
PY=${1:-python3}
mkdir -p out
until grep -q 'STRATI COMPLETI' out/scena.log 2>/dev/null; do
  "$PY" scena.py --regia > out/scena.log 2>&1 || sleep 5
done
"$PY" monta.py
"$PY" denoise_temporale.py out/fotogrammi out/fotogrammi_dn
ffmpeg -y -loglevel error -framerate 24 -i out/fotogrammi_dn/%04d.png -vf format=yuv420p -c:v libx264 -preset slow -crf 19 -tune film -movflags +faststart ../confronto_scolici.mp4
echo VIDEO PRONTO
