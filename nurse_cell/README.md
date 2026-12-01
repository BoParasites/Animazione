# Nurse cell (Trichinella spiralis)

Larva L1 avvolta a spirale dentro la nurse cell, nella fibra muscolare striata, con capsula di
collagene e rete di capillari. Ispirata alla classica immagine in DIC, ricostruita in 3D.
Unità di scena: 1 = 10 µm (capsula ~500 × 280 µm, larva ~1 mm × 30 µm). Animazione ciclica di 60 s,
movimenti lenti: leggero scivolamento della larva, onda appena percettibile, flusso nei capillari,
oscillazione della camera.

## Fase 1 – anteprima (three.js)
- `index.html`: apri con un server locale (`npx serve .` o `python3 -m http.server`) – usa `vendor/three.module.min.js`.
- `node render_video.js 60 30 nurse_cell.mp4` → video 1920×1080 (Playwright + ffmpeg).
- `node render_video.js preview 0,15,30` → fotogrammi PNG di controllo.

- `realistic.html`: versione PBR (trasmissione, AgX, profondità di campo) per avvicinarsi al look di Cycles.
  Video: `PAGE=realistic.html W=1280 H=720 node render_video.js 20 30 out.mp4` (~10 s/frame in software).

## Fase 2 – Blender (Cycles)
- `blender/nurse_cell_blender.py` ricostruisce la scena di `realistic.html` (stesse costanti e animazione):
  fascio di fibre con subsurface e striature, capsula di collagene con IOR relativo al tessuto (1.05) e
  leggera torbidità, citoplasma con volume granulare (la velatura), larva con annulazioni (senza bande),
  rete capillare a maglia irregolare sulla capsula (anastomosi, niente rami ciechi) con colonne di globuli
  rossi biconcavi animati a keyframe, luci sole morbide, DOF.
- Testato con Blender 5.3 (modulo `bpy`). In Blender: Scripting → apri lo script → Run Script. Da terminale:
  `blender -b -P blender/nurse_cell_blender.py -- --save nurse_cell.blend`
  `blender -b -P blender/nurse_cell_blender.py -- --samples 64 --still 1351 --out frame.png`
  `blender -b -P blender/nurse_cell_blender.py -- --render //render/frame_`
  (con il modulo `bpy` installato via pip: `python3 nurse_cell_blender.py -- …` con le stesse opzioni;
  `--fstart`/`--fend` limitano l'intervallo di `--render`, `--res` è la percentuale di risoluzione).
- Capsula, citoplasma e capillari non proiettano ombre (`visible_shadow = False`): senza caustiche la luce
  non attraverserebbe i gusci rifrangenti e l'interno resterebbe buio.
- Le chiavi d'animazione cominciano 3 chiavi prima del fotogramma 1 e finiscono 3 dopo l'ultimo
  (`KEY_PAD`): Blender appiattisce le maniglie delle chiavi estreme e l'effetto si propaga a quelle vicine,
  per cui senza questa imbottitura il moto ripartirebbe da fermo a ogni giro del loop.
- `blender/nurse_cell_cycles_10s.mp4`: clip Cycles di 10 s (fotogrammi 1–300 del loop di 60 s, quindi
  non è a ciclo chiuso), 768×432, 24 campioni con denoising. Fatta a blocchi da 100 fotogrammi:
  `python3 nurse_cell_blender.py -- --samples 24 --res 40 --render /percorso/f_ --fstart 1 --fend 100`
  `ffmpeg -framerate 30 -i /percorso/f_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 18 -preset slow nurse_cell_cycles_10s.mp4`
- Tempi su CPU a 4 core (container senza GPU): ~49 s/fotogramma a 768×432 con 24 campioni, più ~2 min di
  preparazione della scena per processo; ~15 min/fotogramma a 1920×1080 con 64 campioni. Il loop
  completo in Full HD va fatto su una GPU.
- `blender/anteprime/`: fotogrammi renderizzati in Cycles.

Semplificazioni note: le striature sono a scala approssimata; nuclei e capillari sono disposti
a mano/a caso, non da dati morfometrici.
