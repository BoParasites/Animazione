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
  leggera torbidità, citoplasma con volume granulare (la velatura), larva con stichociti e annulazioni,
  globuli rossi biconcavi su Follow Path, luci sole morbide, DOF.
- Testato con Blender 5.3 (modulo `bpy`). In Blender: Scripting → apri lo script → Run Script. Da terminale:
  `blender -b -P blender/nurse_cell_blender.py -- --save nurse_cell.blend`
  `blender -b -P blender/nurse_cell_blender.py -- --samples 64 --still 1351 --out frame.png`
  `blender -b -P blender/nurse_cell_blender.py -- --render //render/frame_`
- Capsula, citoplasma e capillari non proiettano ombre (`visible_shadow = False`): senza caustiche la luce
  non attraverserebbe i gusci rifrangenti e l'interno resterebbe buio.
- Tempi su CPU a 4 core (container senza GPU): ~75 s/fotogramma a 960×540 con 32 campioni.
  Su una GPU il video completo è fattibile; qui no.
- `blender/anteprime/`: fotogrammi renderizzati in Cycles.

Semplificazioni note: le striature sono a scala approssimata; nuclei, stichociti e capillari sono disposti
a mano/a caso, non da dati morfometrici.
