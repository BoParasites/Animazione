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

## Fase 2 – Blender
- `blender/nurse_cell_blender.py` ricostruisce la stessa scena (stesse costanti) con materiali Cycles:
  collagene a trasmissione, citoplasma volumetrico, larva con subsurface, globuli rossi su Follow Path.
- In Blender: Scripting → apri lo script → Run Script. Oppure:
  `blender -b -P blender/nurse_cell_blender.py -- --save nurse_cell.blend`
- Lo script **non è ancora stato eseguito**: va provato e rifinito in Blender.

Semplificazioni note: striature muscolari e annulazioni della cuticola sono stilizzate (non in scala);
nuclei, stichociti e capillari sono disposti a mano/a caso, non da dati morfometrici.
