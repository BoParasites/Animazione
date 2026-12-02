# Nurse cell (Trichinella spiralis)

Larva L1 avvolta a spirale dentro la nurse cell, nella fibra muscolare striata, con capsula di
collagene e rete di capillari. Ispirata alla classica immagine in DIC, ricostruita in 3D.
Unità di scena: 1 = 10 µm (capsula ~500 × 280 µm, larva ~1 mm × 30 µm).
- Anteprime three.js (fase 1): animazione ciclica di 60 s, movimenti lenti.
- Blender (fase 2): sequenza di 20 s in cui la larva fa qualcosa (vedi sotto).

## Fase 1 – anteprima (three.js)
- `index.html`: apri con un server locale (`npx serve .` o `python3 -m http.server`) – usa `vendor/three.module.min.js`.
- `node render_video.js 60 30 nurse_cell.mp4` → video 1920×1080 (Playwright + ffmpeg).
- `node render_video.js preview 0,15,30` → fotogrammi PNG di controllo.

- `realistic.html`: versione PBR (trasmissione, AgX, profondità di campo) per avvicinarsi al look di Cycles.
  Video: `PAGE=realistic.html W=1280 H=720 node render_video.js 20 30 out.mp4` (~10 s/frame in software).

## Fase 2 – Blender (Cycles)
- `blender/nurse_cell_blender.py` ricostruisce la scena di `realistic.html` (stesse costanti):
  fascio di fibre con subsurface e striature, capsula di collagene con IOR relativo al tessuto (1.05) e
  leggera torbidità, citoplasma con volume granulare (la velatura), larva con annulazioni (senza bande),
  rete capillare a maglia irregolare sulla capsula (anastomosi, niente rami ciechi) con colonne di globuli
  rossi biconcavi animati a keyframe, luci sole morbide, DOF.
- Sequenza di 20 s (600 fotogrammi a 30 fps):
  - 0–3 s: riposo.
  - 3–6 s: la larva si risveglia, con onde di contrazione dalla testa alla coda.
  - 5–15 s: scivola lungo la propria spirale con la testa in avanti, per circa 65°.
  - 6,5–9 s: solleva la testa sopra la spirale.
  - 8,5–14,5 s: piega la testa verso il centro e la fa ondeggiare.
  - 13,5–17,5 s: riabbassa la testa e torna a riposo.

  La camera parte dall'inquadratura della clip da 10 s e si avvicina, spostandosi verso il lato della testa.
  L'ampiezza dei movimenti è una scelta di regia: non ho trovato misure di quanto si muova la larva dentro
  la capsula. Lo script controlla la geometria: le onde spostano i punti perpendicolarmente al giro
  adiacente, quindi i giri non si compenetrano, e i nuclei vengono spostati fuori dal volume che la larva
  attraversa e tenuti interamente dentro il citoplasma.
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
  per cui senza questa imbottitura il moto partirebbe da fermo e poi accelererebbe nei primi fotogrammi.
- `blender/nurse_cell_cycles_20s.mp4`: la sequenza di 20 s descritta sopra, 768×432, 24 campioni con
  denoising. Fatta a blocchi di 50–75 fotogrammi, per tenere ogni processo sotto le 2 ore:
  `python3 nurse_cell_blender.py -- --samples 24 --res 40 --render /percorso/f_ --fstart 1 --fend 75`
  `ffmpeg -framerate 30 -i /percorso/f_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 18 -preset slow -g 600 -movflags +faststart nurse_cell_cycles_20s.mp4`
  `-g 600` lascia un solo fotogramma chiave. Con il valore predefinito (250) x264 ne mette altri ai
  fotogrammi 251 e 501, e lì la differenza tra un fotogramma e il successivo quasi raddoppia (un piccolo scatto).
- `blender/nurse_cell_cycles_10s.mp4`: clip Cycles di 10 s della versione precedente (loop tranquillo di
  60 s, prima dell'azione della larva), 768×432, 24 campioni con denoising. Fatta a blocchi da 100 fotogrammi:
  `python3 nurse_cell_blender.py -- --samples 24 --res 40 --render /percorso/f_ --fstart 1 --fend 100`
  `ffmpeg -framerate 30 -i /percorso/f_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 18 -preset slow nurse_cell_cycles_10s.mp4`
  (codificata senza `-g`: ha il piccolo scatto al fotogramma 251).
- Tempi su CPU a 4 core (container senza GPU), 768×432 con 24 campioni: ~50 s/fotogramma per la clip da
  10 s, 72–91 s/fotogramma per la sequenza da 20 s (di più quando la camera è vicina), 13,6 ore in tutto.
  La differenza dipende soprattutto dal container: rifatti sulla stessa macchina della sequenza da 20 s,
  i primi fotogrammi della clip da 10 s prendono ~66 s l'uno (contro ~72 s della scena nuova). In più ~2 min
  per il primo fotogramma di ogni processo; ~15 min/fotogramma a 1920×1080 con 64 campioni (primo container).
  La sequenza in Full HD va fatta su una GPU.
- Su GPU: aggiungere `--gpu` (Metal su Mac, OptiX/CUDA/HIP altrove; se non trova una GPU usa la CPU e lo
  scrive). Su Mac, dalla cartella del repository:
  `/Applications/Blender.app/Contents/MacOS/Blender -b -P nurse_cell/blender/nurse_cell_blender.py -- --gpu --samples 64 --still 361 --out /percorso/prova.png`
  (un fotogramma di prova, per misurare il tempo), poi
  `/Applications/Blender.app/Contents/MacOS/Blender -b -P nurse_cell/blender/nurse_cell_blender.py -- --gpu --samples 64 --render /percorso/f_`
  Il render si può interrompere e riprendere con `--fstart`.
- `blender/anteprime/`: fotogrammi renderizzati in Cycles.

Semplificazioni note: le striature sono a scala approssimata; nuclei e capillari sono disposti
a mano/a caso, non da dati morfometrici.
