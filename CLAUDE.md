# Animazione — note per Claude

Animazioni scientifiche di *Schistosoma mansoni*. L'utente scrive in italiano, vuole risposte schiette, niente adulazione, e che si dica chiaramente quando un dato è stimato o non verificato. Il realismo è prioritario: riferimenti = foto SEM della coppia (anche ingrandimenti delle ventose) e una foto SEM colorata per i colori.

## File
- `index.html`, `render_realistico.py`, `cercarie_controluce*.mp4` — progetto precedente: cercarie in acqua, controluce (canvas 2D e renderer Python).
- `schistosoma_coppia.html` — scena Three.js (0.160.0 da jsDelivr): maschio con la femmina nel canale ginecoforo, sfondo nero, 3 softbox (RectAreaLight key/fill/rim). Contiene tutta la geometria e il movimento. Pubblicata anche come artifact: https://claude.ai/artifact/CC2rzrCX4eLqssrNzVrMmC (per ripubblicare: copia senza doctype/html/head/body).
- `render_coppia.mjs` — render WebGL in Chromium headless (anteprime `--stills`, video veloce).
- `export_coppia.mjs` — esporta la geometria di ogni fotogramma (static.json, texture PNG, f0000.bin…) per Cycles.
- `render_cycles.py` — render fotorealistico con Blender Cycles (bpy 5.3 o app Blender; `--device METAL` su Mac).
- `schistosoma_coppia.mp4` — video consegnato (1080p, 30 fps, 20 s).
- `schistosoma_coppia_rotazione.mp4` — stessa animazione con la camera che fa un giro completo attorno alla coppia, in loop perfetto (export con `--query "loop&spin=1"`).

## Pipeline
```bash
npm i three@0.160.0 playwright          # node_modules è in .gitignore
node render_coppia.mjs --stills 0,5,10 --outdir anteprime            # anteprime WebGL (~1,5 s l'una)
node export_coppia.mjs --outdir frames --seconds 20 --fps 30         # ~25 s, ~600 MB
python render_cycles.py --frames frames --out render --start 0 --end 599 \
  --samples 16 --dicing 3 --exposure 1.45 --fstop 0.6 --skip-existing  # CPU cloud: ~23 s/fotogramma
ffmpeg -framerate 30 -i render/f%04d.png -c:v libx264 -crf 16 -pix_fmt yuv420p schistosoma_coppia.mp4
```
Nel cloud: `python3 -m venv bpyenv && bpyenv/bin/pip install bpy==5.3.0 numpy` (Python 3.13). Nessuna GPU nel container; i processi in background durano max 2 h, quindi usare `--skip-existing` e rilanciare.

Parametri utili della pagina (query string): `capture`, `w`,`h`, `t0` (inizio simulazione, default 5.5), `trate` (default 0.975), `fm=<m>&dist=` (inquadra il maschio alla frazione m), `ff=<mm>` (femmina), `fo` (ventosa orale), `az`,`el`, `spin=<giri>` (rotazione della camera e delle softbox nei 20 s), `loop` (ogni oscillazione fa un numero intero di cicli in 20 s: ultimo fotogramma = primo; tutti i termini temporali passano da `tp(t, P)`, usarlo anche per quelli nuovi), `nomale`, `wire`, `debug` (abilita `__clearance` e `__tip`), `export`.

## Decisioni già prese (non tornarci sopra senza motivo)
- Colori dalla foto di riferimento: maschio arancio-salmone con apici dei tubercoli più chiari, femmina beige chiaro.
- Maschio ~10 mm arrotolato a elica col canale verso l'interno; femmina ~10 mm (parte anteriore libera 0,6 mm, coda ~0,5 mm oltre la punta del maschio: accorciate del 25% su richiesta, non allungarle).
- Testa del maschio NON fallica: parte anteriore corta e appiattita; ventosa orale = coppa svasata subterminale con labbro spesso, apertura ovale in avanti-basso (non una cupola in punta); ventosa ventrale grande subito dietro (a 0,58 mm); canale da ~1,2 mm. La testa si flette, non sta eretta.
- Coda del maschio assottigliata, appiattita a spatola, piegata verso il lato ventrale; la femmina esce dal lato ventrale prima della punta.
- Ventose della femmina integrate nella superficie (non oggetti appoggiati).
- Inizio animazione a t=5,5 s, tempo al 97,5%: evita la vista dorsale con testa dritta e coda vista di piatto (succede a t≈0–3 e 26–30).
- Nessuna compenetrazione: dopo modifiche a forma o movimento verificare con `__clearance` (pagina con `?debug`), su 0–20 s.
- Realismo: Cycles con SSS random walk contenuto (troppo = effetto gomma), tubercoli come displacement, irregolarità del tegumento legata alle UV, DOF leggera, AgX.
- "Troppo di gomma" (feedback sul primo video Cycles): risolto con niente strato lucido (coat 0), SSS dimezzato, rughe e microrilievo in bump (`skin_detail`, `--micro`), macchie di colore e lucidità variabile (`--mottle`), pieghe scurite con occlusione locale (`--cavity`), fill a 0,5 per più contrasto. Non tornare a superfici lisce e uniformi.

## Limiti noti
Dimensioni di tubercoli e ventose stimate dalle foto, non da misure pubblicate. Movimento plausibile ma non misurato. La pagina interattiva resta WebGL (niente SSS/ombre vere).

## Git
Branch di lavoro: `ccr-530dbb30-mtr4a2`. Messaggi di commit in italiano.
