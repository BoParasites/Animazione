# Taenia solium adulta — animazione 3D

*Taenia solium* adulta su sfondo nero, con zoom continuo dal verme intero allo scolice.
Ci sono due versioni con la stessa regia:

- `taenia_solium_cycles.mp4` — **versione realistica** (Blender, path tracing Cycles), 1920×1080, 24 fps, 30 s.
  Sorgenti in `blender/`.
- `taenia_solium.mp4` — prima versione in tempo reale (three.js), 1920×1080, 30 fps, 30 s.
  È più schematica. `index.html` è la sua versione interattiva.

## Sequenza (30 s)

| tempo | inquadratura |
|---|---|
| 0–6,5 s | campo largo: lo strobilo (~3,5 m) ammassato su se stesso; la testa spunta ai piedi del mucchio |
| 6,5–17,5 s | zoom continuo dal mucchio fino allo scolice |
| 17,5–30 s | primo piano: rotazione attorno allo scolice (4 ventose), poi vista apicale del rostello con la doppia corona di uncini |

---

## Versione realistica (Blender / Cycles)

### Cosa c'è nel modello

- **Strobilo**: 900 proglottidi, ~3,5 m. Una sola superficie (strobilo, collo e scolice cuciti insieme),
  così la luce si diffonde nel tessuto senza giunzioni. Le immature sono più larghe che lunghe,
  le mature circa quadrate e le gravide più lunghe che larghe (~12 × 5,5 mm). Il margine posteriore
  di ogni proglottide sporge su quella successiva. I pori genitali sono laterali e alternano lato in modo irregolare.
- **Organi visti per trasparenza**: un atlante di tessere disegnato proceduralmente (`atlante.py`).
  Nelle gravide c'è l'utero con un tronco mediano e 7–13 rami laterali per lato. Nelle mature ci sono
  testicoli, ovaio trilobato, ghiandola vitellina, vagina e dotto deferente.
- **Scolice** largo ~0,8 mm, con superficie implicita (SDF) poligonizzata a 5 µm (`scolice.py`):
  - 4 ventose a coppa, con parete spessa e cavità profonda;
  - rostello a cupola;
  - 13 uncini grandi (0,16 mm) e 13 piccoli (0,12 mm) in due corone alternate. Il manico resta
    sotto il tegumento, mentre lama e guardia escono dal bordo del rostello e piegano all'indietro.
- **Proglottidi carnose, non nastro piatto**: spessore circa 1/4–1/5 della larghezza (stima dalle foto
  di esemplari freschi), sezione a lente con margini sottili. Lungo il verme passano onde di contrazione:
  dove si accorcia le proglottidi diventano corte, larghe e più grosse, dove si stringe lunghe e strette.
  Ogni proglottide ha un tono leggermente diverso e le facce hanno avvallamenti irregolari, così
  la superficie non sembra stampata.
- **Tessuto**:
  - diffusione sottosuperficiale (random walk) con il percorso medio in scala reale (decimi di millimetro);
  - velo umido lucido, a chiazze (più bagnato in alcuni punti, più opaco in altri);
  - micro-rugosità del tegumento: solchi fini e grana, più fitti in senso trasversale;
  - il velo lucido usa la micro-rugosità solo dove è più grande di un pixel: nel campo largo i suoi
    riflessi altrimenti si accendevano e spegnevano a ogni minimo movimento della camera (sfarfallio);
  - grana e colore ancorati al tessuto (non "scivolano" quando il verme si muove).
- **Groviglio simulato** (`pila.py`): il nastro viene lasciato cadere e si ammassa da solo. È una
  simulazione fisica: gravità, collisioni del nastro con se stesso con lo spessore reale delle
  proglottidi, attrito da tessuto umido e flessione morbida (le gravide si piegano su luci di pochi
  millimetri). Gli strati si adagiano su quelli sotto, pendono nei vuoti e si ripiegano. I tratti
  partiti di taglio ricadono di lato. Si parte da un percorso casuale nell'aria con meandri, pieghe
  di 180°, avvallamenti e qualche torsione. Pieghe e sovrapposizioni finali non sono disegnate a mano.
  La simulazione gira una volta sola (~5 minuti su 4 core) e finisce in `blender/cache/`.
  Il nastro simulato controlla i contatti solo fra particelle e triangoli, quindi due bordi che si
  incrociano possono passarsi attraverso. Prima del rendering una passata di separazione
  (`separa_strati` in `modello.py`, ~30 s) sistema la forma vera, con spessore e sezione. Per ogni
  tratto di contatto decide chi sta sopra: nelle pieghe conta il risvolto. Poi allontana gli strati
  lungo la normale, di frazioni di millimetro. Restano poche compenetrazioni sotto ~0,3 mm.
- **Movimento**: il mucchio è fermo (come si è posato). Si muovono solo la testa e il collo, che si
  sollevano da terra e oscillano piano.
- **Camera**: profondità di campo da macrofotografia (più corta man mano che ci si avvicina).
  La sfocatura di movimento è spenta: con la camera che segue la testa, Cycles sfocava la testa stessa
  (`--mb` la riaccende).

### Ricostruire

Serve Python 3.13 (il modulo `bpy` 5.3 è distribuito per quella versione) e ffmpeg.

```bash
python3.13 -m venv bl
```

```bash
./bl/bin/pip install bpy==5.3.0 numpy scikit-image
```

Fotogrammi di prova in `blender/out/` (tempi in secondi):

```bash
./bl/bin/python blender/scena.py --anteprima 0,16,29.5 --res 1280x720 --campioni 48
```

Render completo e video. Se si interrompe, rilanciandolo riparte dai fotogrammi mancanti:

```bash
./bl/bin/python blender/scena.py --video taenia_solium_cycles.mp4
```

Altre opzioni: `--fotogrammi a:b` (solo un intervallo), `--res LxA`, `--mb` (con sfocatura di movimento, sconsigliata: vedi sopra), `--campioni N` (default 48),
`--blend file.blend` (salva la scena per aprirla in Blender). La geometria dello scolice e l'atlante vengono
calcolati una volta e messi in `blender/cache/`.
Su una CPU a 4 core un fotogramma 1080p a 48 campioni ha richiesto 120–560 s (mediana ~250 s; i più lenti
sono i primi piani sullo scolice, con il groviglio sfocato dietro): il video intero circa 52 ore. Dopo la correzione dello sfarfallio i primi 300 fotogrammi sono stati rifatti (circa 30 ore).

### Riduzione dello sfarfallio (dopo il render)

Il denoiser di Cycles pulisce ogni fotogramma per conto suo, e il rumore residuo cambia da un
fotogramma all'altro: in movimento la superficie "ribolle" leggermente. `blender/denoise_temporale.py`
media ogni fotogramma con i due precedenti e i due successivi, riallineati con il flusso ottico (OpenCV),
e scarta i pixel dove il vicino non combacia. Così non lascia scie. Il video pubblicato usa questi
fotogrammi, senza la grana aggiunta in codifica. Richiede circa 25 minuti su 4 core.

```bash
./bl/bin/pip install opencv-python-headless
```

```bash
./bl/bin/python blender/denoise_temporale.py blender/out/fotogrammi blender/out/fotogrammi_dn
```

```bash
ffmpeg -framerate 24 -i blender/out/fotogrammi_dn/%04d.png -vf format=yuv420p -c:v libx264 -preset slow -crf 19 -tune film -movflags +faststart taenia_solium_cycles.mp4
```

### Limiti (da sapere prima di usarlo a scopo didattico)

- **Uncini**: numero, disposizione e lunghezze rientrano nei valori misurati. Lo **spessore** invece è
  circa 1,5 volte quello reale (~20 µm per i grandi, ~14 µm per i piccoli), per renderli leggibili a questa
  distanza. Il profilo (manico, guardia, lama) è approssimato.
- **Ventose**: non ho trovato un diametro di riferimento. Le dimensioni (~0,44 mm all'esterno,
  apertura ~0,26 mm) sono proporzionate a occhio.
- **Collo**: 6 mm. Ho trovato solo una fonte non verificata (5–10 mm), quindi il valore è **indicativo**.
- **Spessore delle proglottidi** (~1,3 mm nelle gravide, di più dove sono contratte): stima a occhio dalle foto
  di esemplari freschi. Le fonti danno lunghezza e larghezza, non ho trovato misure dello spessore.
- **Diffusione sottosuperficiale**: per contenere i tempi è calcolata solo dove l'immagine è a fuoco. Nelle zone
  molto sfocate è sostituita da una tinta equivalente (misurata), quindi lì il tessuto è un'approssimazione.
- **Organi**: la disposizione è schematica. Serve a dare la giusta "grana" vista per trasparenza, non è una tavola anatomica.
- **Larghezza e lunghezza delle proglottidi**: curve morbide fra pochi valori di letteratura.
- **Groviglio**: la fisica è plausibile, ma i parametri sono stime (rigidezza ~10 kPa da tessuto molle,
  densità ~ acqua, attrito alto). Sulla larghezza il nastro simulato ha solo 3 punti (bordi e asse), quindi
  si adagia e si piega di traverso, ma le grinze fini dei margini non vengono simulate.
- **Regia**: il verme ammassato su un piano, con la testa sollevata, è una scelta di regia. Nell'intestino
  non sta così. Il movimento della testa è plausibile ma non derivato da misure.
- **Colore**: quello di un esemplare fresco (bianco crema, traslucido), non di un preparato colorato.

---

## Versione in tempo reale (three.js)

### Comandi (versione interattiva)

- `Spazio` pausa · `←` / `→` indietro/avanti di 1 s · `H` mostra/nasconde la barra di scala · `F` camera libera (mouse)
- parametri URL: `?t=18` parte da 18 s, `?nohud` senza barra

La barra in basso a sinistra indica la scala sul piano inquadrato (in prospettiva è esatta solo lì).

### Ricostruire

```bash
npm install
```

```bash
npm run build          # src/ -> taenia.js (bundle unico, niente server necessario)
```

```bash
npm run video          # esporta taenia_solium.mp4 (serve Playwright con Chromium, e ffmpeg)
```

`capture.mjs` accetta `--fps`, `--width`, `--height`, `--crf`, `--from`, `--to`, `--nohud`, `--out`.
Nel tratto di zoom veloce (6,8–12,2 s) ogni fotogramma è la media di 4 sotto-fotogrammi
(sfocatura di movimento, otturatore a 180°). `--nomb` la disattiva, `--mb da:a:campioni` cambia la finestra.
In software (SwiftShader) l'esportazione a 1080p richiede circa 15 minuti.

In questa versione il collo è lungo 3,5 mm (valore indicativo) e gli uncini sono più schematici.

---

## Fonti per le dimensioni

- Lunghezza totale 2–7 m, scolice con 4 ventose e rostello armato, due file di uncini grandi e piccoli
  (in genere 13 + 13): CDC DPDx.
- Numero di proglottidi (fino a ~1000), forma delle gravide, 7–13 rami uterini laterali, 22–32 uncini,
  scolice ~1 mm: incrociati fra le altre fonti qui sotto.
- Uncini: in media 142 (100–175) × 20 µm i grandi e 111 (55–135) × 14 µm i piccoli (studio su cisticerci
  di suino, 2001, PDF sul sito della Mahidol University). Wikipedia dà ~180 e ~130 µm.

Link:

- CDC DPDx, *Taeniasis*: https://www.cdc.gov/dpdx/taeniasis
- University of Nebraska, *Taenia genus*: https://pressbooks.nebraska.edu/ciap/chapter/taenia-genus/
- *Stages of Taenia solium* (manuale US Army MD0842): https://armymedical.tpub.com/MD0842/Stages-of-Taenia-solium-Parasitology-II-145.htm
- Misure degli uncini (2001): https://www.tm.mahidol.ac.th/seameo/2001_32_2/12-2631.pdf
- Wikipedia, *Taenia solium*: https://en.wikipedia.org/wiki/Taenia_solium
