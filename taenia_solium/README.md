# Taenia solium adulta — animazione 3D

Animazione in tempo reale (three.js) di una *Taenia solium* adulta su sfondo nero,
con zoom continuo dal verme intero allo scolice.

- `taenia_solium.mp4` — video esportato, 1920×1080, 30 fps, 30 s
- `index.html` — versione interattiva (apribile direttamente da file, serve WebGL2)

## Sequenza (30 s)

| tempo | inquadratura |
|---|---|
| 0–6,5 s | campo largo: lo strobilo (~3,5 m) raccolto in un groviglio, il tratto anteriore sottile che sale verso lo scolice |
| 6,5–17,5 s | zoom continuo lungo il tratto anteriore fino allo scolice (la barra di scala scende dai centimetri ai micrometri) |
| 17,5–30 s | primo piano: rotazione attorno allo scolice (4 ventose), poi vista apicale del rostello con la doppia corona di uncini |

La barra in basso a sinistra indica la scala sul piano inquadrato (in prospettiva è esatta solo lì).

## Comandi (versione interattiva)

- `Spazio` pausa · `←` / `→` indietro/avanti di 1 s · `H` mostra/nasconde la barra · `F` camera libera (mouse)
- parametri URL: `?t=18` parte da 18 s, `?nohud` senza barra

## Ricostruire

```bash
npm install
npm run build          # src/ -> taenia.js (bundle unico, niente server necessario)
npm run video          # esporta taenia_solium.mp4 (serve Playwright con Chromium, e ffmpeg)
```

`capture.mjs` accetta `--fps`, `--width`, `--height`, `--crf`, `--from`, `--to`, `--nohud`, `--out`.
Nel tratto di zoom veloce (6,8–12,2 s) ogni fotogramma è la media di 4 sotto-fotogrammi
(sfocatura di movimento, otturatore a 180°); `--nomb` la disattiva, `--mb da:a:campioni` cambia la finestra.
In software (SwiftShader) l'esportazione a 1080p richiede circa 15 minuti.

## Cosa c'è nel modello

- **Strobilo**: 900 proglottidi, un'unica superficie aggiornata a ogni fotogramma.
  Immature più larghe che lunghe, mature circa quadrate, gravide più lunghe che larghe
  (~12 × 5,5 mm). Pori genitali laterali che alternano lato in modo irregolare. Nelle gravide,
  utero con tronco mediano e 7–13 rami laterali per lato (visibile per trasparenza, volutamente tenue).
- **Collo** non segmentato, poi segmentazione che compare gradualmente.
- **Scolice** ~1 mm: 4 ventose, rostello con due corone di uncini (13 grandi + 13 piccoli),
  costruito come superficie implicita (SDF) poligonizzata.
- **Movimento**: onde di contrazione lungo lo strobilo e lente oscillazioni del tratto anteriore e dello scolice;
  le ventose pulsano.

## Fonti per le dimensioni

Lunghezza totale 2–7 m e scolice con 4 ventose e rostello armato: CDC DPDx. Numero di proglottidi
(fino a ~1000), forma delle gravide, 7–13 rami uterini laterali, due corone di uncini (in genere 13 + 13,
22–32 in tutto), scolice ~1 mm: incrociati fra le altre fonti qui sotto.

- CDC DPDx, *Taeniasis*: https://www.cdc.gov/dpdx/taeniasis
- University of Nebraska, *Taenia genus*: https://pressbooks.nebraska.edu/ciap/chapter/taenia-genus/
- *Stages of Taenia solium* (manuale US Army MD0842): https://armymedical.tpub.com/MD0842/Stages-of-Taenia-solium-Parasitology-II-145.htm
- Wikipedia, *Taenia solium*: https://en.wikipedia.org/wiki/Taenia_solium

## Limiti (da sapere prima di usarlo a scopo didattico)

- Le curve di larghezza/lunghezza delle proglottidi sono interpolazioni morbide fra pochi valori di letteratura, non misure.
- La lunghezza del collo (3,5 mm) è **indicativa**: non ho trovato un valore di riferimento affidabile.
- La forma degli uncini è approssimata; numero e disposizione in due corone sono quelli tipici, i profili no.
- Il groviglio sospeso nel vuoto con la testa sollevata è una scelta di regia: nell'intestino il verme non sta così.
- Le onde di contrazione e i movimenti sono plausibili ma non derivati da misure di cinematica.
