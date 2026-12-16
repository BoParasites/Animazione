# Passaggio di consegne: da *Taenia solium* a *Taenia saginata*

Questo file serve per ripartire in un'altra chat con la stessa pipeline e gli stessi parametri della
*T. solium* v3, cambiando la specie. Basta incollare nella nuova chat il **prompt** in fondo.

- Repository: `boparasites/animazione`
- Branch con tutto il lavoro: `claude/brave-brown-8xu217` (ultimo commit al momento della stesura: `f26a8eb`)
- Cartella: `taenia_solium/` — leggere anche `taenia_solium/README.md`, che descrive la pipeline in dettaglio.

---

## 1. Cosa riusare così com'è

| file | cosa fa | per saginata |
|---|---|---|
| `blender/pila.py` | simulazione fisica del groviglio (XPBD: gravità, collisioni, attrito, flessione) | riusare; aumentare la lunghezza del nastro |
| `blender/modello.py` | strobilo: proglottidi, sezione, contrazioni, separazione degli strati | riusare; cambiare le tabelle di forma (sezione 3) |
| `blender/atlante.py` | atlante procedurale degli organi visti per trasparenza (utero, gonadi) | adattare l'utero (più rami) e l'ovaio |
| `blender/scolice.py` | scolice SDF: ventose, rostello, uncini | **da modificare**: niente rostello armato né uncini |
| `blender/scena.py` | materiali, luci, camera, regia, render | riusare quasi tutto; la regia finale va ripensata (niente corona di uncini) |
| `blender/denoise_temporale.py` | riduzione dello sfarfallio a render finito (flusso ottico) | riusare invariato |

Ambiente: Python 3.13 con `bpy==5.3.0`, `numpy`, `scikit-image`, `opencv-python-headless`; ffmpeg.
Unità di scena: 1 unità Blender = 1 mm.

---

## 2. Parametri della v3 di *T. solium* (da mantenere)

### Render
- Cycles su CPU, 1920×1080, 24 fps, 30 s (720 fotogrammi), **48 campioni**, campionamento adattivo 0,025, denoiser OIDN
- gestione colore AgX; fotogrammi PNG a 16 bit
- rimbalzi: diffuso 1, lucido 2; clamp dell'indiretto 4
- **sfocatura di movimento spenta** (con la camera che segue la testa, Cycles sfocava la testa stessa: è un bug, non un'impostazione da riprovare)
- profondità di campo da macro: diaframma più aperto man mano che ci si avvicina; FOV verticale 30°
- sfondo nero, luci solidali con la camera e scalate con l'inquadratura

### Tessuto (`P` in `scena.py`, colori lineari)
- parenchima `(0.68, 0.66, 0.60)`, utero `(0.93, 0.92, 0.89)`: bianco crema traslucido, utero bianco latte opaco
- diffusione sottosuperficiale random walk, raggio `(1.0, 0.62, 0.38)`, scala 0,5 mm nel parenchima e 0,12 mm nell'utero
- **la diffusione sottosuperficiale è calcolata solo dove l'immagine è a fuoco** (cerchio di confusione sotto ~4–10 px) e solo per i raggi della camera; altrove è sostituita da una tinta compensata `(0.85, 0.93, 0.98)`. Senza questo trucco il render è circa 3 volte più lento
- base quasi opaca (rugosità 0,48); il lucido viene solo da un velo umido a chiazze (coat, rugosità 0,10–0,15)
- macchiettatura del colore: rumore a scala 1,4, fattore 0,88 + 0,22·rumore
- micro-rugosità del tegumento: solchi Voronoi 2D sulle coordinate (x, z) del tessuto, più fitti in senso trasversale, più una grana fine; ampiezza 0,03 mm
- **il velo lucido usa la micro-rugosità solo dove è più grande di un pixel** (dissolvenza fra 0,012 e 0,03 mm/pixel): senza, nel campo largo i riflessi sfarfallano a ogni minimo movimento della camera
- testa: rugosità 0,36, coat pieno con IOR 1,5, leggero sheen, tinta `(0.66, 0.63, 0.56)`

### Strobilo (`modello.py`)
- *solium*: 900 proglottidi, ~3,5 m; collo 6 mm (valore indicativo)
- mesh: 32 vertici per anello, 15 anelli per proglottide; strobilo, collo e scolice sono **una sola superficie cucita**
- spessore circa 1/4–1/5 della larghezza (stima dalle foto di esemplari freschi, non una misura)
- sezione a lente con margini sottili (`E_SEZ = -0.4`), più irregolarità: margini mossi, facce con avvallamenti
- onde di contrazione lungo il verme: dove si accorcia le proglottidi diventano corte, larghe e grosse; dove si stringe, lunghe e strette
- ogni proglottide ha un tono leggermente diverso
- il margine posteriore di ogni proglottide sporge sulla successiva; pori genitali laterali, alternati in modo irregolare

### Groviglio (`pila.py`)
- densità 1,05 mg/mm³, modulo di flessione ~10 kPa, attrito fra strati 1,0 e col piano 0,9
- la simulazione gira una volta e finisce in `blender/cache/`; poi `separa_strati` in `modello.py` toglie le compenetrazioni

### Regia (30 s)
- 0–6,5 s: campo largo sul mucchio, la testa spunta ai piedi
- 6,5–17,5 s: zoom continuo fino allo scolice
- 17,5–30 s: rotazione attorno allo scolice, poi vista apicale (in *solium* sulla corona di uncini)
- il mucchio è fermo; si muovono solo testa e collo

---

## 3. Cosa cambia per *T. saginata*

**Attenzione:** questi valori vengono dalle mie conoscenze generali di parassitologia, non li ho verificati
in questa chat. Nella nuova chat vanno **controllati sulle fonti** (CDC DPDx, testi di parassitologia)
prima di usarli.

| carattere | *T. solium* (usato) | *T. saginata* (da verificare) |
|---|---|---|
| lunghezza | 2–7 m (usati ~3,5 m) | più lunga, in genere 4–10 m |
| proglottidi | fino a ~1000 (usate 900) | ~1000–2000 |
| scolice | ~1 mm, 4 ventose + rostello armato | ~1,5–2 mm, 4 ventose, **niente rostello e niente uncini** (scolice "inerme") |
| gravide | ~12 × 5,5 mm | più lunghe, circa 16–20 × 5–7 mm |
| rami uterini laterali | 7–13 per lato | più numerosi, circa 15–20 (o più) per lato, sottili e fitti |
| ovaio | trilobato (lobo accessorio) | bilobato |
| sfintere vaginale | assente | presente |
| proglottidi gravide | si staccano a gruppi, poco mobili | si staccano singole e sono mobili (muscolatura più robusta) |

Conseguenze pratiche:
1. **`scolice.py`**: togliere `corona()` e gli uncini, e sostituire il rostello con un apice arrotondato o
   leggermente infossato (verificare la forma sulle foto). Ventose un po' più grandi in proporzione.
2. **`hook_material()` in `scena.py`**: non serve più.
3. **Regia**: la vista apicale finale perde il suo soggetto (la corona di uncini). Va deciso cosa mostrare:
   per esempio le quattro ventose viste dall'alto, o la testa che si muove.
4. **`atlante.py`**: utero con più rami, più sottili e fitti; ovaio bilobato.
5. **`modello.py` e `pila.py`**: più proglottidi e nastro più lungo. Il mucchio diventa più grande: la
   simulazione richiede più tempo e l'inquadratura d'insieme si allarga.
6. Colore, materiali, micro-rugosità, sezione, contrazioni e luci: **uguali**.

---

## 4. Lezioni imparate (per non ripetere gli stessi errori)

- **Look "carta igienica" o "nastro"**: veniva da proglottidi troppo sottili e piatte. Si è risolto con
  lo spessore a 1/4–1/5 della larghezza, la sezione a lente, le contrazioni e le irregolarità.
- **Look "gomma"**: veniva dal lucido uniforme. Si è risolto con il velo umido a chiazze e la micro-rugosità.
- **Scolice "di cera"**: le ventose devono avere un labbro spesso e una cavità profonda, non un tubo.
  La cavità va abbassata e ristretta, la fessura va messa solo all'imboccatura. Il colore della testa è
  appena più giallo del corpo.
- **Rami dell'utero che sembravano lettere incise**: rilievo e contrasto troppo alti. Vanno ridotti e
  sfocati (`_sfoca(m, 9.0)` nell'atlante).
- **Rughe regolari che sembravano un tubo corrugato**: tenerle deboli e irregolari.
- **Sfarfallio dei riflessi**: micro-rilievo sotto la dimensione del pixel sul velo lucido. La correzione
  è già nel codice.
- **Sfarfallio residuo** (il denoiser lavora un fotogramma alla volta): passare i fotogrammi in
  `denoise_temporale.py` con raggio 2 e sigma 0,02. Una versione più forte (raggio 4) toglieva poco in
  più e ammorbidiva troppo i dettagli. Non aggiungere grana in codifica.
- **Prima del render completo** guardare una sequenza breve in movimento (10–20 fotogrammi consecutivi)
  del campo largo e dei primi piani, non solo fotogrammi singoli: lo sfarfallio si vede solo in movimento.

---

## 5. Tempi e logistica del render (macchina cloud a 4 core)

- *solium* v3: circa 52 ore per 720 fotogrammi, da 2 a 9 minuti a fotogramma; i primi piani sono i più lenti.
  Il rifacimento dei primi 300 fotogrammi ha richiesto circa 30 ore. Il filtro temporale, circa 25 minuti.
- La velocità della macchina è variata fra una sessione e l'altra, fino a 1,7 volte.
- La sessione cloud si riavvia o si ferma ogni tanto e uccide i processi:
  - lanciare il render staccato: `(setsid nohup ./render.sh < /dev/null > /dev/null 2>&1 &)`;
  - usare un ciclo che rilancia `scena.py --fotogrammi 0:720` finché non ci sono 720 PNG. `scena.py`
    salta i fotogrammi già fatti, quindi riprende da dove si era fermato;
  - controllare il render periodicamente e rilanciarlo dopo ogni riavvio.
- Codifica finale:

```bash
ffmpeg -framerate 24 -i blender/out/fotogrammi_dn/%04d.png -vf format=yuv420p -c:v libx264 -preset slow -crf 19 -tune film -movflags +faststart taenia_saginata_cycles.mp4
```

---

## 6. Prompt da incollare nella nuova chat

> Voglio un'animazione 3D realistica di *Taenia saginata* adulta, con la stessa pipeline e gli stessi
> parametri della *Taenia solium* che ho nel repository `boparasites/animazione`, branch
> `claude/brave-brown-8xu217`, cartella `taenia_solium/`. Leggi prima `taenia_solium/PASSAGGIO_SAGINATA.md`
> e `taenia_solium/README.md`.
>
> Crea una cartella nuova `taenia_saginata/` partendo da una copia dei sorgenti di `taenia_solium/blender/`.
> Mantieni identici materiali, luci, colore (bianco crema traslucido), micro-rugosità, sezione delle
> proglottidi, contrazioni, simulazione del groviglio, render (Cycles, 1080p, 24 fps, 30 s, 48 campioni,
> sfocatura di movimento spenta) e filtro temporale finale.
>
> Cambia solo quello che è diverso in *saginata*: scolice inerme (4 ventose, niente rostello né uncini),
> più proglottidi e nastro più lungo, gravide più lunghe, utero con più rami laterali, ovaio bilobato.
> Prima di usare i valori della sezione 3 del file di passaggio, verificali sulle fonti e dimmi quali
> sono confermati e quali no.
>
> Proponimi una nuova regia per la parte finale (al posto della vista sulla corona di uncini). Prima del
> render completo mostrami alcuni fotogrammi fissi e una breve sequenza in movimento, per controllare
> anche lo sfarfallio.
>
> Rispondi in italiano, in modo schietto; segnala sempre quando un valore è una stima.
