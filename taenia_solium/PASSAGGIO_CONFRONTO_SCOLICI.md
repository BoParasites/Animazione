# Passaggio di consegne: confronto fra gli scolici di *T. solium*, *T. saginata* e *T. asiatica*

Questo file serve per ripartire in un'altra chat e fare un'animazione di confronto fra i tre scolici,
con lo stesso stile e gli stessi materiali della *T. solium* v3. Basta incollare nella nuova chat il
**prompt** in fondo.

- Repository: `boparasites/animazione`
- Branch con tutto il lavoro: `claude/brave-brown-8xu217`
- Cartella di partenza: `taenia_solium/`. Leggere anche `taenia_solium/README.md` e, per la parte su
  *saginata*, `taenia_solium/PASSAGGIO_SAGINATA.md`.

---

## 1. Perché è un lavoro diverso (e più leggero) della tenia intera

- Servono **solo gli scolici con un tratto di collo**: niente strobilo di metri, niente simulazione del
  groviglio, niente atlante degli organi.
- Si riusano solo lo scolice SDF (`blender/scolice.py`), i materiali e le luci (`blender/scena.py`) e il
  filtro temporale (`blender/denoise_temporale.py`).
- Il render dovrebbe essere molto più rapido della tenia intera, perché la scena è piccola e senza mucchio
  sfocato dietro. È una **stima**: nella *solium* i primi piani sullo scolice richiedevano 4–9 minuti a
  fotogramma (48 campioni, 1080p, CPU a 4 core), ma con il groviglio dietro. Va misurato con un
  fotogramma di prova.

---

## 2. Lo scolice di *T. solium* già fatto (base di partenza)

File `blender/scolice.py`: superficie implicita (SDF) poligonizzata con marching cubes a 5 µm. Unità:
1 = 1 mm. La geometria viene salvata in cache in `blender/cache/`, con un hash dei sorgenti.

| parte | parametri attuali | note |
|---|---|---|
| corpo | semiassi `BODY_R = (0.385, 0.365, 0.38)`, superellisse con esponente 2,5 (un po' squadrato) | larghezza ~0,8 mm |
| ventose (4) | a 45° fra loro, inclinate di 22° in avanti; cavità `CAV_R/W/D = 0.12/0.03/0.11`; labbro `LIP_W/R = 0.12/0.085` | aperture ovali o a fessura di forma diversa (`SUCK_ASP = 0.55, 0.28, 0.42, 0.33`), come ventose più o meno contratte |
| rostello | cupola a fungo `ROST_ZC/RR/RZ = 0.875/0.135/0.10`, esponente 2,6; 13 creste radiali lunghe e 13 corte | |
| uncini | `corona()`: 13 grandi (~0,16–0,17 mm) e 13 piccoli (~0,12–0,13 mm) in due corone alternate; manico sotto il tegumento, lama e guardia fuori | **spessore volutamente ~1,5× il reale**, per leggibilità |
| superficie | rughe fini a rumore "ridged", pieghe trasversali del collo, rugosità fine sull'apice | |

Materiali:
- tessuto della testa: tinta `(0.66, 0.63, 0.56)` lineare, appena più gialla del corpo; rugosità 0,36;
  coat pieno con IOR 1,5; leggero sheen; diffusione sottosuperficiale random walk;
- uncini (`hook_material()` in `scena.py`): giallo-bruno pallido `(0.55, 0.40, 0.20)`, rugosità 0,22,
  traslucidi (diffusione sottosuperficiale 0,65, scala 0,02 mm), coat 0,5, IOR 1,55. Devono sembrare
  chitinosi, **non oro**.

Lezioni dallo scolice di *solium*:
- **Effetto "cera"**: compare se le ventose sono tubi a pareti verticali o se il lucido è uniforme.
  Servono un labbro spesso, una cavità più larga dell'apertura (la ventosa contratta si chiude a bocca),
  aperture di forma diversa fra loro, rughe fini e un velo lucido a chiazze.
- **Riflessi che sfarfallano**: il velo lucido non deve avere micro-rilievo sotto la dimensione del
  pixel. La correzione è già in `scena.py` (nodo `px_k`).
- **Sfarfallio residuo** del denoiser: dopo il render passare i fotogrammi in `denoise_temporale.py`
  (raggio 2, sigma 0,02) e non aggiungere grana in codifica.

---

## 3. Le tre specie: cosa cambia nello scolice

**Attenzione:** i valori qui sotto vengono dalle mie conoscenze generali e **non li ho verificati in questa
chat**. Per *T. asiatica* in particolare le mie informazioni sono meno sicure. Nella nuova chat vanno
controllati sulle fonti primarie prima di modellare. Per *T. asiatica* le descrizioni originali sono di
Fan e colleghi (anni '90) e di Eom & Rim (1993); per le altre due, CDC DPDx e testi di parassitologia.

| carattere | *T. solium* (fatto) | *T. saginata* (da verificare) | *T. asiatica* (da verificare, più incerto) |
|---|---|---|---|
| diametro scolice | ~1 mm | più grande, ~1,5–2 mm | dovrebbe essere più vicino a *saginata*; dimensione da cercare |
| ventose | 4 | 4, proporzionalmente grandi | 4 |
| rostello | presente, a cupola, armato | assente: apice piatto o leggermente infossato (scolice "inerme") | presente ma **rudimentale**, poco sporgente |
| uncini | 2 corone, 22–32 (in genere 13 + 13) | nessuno | negli adulti nessun uncino vero: sono descritte **formazioni rudimentali "a verruca"** (*wart-like*) attorno al rostello. Va verificato su cosa siano esattamente e su come si presentino |
| aspetto d'insieme | quadrangolare, con corona di uncini ben visibile | quadrangolare, più massiccio, apice liscio | simile a *saginata*, con un piccolo rostello in mezzo |

Per la regia, e per non confondere chi guarda:
- *T. asiatica* è morfologicamente molto vicina a *T. saginata*: la distinzione sicura si fa in genere con
  metodi molecolari. Il confronto visivo è quindi soprattutto **solium (armata) contro saginata/asiatica
  (inermi o quasi)**, più la differenza sottile del rostello rudimentale di *asiatica*.
- Se le fonti sulle "verruche" di *asiatica* risultano vaghe o contraddittorie, meglio una forma
  discreta e dichiararla nei limiti, piuttosto che inventare dettagli.

---

## 4. Idee di regia (da decidere nella nuova chat)

1. **Affiancati alla stessa scala**: i tre scolici in fila su sfondo nero, la camera che li percorre,
   poi un primo piano dell'apice di ciascuno. Mostra subito le differenze di dimensione.
2. **In sequenza con dissolvenza**: lo stesso movimento di camera sui tre, uno dopo l'altro, con il
   passaggio da *solium* a *saginata* a *asiatica* nello stesso punto dell'inquadratura. È il modo più
   efficace per mostrare la differenza dell'apice.
3. **Vista apicale a tre**: dall'alto, i tre apici affiancati (corona di uncini, apice liscio, rostello
   rudimentale). È adatta anche come immagine fissa.

In tutti i casi:
- tenere la stessa illuminazione e la stessa scala, altrimenti il confronto è falsato;
- valutare etichette con i nomi delle specie, da aggiungere in montaggio e non nel render;
- il collo può essere un tratto corto che sfuma fuori fuoco.

---

## 5. Parametri tecnici da mantenere

- Cycles su CPU, 1920×1080, 24 fps, 48 campioni, campionamento adattivo 0,025, OIDN, AgX, PNG a 16 bit
- rimbalzi: diffuso 1, lucido 2; clamp dell'indiretto 4
- sfocatura di movimento **spenta**
- profondità di campo da macro; FOV verticale 30°; sfondo nero; luci solidali con la camera
- diffusione sottosuperficiale solo dove l'immagine è a fuoco (logica `fuoco`/`coc_k` in `scena.py`)
- filtro temporale finale, poi codifica:

```bash
ffmpeg -framerate 24 -i out/fotogrammi_dn/%04d.png -vf format=yuv420p -c:v libx264 -preset slow -crf 19 -tune film -movflags +faststart confronto_scolici.mp4
```

Logistica della sessione cloud: la sessione può riavviarsi e uccidere i processi. Lanciare il render
staccato (`setsid nohup …`) dentro un ciclo che lo rilancia finché i fotogrammi non sono completi.
Lo script di render salta i fotogrammi già fatti.

---

## 6. Prompt da incollare nella nuova chat

> Voglio un'animazione 3D realistica di confronto fra gli scolici di *Taenia solium*, *Taenia saginata* e
> *Taenia asiatica*, con lo stesso stile, gli stessi materiali e le stesse impostazioni di render della
> *T. solium* che ho nel repository `boparasites/animazione`, branch `claude/brave-brown-8xu217`,
> cartella `taenia_solium/`. Leggi prima `taenia_solium/PASSAGGIO_CONFRONTO_SCOLICI.md`, poi
> `taenia_solium/README.md`.
>
> Crea una cartella nuova `confronto_scolici/` riusando lo scolice SDF (`scolice.py`), i materiali e le
> luci (`scena.py`) e il filtro temporale (`denoise_temporale.py`). Non serve lo strobilo: solo gli
> scolici con un tratto di collo.
>
> Prima di modellare, verifica sulle fonti le differenze della sezione 3 (dimensioni dello scolice,
> rostello, uncini, e soprattutto le formazioni rudimentali di *T. asiatica*). Dimmi cosa è confermato,
> cosa no e cosa resta incerto. Non inventare dettagli dove le fonti sono vaghe.
>
> Proponimi una regia fra quelle della sezione 4, o una migliore. Tieni la stessa scala e la stessa luce
> per i tre scolici. Prima del render completo mostrami immagini fisse dei tre scolici affiancati e una
> breve sequenza in movimento, per controllare anche lo sfarfallio. Misura il tempo di un fotogramma di
> prova prima di stimare la durata del render.
>
> Rispondi in italiano, in modo schietto; segnala sempre quando un valore è una stima.
