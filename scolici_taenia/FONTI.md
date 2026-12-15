# Scolici di *Taenia solium*, *T. asiatica* e *T. saginata*: fonti e scelte

Animazione 3D (three.js, WebGL) su sfondo nero, 1920×1080, 30 fps, 43 s.

- `index.html`: la scena. Va aperta tramite un server locale (i moduli ES non si caricano da `file://`),
  per esempio `npx serve .` oppure `python3 -m http.server` dentro questa cartella.
  Comandi: spazio = pausa, ←/→ = ±2 s, H = mostra/nasconde i testi. `?labels=0` la avvia senza testi, `?t=12` da un istante preciso.
- `render.js`: esporta l'MP4 (`node render.js --out scolici_taenia.mp4`, oppure `--labels 0`; `--preview 4,15,38` salva solo alcuni fotogrammi).
- `vendor/`: three.js r187 (licenza MIT) e il font Inter (licenza OFL).

## Cosa mostra, e su che base

| | *T. solium* | *T. asiatica* | *T. saginata* |
|---|---|---|---|
| Ventose | 4 | 4 | 4 |
| Rostello | presente, a cupola | presente, "più o meno rilevato" | assente: apice piatto o introflesso |
| Uncini | doppia corona, grandi e piccoli alternati | assenti nell'adulto | assenti |

- **Chai J-Y (2013)**, *Korean J Parasitol* 51(1), fig. 1, con foto di scolici di pazienti coreani:
  *T. solium* con 4 ventose e 30 uncini sul rostello; *T. asiatica* con 4 ventose, senza uncini, con
  rostello "more or less elevated"; *T. saginata* uguale a *T. asiatica* tranne il rostello, "flat or invaginated".
  [doi:10.3347/kjp.2013.51.1.9](https://doi.org/10.3347/kjp.2013.51.1.9)
- **Eom KS, Rim HJ (1993)**, *Korean J Parasitol* 31:1–6, descrizione originale di *T. asiatica*: si distingue da
  *T. saginata* per il "rostello inerme" sullo scolice dell'adulto. Le "formazioni verrucose" citate nell'abstract
  riguardano la parete della vescicola della larva (*Cysticercus viscerotropica*), non lo scolice dell'adulto.
  [doi:10.3347/kjp.1993.31.1.1](https://doi.org/10.3347/kjp.1993.31.1.1) (letto solo l'abstract)
- **CDC DPDx, Taeniasis**: *T. solium* con rostello e uncini, di solito 13 per ciascuna taglia (quindi qui 13 + 13);
  *T. saginata* senza rostello e senza uncini. La pagina non era raggiungibile da qui: la conosco tramite riassunti
  di ricerca, non letta per intero.
- Il numero "in genere 22–32 uncini" è l'intervallo che ho trovato in più fonti di consultazione (per esempio la voce
  Wikipedia su *T. solium*), ma non l'ho controllato su un testo primario. Il campione fotografato da Chai (2013) ne ha 30,
  e 13 + 13 della CDC sta dentro l'intervallo.

## Punti incerti o variabili (da sapere prima di usarla)

1. **Uncini rudimentali in *T. asiatica***: secondo il riassunto della pagina CDC, lo scolice ha "rudimentary
   hooklets in a wart-like formation". Zhang et al. (1999) descrivono due file di uncini rudimentali nel protoscolice
   della **larva** (*Zhongguo Ji Sheng Chong Xue Yu Ji Sheng Chong Bing Za Zhi* 17:95–6, abstract in inglese). Per l'**adulto**, Eom & Rim (1993) e Chai (2013)
   parlano di rostello inerme senza uncini. Nell'animazione l'adulto non ha uncini, e il testo dice "Nell'adulto non ci sono uncini".
2. **Variabilità del rostello di *T. asiatica***: Zein et al. (2021, *Med Arch* 75:382–5) in uno scolice di Sumatra
   non trovano né rostello né fossetta apicale, solo un apice ricurvo.
   [doi:10.5455/medarh.2021.75.382-385](https://doi.org/10.5455/medarh.2021.75.382-385)
3. **Dimensioni**: i tre scolici hanno la stessa taglia. Le fonti consultate danno 1–2 mm (CDC) o 0.6–2.0 mm (la tavola
   comparativa che mi hai passato), senza un valore per specie che io abbia potuto verificare: per questo in chiusura
   compare "proporzioni indicative". Lo stesso vale per i rapporti tra uncini e rostello. Qui gli uncini grandi sono lunghi circa 1.5 volte i piccoli;
   con le misure che si trovano in giro (160–180 contro 110–140 µm, diverse da fonte a fonte) il rapporto è più vicino a 1.3.
4. **Resa**: fotografica, sul modello dell'animazione 3D di riferimento che mi hai mandato: tessuto color crema
   un po' traslucido (la luce entra appena sotto la superficie), interno delle ventose grigio-azzurro, uncini
   color ambra, tre luci da studio che seguono la camera, sfondo nero. Colori e traslucenza sono scelti a occhio
   per somigliare a quel riferimento, non misurati su esemplari freschi; la tinta fredda delle ventose in
   particolare è una scelta di stile presa dal riferimento, e non so se corrisponda all'aspetto reale.
   La resa precedente, che imita il microscopio elettronico in toni di grigio, resta disponibile (`--stile sem`).
   **Sfondo**: un mucchio di strobilo fuori fuoco (`blender/strobilo.py`), uno solo e generico, non di una
   specie: nastro piatto e carnoso di proglottidi, a perline nel tratto sottile e via via più lunghe che larghe
   (fino a quasi il doppio) verso il fondo, con un solco a ogni giunzione e il margine posteriore di ognuna
   appena più largo; il nastro si adagia sui tratti sotto e ai margini del mucchio fa qualche ansa di taglio.
   Proporzioni e aspetto a occhio, presi dall'animazione di riferimento. Nel tratto sottile le proglottidi sono
   più lunghe di quelle vere vicino al collo, che sono molto più larghe che lunghe. Non è attaccato agli
   scolici: è un fondale reso una volta sola, sfocato e messo dietro di loro.
   **Forma**: le proporzioni sono prese a occhio dalle SEM di riferimento, non da un esemplare misurato.
   Testa a pianta quasi quadrata con quattro lobi che portano le ventose e un solco mediano su ogni faccia;
   ventose a cupola che sporgono dagli spigoli, rivolte di lato e appena in alto, con l'apertura rotonda al
   centro e una coppa poco profonda che non rientra sotto il labbro.
   Il disegno delle ventose è lo stesso nelle tre specie, perché non conosco fonti che usino la
   forma delle ventose per distinguerle: cambia solo quanto è contratta ciascuna, a caso. Apice: rostello a cupola con doppia corona di uncini
   (13 grandi e 13 piccoli alternati) in *T. solium*, piccola cupola senza uncini in *T. asiatica*, apice piatto
   con una fossetta in *T. saginata*. Collo appiattito, piegato e ritorto, con pieghe trasversali irregolari
   vicino alla testa.
   **Metodo** (`blender/forme.py`, `blender/scena.py`, `blender/anima.py`): la superficie è un campo di distanza
   con segno (ellissoidi uniti e scavati in modo morbido, più rumore procedurale per pieghe e rughe), estratto
   in mesh con marching cubes. La resa è in Blender (Cycles, path tracing): materiale con diffusione sotto la
   superficie, cavità scurite con l'occlusione ambientale calcolata in Blender e salvata nei vertici, rilievi
   fini (grana, rughe) nel materiale e denoiser sui fotogrammi.
   La pagina `index.html` fa da regia: `regia.js` ne esporta per ogni fotogramma la posizione di camera e
   scolici e i testi in trasparenza; Blender rende i fotogrammi e `monta.sh` li unisce con ffmpeg.
   Le irregolarità tolgono l'effetto "giocattolo", ma non riproducono un esemplare reale.
   Gli scolici sono fermi come in un preparato fissato; si muovono solo il "tavolino" (inclinazione e rotazione)
   e la camera.
