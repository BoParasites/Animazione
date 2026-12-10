# Il ciclo vitale di *Fasciola hepatica* in Blender

Modelli 3D di tutti gli stadi, uno per file, e una scena animata di 72 s che li collega come la bozza
(`fasciola_ciclo_3d_bozza.mp4`): fondo nero, camera che gira lentamente attorno all'organismo, che resta al centro
e diventa lo stadio successivo. Nessuna scritta.

| File | Cosa contiene |
|---|---|
| `modelli/01_uovo.blend` … `09_adulto.blend` | un modello per file, con camera, luci e impostazioni di Cycles |
| `anteprime/*.png` | un'immagine per modello (1280×720, 48 campioni) |
| `fasciola_ciclo.blend` | la scena animata (1728 fotogrammi a 24 fps); collega le mesh dai file di `modelli/` |
| `../fasciola_ciclo_blender.mp4` | il film renderizzato da questa scena, in qualità di anteprima (960×540, 8 campioni) |
| `costruisci_modelli.py` | rigenera `modelli/` e `anteprime/` |
| `anima_ciclo.py` | rigenera `fasciola_ciclo.blend` |
| `fb/` | il codice: geometria (`core`, `sdf`), nodi geometrici (`gn`), materiali (`mat`, `controlli`), luci e camera (`rig`), un modulo per stadio (`stadi/`) |

![anteprime](anteprime/09_adulto.png)

## Aprire e renderizzare

I file sono salvati con Blender 5.3 (modulo `bpy` 5.3.1). Si aprono con Blender 5.3 o successivo; con versioni
precedenti non è detto. Il rendering è Cycles; la scena usa solo la CPU, ma in Blender si può passare alla GPU
(Preferenze > Sistema) senza cambiare altro.

- Un modello: aprire il file e premere F12.
- Il film: aprire `fasciola_ciclo.blend` (la cartella `modelli/` deve stare accanto) e fare Render > Render
  Animation; i fotogrammi PNG vanno in `fotogrammi/`. Da terminale: `blender -b fasciola_ciclo.blend -a`.

Tempi misurati qui, su CPU (4 core): anteprima dell'adulto a 1280×720 e 48 campioni 99 s (memoria massima
0,8 GB), redia circa 1 minuto, cercaria meno di un minuto. Per il film, a 960×540 con 8 campioni (il video di
anteprima): 1728 fotogrammi in 5 h 49 min, in media 12,1 s a fotogramma, da 2 s (uovo piccolo nel finale) a
circa 60 s (cercaria e metacercaria insieme, attorno a 41 s); memoria massima circa 1,2 GB. Il file è impostato a 1280×720 e
64 campioni: non l'ho renderizzato così; in proporzione ai pixel e ai campioni sarebbero circa 14 volte tanto,
quindi per tutti i 1728 fotogrammi serve una GPU o un render farm, oppure meno campioni (il denoiser
OpenImageDenoise è attivo: con 8 campioni a 960×540 il risultato era quasi uguale a quello con 16).

I volumi sono impostati "biased" (Proprietà di render > Volumes > Biased). Senza, Cycles costruisce per ogni
oggetto con densità procedurale una struttura di accelerazione valutando lo shader, a ogni fotogramma: con le
nove uova del finale (tuorlo da 300 000 facce ciascuna) erano 50 s a fotogramma solo di preparazione. Sullo
stesso fotogramma: 66 s senza, 13 s con, e fra le due immagini una differenza media sotto 1 livello su 255.

## Scala, assi, luce

- 1 unità di Blender = 1 µm (la scena mostra le lunghezze in µm). Nei modelli +Y è davanti, +Z è il dorso.
- Fondo nero e luce "a campo scuro": quattro soli dietro l'organismo, ad anello a 55° dall'asse della camera, più
  una luce frontale debole. Arriva all'obiettivo solo la luce deviata dall'organismo, come al microscopio in
  campo scuro. Le luci sono figlie della camera.
- I tessuti sono volumi (Principled Volume) dentro superfici trasparenti con riflessi di Fresnel calcolati
  rispetto all'acqua; granuli, cellule e chiazze sono trame procedurali in coordinate dell'oggetto.

## Controlli per animare

Ogni materiale legge il colore dell'oggetto (Proprietà dell'oggetto > Visualizzazione > Colore) col nodo
Object Info:

- alfa: 1 visibile, 0 sparito. Dissolve insieme superficie e volume.
- rosso e verde: la densità dei volumi è moltiplicata per 2^(8·(R − G)); con il bianco di partenza (R = G = 1)
  non cambia nulla. In Cycles la densità è per unità di lunghezza: un oggetto scalato di s diventa s volte più
  trasparente, e per compensare serve un fattore 1/s (`fb.controlli.fattore_in_colore(1/s)` dà R e G). La scena
  lo usa quando sporocisti, redia, metacercaria, giovane e adulto cambiano scala.

Le istanze dei nodi geometrici (ciglia, spine, follicoli, uova nell'utero) prendono il colore dall'oggetto che le
genera, quindi basta animare quello. Una prima versione leggeva proprietà personalizzate con un nodo Attributo:
con le ~38 000 istanze dell'adulto la memoria di Cycles passava da 0,7 a oltre 9 GB, per questo è stata cambiata.

La coda della cercaria si piega col gruppo di nodi "Flessione a onda" (modificatore `onda`): `Velocità` in rad/s
fa correre l'onda col tempo della scena (nella scena animata 2π·2,5, cioè 2,5 battiti al secondo); `Fase`,
`Angolo`, `Ricciolo` e `Inviluppo` danno la posa. Gli ingressi del modificatore si possono animare: nella scena
la cercaria che esce dalla redia passa dalla coda arrotolata (`Angolo` 0,25, `Ricciolo` 0,8) a quella della
cercaria libera (0,55 e 0) con la stessa fase, così nel cambio di modello le due code coincidono.

`Velocità` va tenuta costante: la fase è `Fase + Velocità · secondi` calcolata sul tempo assoluto, quindi una
`Velocità` che cambia nel tempo fa scattare l'onda.

## Gli stadi

Ogni modulo in `fb/stadi/` dice in testa quali misure vengono dalle fonti e quali sono stime mie. In breve:

| Stadio | Dalle fonti | Stime mie |
|---|---|---|
| Uovo | ellissoidale, opercolato, 130–150 × 60–90 µm (qui 142 × 80); cuscinetto viscoso sotto l'opercolo prima della schiusa | spessore del guscio, diametro dell'opercolo, numero e forma delle cellule vitelline |
| Miracidio | 136 × 74 µm; placche ciliate, papilla apicale, due macchie oculari fuse, ghiandole, cellule germinali | profilo, lunghezza e densità delle ciglia, dimensioni degli organi |
| Sporocisti | sacco a parete sottile nato dal sincizio fra le placche; resti delle macchie oculari; redie che escono dal giorno 11 a 20 °C | lunghezza ~330 µm, parete ~8 µm, numero e dimensione delle redie interne |
| Redia | prima generazione fino a ~3 mm, figlie ~1 mm; collare a 0,14 L dalla punta; faringe con lume ~49 µm; poro di nascita, procrusculi, intestino scuro | lunghezza 2 mm, forma dei procrusculi, contenuto (4 cercarie quasi mature, 2 giovani, 3 embrioni, 8 masse germinali) |
| Cercaria | corpo pieno di ghiandole cistogene; spine sulla parte anteriore; coda senza spine con creste laterali e 32 papille sulla linea ventrale; battito laterale a ~8 Hz | corpo 280 × 210 µm, coda 560 µm, posizione delle ventose, dimensione delle cellule (~13 µm) |
| Metacercaria | parete esterna spessa, color cuoio, dai granuli delle ghiandole cistogene; cisti interna; tappo ventrale | diametro ~250 µm, spessori delle pareti, giovane ripiegata dentro |
| Giovane (NEJ) | spine semplici, ~3000, ad anelli davanti alla ventosa ventrale; intestino a due rami | 290 × 116 µm, spessore 49 µm, dimensione delle spine |
| Adulto | foglia con cono cefalico e spalle; ciechi ramificati; testicoli ramificati uno dietro l'altro; ovario davanti, da un lato; vitellarie laterali; utero corto pieno di uova; spine a più punte | 25 × 10,4 × 1,25 mm, ventose 1,0 e 1,6 mm; rami di ciechi, testicoli e ovario generati da un algoritmo di crescita (space colonization), non copiati da un esemplare; ~4000 follicoli, ~3000 uova nell'utero, ~31000 spine (un adulto vero ne ha di più) |

Le mesh fatte con marching cubes sono semplificate a 300 000 facce al massimo per oggetto (Decimate), per tenere i
file sotto i 50 MB: alla risoluzione delle anteprime non si vede differenza.

## La scena animata

Stessa regia della bozza (tempi in `TL` dentro `anima_ciclo.py`). Gli organismi stanno col dorso in su, come
esemplari adagiati su un piatto girevole; la camera fa due giri attorno all'asse verticale, con una velocità che
varia dolcemente (circa da 4 a 16 gradi al secondo) perché nei momenti principali (cercaria che nuota, giovane,
adulto) l'organismo si veda di fianco e non di testa. Guarda dall'alto: 26° sull'uovo, poi sempre più in alto
fino a 57° sull'adulto, perché un verme piatto visto quasi di taglio sembra una linea. Nella discesa verso il
poro genitale passa sotto l'adulto (fino a −17°) per vederne il lato ventrale, da cui escono le uova, poi risale
seguendo un uovo. L'ultimo fotogramma precede il primo, quindi il film si può ripetere senza stacco.

| s | Cosa succede |
|---|---|
| 0–6 | nell'uovo le cellule vitelline lasciano il posto al miracidio (time-lapse) |
| 6–8 | si apre l'opercolo, il miracidio esce; l'uovo resta indietro |
| 8–14 | il miracidio nuota ruotando sul suo asse |
| 14–18 | perde le placche ciliate e diventa sporocisti |
| 18–22 | la sporocisti cresce, dentro maturano le redie |
| 22–26 | una redia esce dalla parete; la sporocisti resta indietro |
| 26–28 | la redia cresce fino a 2 mm, piena di cercarie ed embrioni |
| 28–32 | la camera si avvicina al poro di nascita: ne esce una cercaria, che comincia a battere la coda |
| 32–37 | la cercaria nuota battendo la coda |
| 37–42 | la coda si stacca e si allontana, il corpo si arrotonda, si forma la cisti |
| 42–49 | la parete esterna si assottiglia, la giovane esce dal tappo ventrale; la cisti resta indietro |
| 49–61 | la giovane cresce fino all'adulto di 25 mm; la camera si allontana |
| 61–63 | l'adulto intero |
| 63–67 | la camera scende sul poro genitale, da cui escono le uova |
| 67–72 | la camera segue un uovo e l'adulto resta indietro: l'ultimo fotogramma precede il primo |

Limiti, detti chiaramente:

- I passaggi fra stadi sono dissolvenze fra modelli diversi nello stesso punto, non deformazioni di una sola
  mesh: la "crescita" della giovane fino all'adulto è un ingrandimento con dissolvenza.
- La coda batte a 2,5 Hz invece dei ~8 Hz reali: a 24 fotogrammi al secondo 8 Hz darebbe tre fotogrammi per
  battito.
- Il nuoto è una posa animata (rotazione del miracidio, oscillazione della cercaria), non una simulazione.
- Le uscite (redia, cercaria, giovane) seguono un percorso; la parete non si apre davvero al passaggio.

## Rigenerare

Servono Python con `bpy` (provato con il modulo `bpy` 5.3.1 da PyPI, Python 3.13), `numpy`, `scipy` e
`scikit-image`. Il Python dentro Blender ha `numpy` ma non `scipy` né `scikit-image`: o si installano lì, o si usa
il modulo `bpy` in un ambiente virtuale.

```
python costruisci_modelli.py -- [--solo uovo,cercaria] [--campioni 48] [--senza-anteprime]
python anima_ciclo.py -- [--anteprima 640x360] [--campioni 16]
```

`anima_ciclo.py` usa solo `bpy`: gira anche dentro Blender (`blender -b -P anima_ciclo.py`).

## Fonti

Articoli (PubMed). Dove il titolo non è riportato, fra parentesi c'è per che cosa l'ho usato:

- Bennett CE (2001). *Fasciola hepatica*: surfaces involved in movement of miracidia and cercariae.
  *J Helminthol*. <https://doi.org/10.1079/joh200024>
- Køie M, Christensen NØ, Nansen P (1976). Stereoscan studies of eggs, free-swimming and penetrating miracidia
  and early sporocysts of *Fasciola hepatica*. <https://doi.org/10.1007/BF00380530>
- Køie et al. (1977) (superficie di cercaria e giovane, formazione della cisti e tappo ventrale).
  <https://doi.org/10.1007/BF00390120>
- Bennett (1975), *J Parasitol* 61:892, PMID 1185431 (spine e tegumento durante la crescita); Bennett (1975),
  *J Parasitol* 61:886, PMID 1185430 (movimento della giovane).
- Buzzell (1983) (ghiandole della sporocisti giovane). <https://doi.org/10.1017/s0022149x00009317>
- Wilson e Draskau (1976) (uscita delle redie dalle sporocisti). <https://doi.org/10.1017/s0031182000049465>
- Préveraud-Sindou et al. (1994) (dove si fermano le sporocisti). <https://doi.org/10.1007/BF02351877>
- Augot et al. (1999) (misure delle redie). <https://doi.org/10.1017/S0022149X99000037>
- Dar et al. (2003). *Fasciola hepatica* and *Fasciola gigantica*: comparative morphometric studies on the
  redial stage of both species. <https://doi.org/10.1007/s00436-003-0966-7>
- Rondelaud et al. (2004) <https://doi.org/10.1007/s00436-004-1191-8> e Belfaiza et al. (2004)
  <https://doi.org/10.1079/joh2003213> (generazioni di redie).
- Han Hsu (1986) (pareti della metacercaria, tappo ventrale). <https://doi.org/10.1016/0304-4017(86)90049-x>
- Mohamed et al. (1999), PMID 12561923 (superficie della metacercaria di *F. gigantica*).
- Hussein A-NA, Hassan IM, Khalifa RMA (2010). Development and hatching mechanism of *Fasciola* eggs.
  *Saudi J Biol Sci* 17(3):247–251. <https://doi.org/10.1016/j.sjbs.2010.04.010>
- Schmidt J (1998). Glycan vesicle formation in vitellocytes and hatching vacuoles in eggs of *Echinostoma
  caproni* and *Fasciola hepatica*. *Tissue Cell* 30(4):416–426. <https://doi.org/10.1016/s0040-8166(98)80056-6>

Pagine web e manuali: CDC DPDx, Fascioliasis (<https://www.cdc.gov/dpdx/fascioliasis/index.html>) per le misure
di uovo e adulto; l'anatomia generale dell'adulto (posizione degli organi) è quella dei manuali di
parassitologia. Altre fonti del ciclo sono nel README di `fasciola/`.
