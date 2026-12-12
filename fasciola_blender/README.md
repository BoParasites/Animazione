# Il ciclo vitale di *Fasciola hepatica* in Blender

Modelli 3D di tutti gli stadi, uno per file; una clip breve per stadio, con il movimento preso dal video di
riferimento; una scena animata di 72 s che li collega come la bozza (`fasciola_ciclo_3d_bozza.mp4`): fondo nero,
camera che gira lentamente attorno all'organismo, che resta al centro e diventa lo stadio successivo. Nessuna
scritta.

Stato: il lavoro attuale è l'animazione dedicata all'adulto (`anima_adulto.py`, sezione "L'adulto da vicino"):
una ripresa continua che parte dal verme intero e arriva alle spine del tegumento. Il film del ciclo completo
(`../fasciola_ciclo_blender.mp4`, anteprima a 640×360) è fermo alla versione precedente e non viene più
sviluppato.

| File | Cosa contiene |
|---|---|
| `modelli/01_uovo.blend` … `09_adulto.blend` | un modello per file, con camera, luci e impostazioni di Cycles |
| `anteprime/*.png` | un'immagine per modello (1280×720, 48 campioni) |
| `fasciola_adulto.blend` | l'adulto da vicino: 900 fotogrammi a 24 fps, una sola ripresa continua (vedi sotto) |
| `../fasciola_adulto.mp4` | il film renderizzato da questa scena (960×540, 8 campioni) |
| `anima_adulto.py` | rigenera `fasciola_adulto.blend` |
| `fasciola_ciclo.blend` | la scena animata (1728 fotogrammi a 24 fps); collega le mesh dai file di `modelli/` |
| `../fasciola_ciclo_blender.mp4` | il film renderizzato da questa scena, in qualità di anteprima (640×360, 4 campioni, con la post-produzione) |
| `stadi_uno_per_uno.mp4` | le nove clip una dopo l'altra (960×540, 8 campioni, 5 s ciascuna, con la post-produzione) |
| `costruisci_modelli.py` | rigenera `modelli/` e `anteprime/` |
| `anima_stadi.py` | una scena per stadio (`clip/NN_stadio.blend`, non salvata nel repository) con movimento, profondità di campo e detriti sospesi; con `--render` i fotogrammi |
| `post_micro.py` | post-produzione dei fotogrammi di una clip: morbidezza, alone, aberrazione cromatica, vignettatura, grana |
| `anima_ciclo.py` | rigenera `fasciola_ciclo.blend` |
| `fb/` | il codice: geometria (`core`, `sdf`), nodi geometrici (`gn`), materiali (`mat`, `controlli`), luci e camera (`rig`), rumore liscio per il movimento (`moto`), un modulo per stadio (`stadi/`) |

![anteprime](anteprime/09_adulto.png)

## L'adulto da vicino

`anima_adulto.py` costruisce `fasciola_adulto.blend`: solo l'adulto, 37,5 s (900 fotogrammi a 24 fps), un'unica
ripresa continua. Niente stacchi, niente dissolvenze, niente profondità di campo: tutto quello che si vede è
geometria a fuoco. Fondo nero, nessuna scritta. Il verme resta fermo al centro e respira appena (i margini
ondeggiano, la sezione si gonfia di poco; stesse onde per corpo, spine e papille). Le luci sono agganciate alla
camera, quindi l'aspetto non cambia quando la camera passa sotto il verme; il colore viene da un'unica mappa
dipinta, la stessa in tutte le inquadrature.

| s | Cosa si vede |
|---|---|
| 0–4 | il verme intero dall'alto, di tre quarti, la camera gira piano |
| 4–9 | la camera scende al margine destro e lo guarda quasi di taglio: lo spessore (circa 1,4 mm al centro, la lamina sottile al bordo) e le pieghe del margine |
| 9–12 | passa sotto il margine, verso il ventre e la testa |
| 12–16 | la ventosa ventrale: cupola muscolare, labbro, lume profondo; accanto il poro genitale |
| 16–22 | il cono cefalico e la ventosa orale, con l'anello di papille sul labbro |
| 22–26,5 | le spine del tegumento accanto alla ventosa orale, con un'inquadratura larga circa 0,2–0,3 mm |
| 26,5–36,5 | allontanamento senza stacchi fino al verme intero, visto questa volta dal ventre di tre quarti: il campo di spine si allarga, entrano la ventosa orale, il poro genitale e la ventosa ventrale, poi tutta la foglia (la larghezza dell'inquadratura cresce in modo esponenziale, con partenza e arrivo dolci; il punto guardato si sposta in proporzione, così niente schizza via dall'inquadratura) |
| 36,5–37,5 | fermo sul verme intero, che respira |

Il modello è `fb/stadi/adulto_vicino.py`: la stessa foglia di `adulto.py` (sagoma, spessori, colori misurati sul
video, margine dal SEM) con il dettaglio che regge da vicino.

- Ventose scolpite come coppe (SEM dell'adulto, Parasitol Res 2009, 105:757, figg. 1, 7 e 11): la ventrale è una
  cupola rilevata all'altezza delle spalle, con un labbro spesso e un lume profondo; l'orale è un'apertura ovale
  con il labbro rilevato sulla faccia ventrale dell'apice, che qui è arrotondato. Il poro genitale è un buchino
  di circa 35 × 25 µm quasi a filo del tegumento, al bordo anteriore della cupola della ventrale (SEM del cono e
  della ventrale ricevuto, pannello C); niente papilla e niente alone scuro dipinto attorno. Dove la cupola è
  muscolo il colore è più chiaro e ci sono strie radiali e concentriche; il lume è scuro.
- La maglia del corpo (circa 960 000 facce) è infittita attorno alla ventosa ventrale e al poro genitale, con una
  deformazione liscia della griglia dei parametri: le pareti ripide restano senza sfaccettature anche da vicino.
- Spine: circa 64 500 linguette coperte dal tegumento, come nel pannello D (×300) del SEM ricevuto: la parte
  anteriore nasce sotto la pelle e ci si raccorda con un angolo basso, quella posteriore si solleva in un bordo
  libero arrotondato, appena appuntito, che fa ombra sotto di sé. Hanno il colore del tegumento attorno (la tinta
  è tarata confrontando i pixel delle spine e della pelle nei fotogrammi di prova). Attorno alla ventrale e sulle
  spalle sono distanti circa 64 µm (pannelli C e D); sul cono, verso la ventosa orale, diventano piccole e fitte,
  circa 24 µm di passo (pannello B); dietro sono rade e piccole (fig. 6 del SEM del 2009). File trasversali a
  quinconce (fig. 11 del SEM del 2009; nel video, a 0:42–0:51, si vedono come punti chiari in file regolari).
  Mancano sulla cupola della ventosa ventrale e subito davanti, dove il SEM del 2009 mostra tegumento liscio con
  papille sensoriali (qui ~330 piccole cupole, più un anello sul labbro della ventosa orale).
- Tegumento: pieghe trasversali corte e interrotte (~70 µm), pieghe fini (16 µm) con una grana di celle di ~9 µm,
  ondulazioni lente; le scale fini si spengono quando un pixel ne copre più di un quarto del passo, così da
  lontano non sfarfallano. Velo bagnato leggero sopra il tessuto (foto dal vivo).

Stime mie, non misure: dimensioni delle spine (circa 24 µm di larghezza e 45 µm fuori dalla pelle attorno alla
ventrale, 0,38 volte tanto sul cono), passi delle file (64 µm e 24 µm, fino a circa 3,4 volte dietro), lette
a occhio sulle barre di scala dei pannelli B, C e D; altezza della punta sopra la pelle (7 µm); altezza della
cupola (320 µm) e profondità del lume (760 µm) della ventosa ventrale, misure di ventosa orale e poro; numero e
posizione delle papille; ampiezze del rilievo fine. Non so da quale zona del corpo venga il pannello D.

Limiti: il colore è quello del video (ocra e bruno), non quello, più bianco-crema, della foto dal vivo che mi è
arrivata; il ventre esce più scuro e più ambrato del dorso (la tinta resta la stessa, la luminosità scende di
circa il 40 % nei due secondi in cui la camera passa sotto il margine, verso i 9–10 s: non è un salto, ma si
vede); da vicino il tessuto resta più liscio del SEM, perché la diffusione sotto la superficie ammorbidisce il
rilievo fine; le spine, viste da vicino, sono più lisce e più regolari di quelle del SEM; il verme non si sposta e non
si contrae davvero (respira e basta); gli organi interni non ci sono, si vedono solo come chiazze di colore
attraverso il tegumento.

Tempo misurato del render di `../fasciola_adulto.mp4` (960×540, 8 campioni, CPU a 4 core): 900 fotogrammi in
3 h 28 min (2 h 23 min per i primi 636, 1 h 5 min per l'allontanamento), in media 13,8 s a fotogramma (circa 6–8 s
nelle inquadrature da lontano, 15–22 s in quelle ravvicinate). Codifica: H.264, CRF 18, 11,6 MB.

Visto intero dal ventre, alla fine, il verme mostra le pieghe ad arco dietro la ventosa ventrale come cerchi
quasi concentrici: sono nel modello da prima, ma da lontano si leggono come un bersaglio.

## Aprire e renderizzare

I file sono salvati con Blender 5.3 (modulo `bpy` 5.3.1). Si aprono con Blender 5.3 o successivo; con versioni
precedenti non è detto. Il rendering è Cycles; la scena usa solo la CPU, ma in Blender si può passare alla GPU
(Preferenze > Sistema) senza cambiare altro.

- Un modello: aprire il file e premere F12.
- Il film: aprire `fasciola_ciclo.blend` (la cartella `modelli/` deve stare accanto) e fare Render > Render
  Animation; i fotogrammi PNG vanno in `fotogrammi/`. Da terminale: `blender -b fasciola_ciclo.blend -a`.

Tempi misurati qui, su CPU (4 core): anteprima dell'adulto a 1280×720 e 48 campioni 99 s (memoria massima
0,8 GB), redia circa 1 minuto, cercaria meno di un minuto. Per il film con i modelli attuali, a 640×360 con 4
campioni (il video di anteprima): 1728 fotogrammi in 1 h 1 min, in media 2,1 s a fotogramma, più circa 9 minuti
di post-produzione e codifica. Con i modelli precedenti, a 960×540 e 8 campioni, erano state 5 h 49 min (da 2 s
a circa 60 s a fotogramma, il massimo attorno a 41 s, cercaria e metacercaria insieme); memoria massima circa
1,2 GB. Il file è impostato a 1280×720 e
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
  campo scuro. Le luci sono figlie della camera. Gli stadi opachi (corpo della cercaria, cisti, adulto) al buio
  del campo scuro sarebbero neri: per loro la luce frontale sale e il controluce scende (nei modelli la variabile
  `LUCI` del modulo; nella scena le chiavi `LUCE_DIETRO` e `LUCE_DAVANTI` in `anima_ciclo.py`).
- I tessuti trasparenti sono volumi (Principled Volume) dentro superfici trasparenti con riflessi di Fresnel
  calcolati rispetto all'acqua; granuli, cellule e chiazze sono trame procedurali in coordinate dell'oggetto.
- I tessuti opachi (adulto, corpo della cercaria, guscio della cisti) sono superfici Principled con diffusione
  sotto la superficie (subsurface); l'adulto ha colori e rilievi fini dipinti in due immagini generate dal codice e
  salvate dentro il file .blend. I lembi del margine e le pieghe ad arco dell'adulto invece sono geometria, e una
  luce radente agganciata alla camera (`radente` in `LUCI`) li mostra. Le luci dell'adulto sono tarate in modo
  che il render abbia la stessa luminosità media dei fotogrammi del video (mediana circa 117 su 255).
- Nelle clip (`anima_stadi.py`) la profondità di campo è sottile, come in un microscopio: l'apertura per stadio è
  `APERTURA` nel modulo (raggio dell'apertura diviso la dimensione dell'oggetto), e il piano di fuoco si sposta
  piano avanti e indietro. `post_micro.py` aggiunge quello che l'ottica e la telecamera aggiungono a un'immagine
  vera; l'alone è ridotto per l'adulto (`ALONE`), che nel video è ripreso a occhio nudo e non ne ha.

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
fa correre l'onda col tempo della scena; `Fase`, `Angolo`, `Ricciolo` e `Inviluppo` danno la posa. Gli ingressi
del modificatore si possono animare. Nella scena animata la cercaria ha `Velocità` 0 e una `Fase` animata
(l'integrale della frequenza, circa 4,5 battiti al secondo durante gli scatti e meno nelle pause), così la
frequenza può cambiare senza scatti; `Angolo` sale negli scatti (fino a circa 1,05 rad) e scende nelle pause,
quando la coda resta distesa.

Con `Velocità` diversa da 0 va tenuta costante: la fase è `Fase + Velocità · secondi` calcolata sul tempo
assoluto, quindi una `Velocità` che cambia nel tempo fa scattare l'onda.

## Gli stadi

Ogni modulo in `fb/stadi/` dice in testa quali misure vengono dalle fonti, che cosa è preso dal video di
riferimento e quali sono stime mie. Il video è *Life cycle of the Liver Fluke (Fasciola hepatica)* (Bennett &
Barlow 2021, Ridgeway Research, <https://youtu.be/CV5liUm5it4>): l'ho usato solo per guardare forme, colori,
proporzioni e movimenti, misurando sagome e colori sui fotogrammi; nessuna sua immagine è dentro i modelli o il
film. Sporocisti e redie nel video non ci sono (si vedono solo i miracidi che si attaccano alla lumaca e perdono le
placche): per quei due stadi restano le fonti scritte. In breve:

| Stadio | Dal video | Dalle fonti | Stime mie |
|---|---|---|---|
| Uovo | ambrato, circa 1,8:1, opercolo a un polo; il miracidio esce strizzandosi dall'opercolo aperto | ellissoidale, opercolato, 130–150 × 60–90 µm (qui 142 × 80); cuscinetto viscoso sotto l'opercolo prima della schiusa | spessore del guscio, diametro dell'opercolo, numero e forma delle cellule vitelline |
| Miracidio | allungato (circa 2,3:1), più largo davanti, papilla conica; macchia oculare a X scura; ciglia appena visibili | lunghezza 136 µm; placche ciliate, papilla apicale, due macchie oculari fuse, ghiandole, cellule germinali | larghezza 59 µm (dal video; la fonte dà 74), lunghezza (4,5 µm) e densità delle ciglia, dimensioni degli organi |
| Sporocisti | (da una foto a fresco ricevuta: sacco pieno di cellule e granuli) solo i miracidi appena attaccati alla lumaca, che perdono le placche: sacchi traslucidi col bordo chiaro e granuli dentro (usati per la resa della parete) | sacco a parete sottile nato dal sincizio fra le placche; resti delle macchie oculari; redie che escono dal giorno 11 a 20 °C | lunghezza ~330 µm, parete ~8 µm, numero e dimensione delle redie interne |
| Redia | — | prima generazione fino a ~3 mm, figlie ~1 mm; collare a 0,14 L dalla punta; faringe con lume ~49 µm; poro di nascita, procrusculi, intestino scuro | lunghezza 2,6 mm (scelta perché la cercaria, che esce col suo corpo di 250 µm, stia in proporzione), forma dei procrusculi, contenuto (4 cercarie quasi mature con la coda distesa, 2 giovani, 3 embrioni, 8 masse germinali) |
| Cercaria | corpo a disco bruno, opaco e granuloso, con un anello più chiaro attorno alla ventosa ventrale; coda lunga almeno 3,5 volte il corpo, spessa (0,3 della larghezza del corpo), rosata, traslucida, con una striscia chiara assiale, a onde a S ampie | corpo pieno di ghiandole cistogene; coda con creste laterali e 32 papille sulla linea ventrale; battito laterale | corpo 280 × 250 × 80 µm a coppa, coda 980 µm larga 92 µm alla base, colori |
| Metacercaria | sfera bruno scura con un alone chiaro sfrangiato; dopo la digestione resta una sfera trasparente a parete doppia, con la giovane ripiegata e piena di granuli rifrangenti | parete esterna spessa, color cuoio, di fibrille dai granuli delle ghiandole cistogene; cisti interna; tappo ventrale | guscio 230 µm, alone fino a 290 µm, cisti interna 190 µm con parete di 10 µm, giovane all'80 % ripiegata |
| Giovane (NEJ) | allungata e molto contrattile (da 2:1 a 6:1), testa arrotondata, traslucida, granuli rotondi rifrangenti in due fasce | spine semplici, ~3000, ad anelli davanti alla ventosa ventrale; intestino a due rami; movimento con le ventose e onde peristaltiche | 330 × 80 µm a riposo, 150 granuli, spine di 2,2 µm |
| Adulto | foglia larga, più larga a circa 0,7 della lunghezza dalla coda; opaca, giallo-ocra al centro e davanti, bruno-ocra ai fianchi e dietro (colori misurati sui fotogrammi); cono chiaro fra spalle arrotondate; margine a lembi che si piegano in su e in giù (dal SEM dell'adulto intero: margine laterale quasi dritto, interrotto da pieghe trasversali corte; nel modello i lembi sono bassi e ci sono 13 pieghe per lato a distanze casuali); macchia rosso-bruna (utero) alla base del cono; pieghe ad arco dietro la ventosa ventrale; linea mediana bianca nella metà posteriore; ventaglio di strie nella punta | foglia con cono cefalico e spalle; utero corto pieno di uova dietro la ventosa ventrale; spine | 22 mm di lunghezza; numero e ampiezza dei lembi e degli archi; colori dell'albedo tarati sul render (immagini generate dal codice, non prese dal video); organi interni non modellati, perché l'adulto vivo è opaco |

Le mesh fatte con marching cubes sono semplificate a 300 000 facce al massimo per oggetto (Decimate), per tenere i
file sotto i 50 MB: alla risoluzione delle anteprime non si vede differenza.

## La scena animata

Stessa regia della bozza (tempi in `TL` dentro `anima_ciclo.py`). Gli organismi stanno col dorso in su, come
esemplari adagiati su un piatto girevole; la camera fa due giri attorno all'asse verticale, con una velocità che
varia dolcemente (circa da 4 a 16 gradi al secondo) perché nei momenti principali (cercaria che nuota, giovane,
adulto) l'organismo si veda di fianco e non di testa. Guarda dall'alto: 26° sull'uovo, poi sempre più in alto
fino a 57° sull'adulto, perché un verme piatto visto quasi di taglio sembra una linea. Nella discesa sul poro
genitale resta sopra l'adulto, di tre quarti (da 57° a 43°): una versione precedente passava sotto il verme e,
di taglio, il margine ondulato da vicino sembrava una lasagna. Le uova escono da sotto il margine verso la camera,
che poi ne segue una. L'ultimo fotogramma precede il primo, quindi il film si può ripetere senza stacco.

| s | Cosa succede |
|---|---|
| 0–6 | nell'uovo le cellule vitelline lasciano il posto al miracidio (time-lapse) |
| 6–8 | si apre l'opercolo, il miracidio esce; l'uovo resta indietro |
| 8–14 | il miracidio nuota ruotando sul suo asse |
| 14–18 | perde le placche ciliate, rallenta e si ferma; la parete della sporocisti nasce con la sua forma e si gonfia nel sacco |
| 18–22 | la sporocisti cresce, dentro maturano le redie |
| 22–26 | una redia esce dalla parete; la sporocisti resta indietro |
| 26–28 | la redia cresce fino a 2,6 mm, piena di cercarie ed embrioni |
| 28–31 | la camera si avvicina al poro di nascita: una cercaria scivola dentro la redia e ne esce dal poro, la coda per ultima |
| 31–37 | la cercaria nuota a scatti, con la coda distesa nelle pause, e si allontana; la redia esce dall'inquadratura |
| 37–42 | la coda si stacca e si allontana, il corpo si arrotonda in sfera e attorno cresce la cisti bruna con l'alone di fibrille |
| 42–49 | il guscio scuro sparisce (digestione) e resta la cisti interna trasparente; la giovane esce contratta dal tappo, si distende e si piega a onde; la cisti resta indietro |
| 49–53 | la giovane si allunga e si accorcia, poi comincia a crescere; la camera si allontana |
| 53–58 | crescendo cambia forma: si allarga dietro, fa le spalle e il cono, si appiattisce e piega il margine |
| 57–60 | il corpo diventa opaco e color crema (le ghiandole vitelline e l'utero lo riempiono): è l'adulto di 22 mm |
| 61–63 | l'adulto intero |
| 63–67 | la camera scende verso il poro genitale; le uova escono da sotto il margine del corpo |
| 67–72 | la camera segue un uovo e l'adulto resta indietro: l'ultimo fotogramma precede il primo |

Limiti, detti chiaramente:

- La giovane diventa adulto deformandosi davvero: corpo, intestino e granuli hanno una chiave di forma con la
  sagoma dell'adulto (stessa superficie parametrica, stessa griglia; `muta_in_adulto` in `anima_ciclo.py`).
  Solo il cambio da trasparente a opaco è una dissolvenza (2,4 s), quando le due forme coincidono.
- Miracidio → sporocisti: parete, cavità e resti delle macchie oculari della sporocisti hanno una chiave di forma
  con la forma del corpo del miracidio fermo (`muta_in_sporocisti`: stessa frazione della lunghezza e stesso
  angolo attorno all'asse, raggio scalato con raggi lanciati sulle due superfici). Il miracidio svanisce mentre la
  parete compare con la sua forma; da lì la parete si gonfia. Gli organi interni del miracidio però svaniscono,
  non diventano quelli della sporocisti.
- Cercaria → cisti: il corpo ha una chiave di forma 'sfera' (si arrotonda), poi il guscio della cisti compare
  attorno; il guscio stesso cresce in dissolvenza, non si deposita strato per strato.
- La cercaria esce dalla redia lungo un percorso (modificatore Curve) che passa dal poro di nascita, subito dietro
  il collare: corpo e coda lo seguono. Il poro si apre attorno alla sezione che sta passando e si richiude dopo
  (gruppo di nodi 'Poro che si apre' in `fb/gn.py`); la redia esce allo stesso modo da un'apertura nella punta
  anteriore della sporocisti. Se *F. hepatica* abbia un vero canale di nascita nella sporocisti o se la parete si
  laceri non l'ho verificato: l'apertura che si richiude è una scelta di regia.
- La coda batte a circa 4,5 Hz negli scatti (con un rumore del 15 %) invece dei ~8 Hz reali: a 24 fotogrammi al
  secondo 8 Hz darebbe tre fotogrammi per battito.
- Il nuoto è una posa animata (rotazione del miracidio, oscillazione della cercaria), non una simulazione.
- L'uscita della giovane dalla cisti segue un percorso rettilineo attraverso il tappo; lì la parete non si apre.

## Rigenerare

Servono Python con `bpy` (provato con il modulo `bpy` 5.3.1 da PyPI, Python 3.13), `numpy`, `scipy` e
`scikit-image`. Il Python dentro Blender ha `numpy` ma non `scipy` né `scikit-image`: o si installano lì, o si usa
il modulo `bpy` in un ambiente virtuale.

```
python costruisci_modelli.py -- [--solo uovo,cercaria] [--campioni 48] [--senza-anteprime]
python anima_ciclo.py -- [--anteprima 640x360] [--campioni 16]
python anima_adulto.py -- [--anteprima 640x360] [--campioni 8] [--senza-spine]
python anima_stadi.py -- [--solo 06,09] [--secondi 5] [--res 960x540] [--campioni 8] [--render] [--fotogrammi 1,60]
python post_micro.py clip/09_adulto [--forza 1.0] [--alone 0.25]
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

Video di riferimento: Bennett CE, Barlow J (2021). *Life cycle of the Liver Fluke (Fasciola hepatica)*.
Ridgeway Research. <https://youtu.be/CV5liUm5it4> (forme, colori, proporzioni e movimenti di tutti gli stadi
tranne sporocisti e redia).

Pagine web e manuali: CDC DPDx, Fascioliasis (<https://www.cdc.gov/dpdx/fascioliasis/index.html>) per le misure
di uovo e adulto; l'anatomia generale dell'adulto (posizione degli organi) è quella dei manuali di
parassitologia. Altre fonti del ciclo sono nel README di `fasciola/`.
