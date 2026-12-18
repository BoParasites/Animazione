# Confronto fra gli scolici di *Taenia solium*, *T. asiatica* e *T. saginata*

Animazione 3D (Blender/Cycles) con lo stesso stile, gli stessi materiali e le stesse impostazioni di
render della *T. solium* v3 (`taenia_solium/`, branch `claude/brave-brown-8xu217`). Ci sono solo i tre
scolici con un tratto di collo, su sfondo nero, alla stessa scala e con la stessa luce.

La verifica delle differenze sulle fonti è in [`FONTI.md`](FONTI.md).

## Cosa è stato ripreso dalla *T. solium*

| file | origine | cosa cambia |
|---|---|---|
| `blender/scolice.py` | `taenia_solium/blender/scolice.py` | `imposta(specie)` sceglie l'apice; il collo finisce chiuso a 2,9 mm (fuori campo); niente dipendenza da `modello.py` |
| `blender/scena.py` | `taenia_solium/blender/scena.py` | materiali (`tissue_material`, `hook_material`), mondo e luci **identici** (controllato con `diff`); niente strobilo, atlante, groviglio né piano sotto |
| `blender/denoise_temporale.py` | identico | — |

Render: Cycles su CPU, 1920×1080, 24 fps, 48 campioni, campionamento adattivo 0,025, OIDN, AgX, PNG a
16 bit, rimbalzi diffuso 1 / lucido 2, clamp dell'indiretto 4, sfocatura di movimento spenta, FOV
verticale 30°, profondità di campo da macro, luci solidali con la camera.

## Le tre teste

- **solium**: lo scolice della v3, invariato. Rostello a cupola, 13 + 13 uncini.
- **asiatica**: rostello inerme, una cupola bassa e liscia che sporge di ~0,07 mm. Niente uncini e
  niente verruche (che nelle fonti stanno sulla vescicola del cisticerco). La forma del rostello è una
  **stima**: le fonti lette non la descrivono.
- **saginata**: niente rostello. L'apice è quello del corpo, senza fossetta.

Le tre hanno la **stessa dimensione** (largo ~0,8 mm), perché le fonti lette non danno una differenza
di dimensione affidabile (vedi `FONTI.md`). Le aperture delle ventose e le grinze cambiano da una testa
all'altra, così non sembrano copie. È una scelta estetica, non un carattere di specie.

## Comandi

Ambiente: Python 3.13 con `bpy` 5.3, `numpy`, `scikit-image`, `opencv-python-headless`; ffmpeg.

Immagini fisse (`affiancati`, `apicale`, `primo_solium`, `primo_asiatica`, `primo_saginata`):

```bash
python blender/scena.py --anteprima affiancati,apicale,primo_asiatica --campioni 48
```

Sequenza breve per controllare lo sfarfallio (giro lento alla velocità prevista dalla regia):

```bash
python blender/scena.py --fotogrammi 0:16 --prova primo_solium
```

La geometria di ogni scolice (marching cubes a 5 µm) è calcolata una volta, in circa 2 minuti, e resta
in `blender/cache/`.

## Tempi misurati

CPU a 4 core, 1080p, 48 campioni:

| inquadratura | s/fotogramma |
|---|---|
| i tre affiancati, di fronte | 161 |
| i tre dall'alto | 93–111 |
| primo piano sull'apice (una testa) | 113–122 |
| sequenza di prova, primo piano | 97–115 |
| sequenza di prova, i tre affiancati | 128–155 |

Sfarfallio misurato sulle sequenze di prova (differenza fra fotogrammi consecutivi riallineati con il
flusso ottico, solo sul soggetto, media in livelli su 255):

| sequenza | senza filtro | con `denoise_temporale.py` (raggio 2, sigma 0,02) |
|---|---|---|
| primo piano (solium) | 1,16 | 0,48 |
| i tre affiancati | 1,57 | 0,66 |

Il residuo che resta sta nei riflessi del velo umido che scorrono sulle grinze mentre la camera gira, e
sui contorni. Sui contorni è in parte un errore della misura: lì il flusso ottico sbaglia.

## Regia

32 s, 768 fotogrammi. Combina le idee 1, 3 e 2 della scheda di passaggio:

| tempo | inquadratura |
|---|---|
| 0–6 s | i tre affiancati, di fronte: carrellata lenta in avanti |
| 6–11 s | la camera sale sopra i tre fino alla vista dall'alto; gli scolici si girano appena verso di lei (al massimo ~14°) |
| 11–13 s | fermo sui tre apici |
| 13–28 s | primo piano dell'apice, **stessa inquadratura** per le tre specie, con un giro lento continuo; solium → asiatica → saginata (5 s ciascuna), ogni cambio passa dal nero in 1 s |
| 28–32 s | ritorno ai tre dall'alto passando dal nero, fermo per le etichette |

Le etichette si aggiungono in montaggio, non nel render. I tempi esatti sono in `scena.py` (`strati()`). Nei cambi ogni specie si renderizza da
sola nella stessa posizione e con la stessa camera. In ogni secondo di cambio la prima immagine si
spegne nel primo mezzo secondo e la seconda si accende nel secondo, quindi c'è un fotogramma nero.

Durata del render, **stima** dai tempi misurati: circa 22 ore a questa velocità, quindi 20–30 ore.
Nella solium la velocità della macchina è cambiata fino a 1,7 volte fra una sessione e l'altra. Il
filtro temporale richiede in più circa mezz'ora.

## Render completo

```bash
(setsid nohup blender/render.sh /percorso/python < /dev/null > blender/out/render.log 2>&1 &)
```

`render.sh` rilancia `scena.py --regia` finché tutti gli strati non ci sono (salta quelli già fatti),
poi `monta.py` compone le dissolvenze, `denoise_temporale.py` riduce lo sfarfallio e ffmpeg scrive
`confronto_scolici.mp4`. Gli strati sono 694 render: i fermi dall'alto sono un fotogramma solo, ripetuto.

Tempi reali del render completo (dicembre 2026):

| fase | tempo |
|---|---|
| 694 render, dal primo all'ultimo | 19 h 30 min di orologio, comprese due ripartenze dopo il riavvio del container |
| media per render | circa 115 s nella carrellata, 90–110 s nei primi piani |
| montaggio delle dissolvenze | 2 min |
| filtro temporale | 12 min |
| codifica ffmpeg | meno di 1 min |

Prima versione: dissolvenze incrociate dirette. Due difetti, corretti nel montaggio senza rifare i
render:

- Fra un primo piano e l'altro le teste non coincidono in tutti i punti. Dove una specie aveva
  tessuto e l'altra sfondo nero, a metà della dissolvenza il pixel diventava grigio. Nel passaggio
  solium → asiatica il rostello armato sembrava un disco scuro per circa mezzo secondo.
- La dissolvenza finale dal primo piano della saginata al fermo dall'alto mescolava due inquadrature
  molto diverse e per un attimo risultava confusa.

Ora ogni cambio di inquadratura passa dal nero (`strati()` in `scena.py`).
