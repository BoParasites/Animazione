# Taenia saginata adulta — animazione 3D (Blender / Cycles)

*Taenia saginata* adulta su sfondo nero, con zoom continuo dal verme intero allo scolice.
Pipeline e parametri sono quelli della *T. solium* v3 (`../taenia_solium/`, vedi il suo README):
stessi materiali, luci, colore, micro-rugosità, sezione delle proglottidi, contrazioni,
simulazione del groviglio, impostazioni di render e filtro temporale.
Cambia solo quello che è diverso nella specie, più la regia della parte finale.

**Stato:** codice pronto, anteprime fatte. Il render completo (720 fotogrammi, stimato in 50–60 ore
su 4 core) non è ancora stato lanciato.

## Sequenza (30 s)

| tempo | inquadratura |
|---|---|
| 0–6,5 s | campo largo: lo strobilo (~5,8 m) ammassato su se stesso; testa e collo sollevati sopra il mucchio |
| 6,5–17,5 s | zoom continuo dal mucchio fino allo scolice (come in *solium*) |
| 17,5–23,5 s | rotazione attorno allo scolice: le ventose di profilo e di tre quarti |
| 23,5–30 s | **nuovo**: la camera sale sopra l'asse della testa (~16° fuori asse) e si avvicina: vista apicale con le quattro ventose a croce attorno all'apice inerme. Durante l'avvicinamento gira piano attorno all'asse, poi si ferma (ultimo secondo e mezzo fermo) |

In *solium* il finale era la vista apicale della corona di uncini. Qui gli uncini non ci sono:
il soggetto del finale diventa proprio l'assenza dell'armatura (scolice "inerme") con le quattro ventose.
Da 12–16° dall'asse si vedono tutte e quattro; a 30° le due lontane restano dietro il bordo dell'apice.

## Cosa cambia rispetto a *T. solium*

| carattere | *T. solium* (v3) | *T. saginata* (qui) | fonte / stato |
|---|---|---|---|
| proglottidi | 900 | **1100** | fonti: 1000–2000 → valore scelto dentro l'intervallo |
| lunghezza | ~3,4 m | **~5,8 m** | fonti discordi: CDC DPDx "usually 5 m or less" (fino a 25 m); scheda clinica CDC "usually 4–12 m"; Wikipedia "normally 4 to 10 m". 5,8 m sta dentro gli ultimi due, sopra il "di solito" di DPDx |
| gravide | ~12 × 5,5 mm | **~17 × 6 mm** (mediana; 12–23 × 4–7 con le contrazioni) | tabella morfologica CDC DPDx: "16-20 mm long × 5-7 mm wide" |
| larghezza massima (mature) | ~6,4 mm | ~7,5 mm (con le contrazioni fino a 7,9) | **stima** (raccordo fra immature e gravide) |
| rami uterini | 7–13 per lato | **15–20 per lato**, sottili e fitti, che si biforcano | tabella CDC DPDx: "15-20 main lateral branches on each side"; pagina DPDx: "12-30 lateral branches". La biforcazione e lo spessore dei rami sono a occhio |
| ovaio | trilobato (lobo accessorio) | **bilobato** | solo fonti secondarie (Wikipedia: "the ovaries are bilobed"); non verificato su fonte primaria |
| sfintere vaginale | assente | presente, **non disegnato** | Verster 1967 (dall'estratto); non si vede per trasparenza |
| scolice | ~1 mm, 4 ventose + rostello armato | **~1,4 mm**, 4 ventose grandi, **niente rostello né uncini** | tabella CDC DPDx: "1 to 2 mm in diameter. Rounded or slightly pyriform. 4 Cup-like [suckers]. Does not have a rostellum or hooks"; pagina DPDx: "four large suckers" |
| apice dello scolice | rostello a cupola | appena convesso, con una lieve depressione centrale | una sola fonte (dispensa universitaria) per la depressione: **da confermare** |
| ventose | ~0,44 mm | in proporzione 1,12 volte più grandi, più vicine all'apice e rivolte più in avanti | **stima a occhio** ("four large suckers" nel CDC, nessun diametro trovato) |
| collo | 6 mm (indicativo) | **10 mm** di lunghezza, largo ~0,7 mm | lunghezza: **stima**, nessuna misura trovata. Larghezza: ADW, "a neck about half as wide as the scolex" (qui 0,71 su 1,43 mm) |
| groviglio | area 46 × 36 mm, 1,5 s di caduta | area 63 × 49 mm, 2,1 s di caduta, pieghe e torsioni in proporzione alla lunghezza | stessa fisica; solo scalata (vedi `pila.py`) |

Lo scolice è il modello di *solium* (forma già messa a punto contro l'aspetto "di cera")
ingrandito di 1,55 volte (`SC_T` in `modello.py`), senza rostello né uncini e con le ventose
ritoccate come sopra. Collo e primo tratto del nastro sono in scala con la testa; la camera di primo
piano è 1,55 volte più lontana, così l'inquadratura relativa e la profondità di campo restano quelle di *solium*.

Non cambiati (nessuna differenza di specie che si veda, o nessuna fonte): colore, materiali, luci,
micro-rugosità, sezione a lente, contrazioni, spessore (1/4–1/5 della larghezza, stima), pori genitali
alternati in modo irregolare.

**Differenza documentata ma non applicata:** i testicoli. ADW dà 300–400 testicoli per proglottide
matura e Wikipedia dice "testes are twice as many" rispetto a *solium*; l'atlante ne disegna ancora ~170
(quanti in *solium*). Nelle inquadrature si vedono appena (organi delle mature mescolati al 45%), quindi
non l'ho cambiato senza chiedere. Se si vuole, è una riga in `atlante.py` (`nt = 170`).

## Verifica dei valori della sezione 3 di `PASSAGGIO_SAGINATA.md`

Pagine lette per intero: CDC DPDx (*Taeniasis* e tabella morfologica comparativa), scheda clinica CDC,
Wikipedia, Animal Diversity Web. Non raggiungibili: il capitolo dell'Università del Nebraska (il sito
risponde 403) e il testo di Verster 1967 (Springer): di Verster ho solo l'estratto riportato dai motori di
ricerca. Di Eom & Rim 1993 ho letto solo il riassunto su PubMed.

| valore del passaggio | esito |
|---|---|
| lunghezza "in genere 4–10 m" | **in parte**: Wikipedia 4–10 m, scheda clinica CDC 4–12 m (e *solium* 2–8 m), ma CDC DPDx dice "usually 5 m or less for T. saginata (however it may reach up to 25 m) and 2 to 7 m for T. solium". "Più lunga di *solium*" vale per la scheda clinica e Wikipedia, non è netto in DPDx |
| ~1000–2000 proglottidi | **confermato** (CDC DPDx: "usually have 1,000 to 2,000 proglottids, while T. solium adults have an average of 1,000") |
| scolice ~1,5–2 mm | **corretto in 1–2 mm** (tabella CDC DPDx, contro "approximately 1 mm" per *solium*). 1,5–2 non compare in nessuna fonte trovata |
| 4 ventose, niente rostello né uncini | **confermato** (CDC DPDx, Wikipedia, ADW). Forma: "rounded or slightly pyriform" (CDC) |
| gravide 16–20 × 5–7 mm | **confermato** (tabella CDC DPDx; per *solium* la stessa tabella dà 12 × 5–7 mm) |
| rami uterini 15–20 per lato | **confermato** (tabella CDC DPDx: 15–20 per lato); altrove: 12–30 (pagina DPDx), "12 or more" (Wikipedia, ADW), 18–32 paia (caso clinico, Zein 2019). Verster (1967), secondo l'estratto, lo considera poco affidabile per separare le due specie |
| ovaio bilobato (*solium* trilobato) | **non confermato su fonte primaria**: lo dice Wikipedia ("the ovaries are bilobed") e qualche dispensa; CDC e ADW non ne parlano. Probabile, ma da verificare su Verster 1967 o un testo di parassitologia |
| sfintere vaginale presente in *saginata* | **confermato solo dall'estratto** di Verster 1967 ("il carattere differenziale più importante"); testo intero non letto |
| gravide che si staccano singole e mobili | **confermato** (tabella CDC: "May be single detached proglottids"; CDC: passaggio "active and passive"; Wikipedia: "shed individually", "motile"; ADW: "motile and actively leave the host through the anus") |
| *solium*: gravide a gruppi, poco mobili | **confermato** (tabella CDC: "May be in short chains of 2-3 proglottids"; pagina DPDx: "passage (passive) of proglottids") |

## Ricostruire

Serve Python 3.13 (il modulo `bpy` 5.3 è distribuito per quella versione) e ffmpeg.

```bash
python3.13 -m venv bl
```

```bash
./bl/bin/pip install bpy==5.3.0 numpy scipy scikit-image opencv-python-headless
```

Fotogrammi di prova in `blender/out/` (tempi in secondi). La prima volta vengono calcolati e messi in
`blender/cache/` la simulazione del groviglio (~15 minuti su 4 core), la separazione degli strati
(~4 minuti), lo scolice (~45 s) e l'atlante:

```bash
./bl/bin/python blender/scena.py --anteprima 2,10,16,20.5,26.5 --res 1920x1080 --campioni 48
```

Render completo. Se si interrompe, rilanciandolo riparte dai fotogrammi mancanti. Su una macchina cloud
che si riavvia conviene lanciarlo staccato e in un ciclo (vedi `../taenia_solium/PASSAGGIO_SAGINATA.md`, sezione 5):

```bash
./bl/bin/python blender/scena.py --fotogrammi 0:720
```

Filtro temporale contro lo sfarfallio residuo (raggio 2, sigma 0,02, come in *solium*) e codifica senza grana:

```bash
./bl/bin/python blender/denoise_temporale.py blender/out/fotogrammi blender/out/fotogrammi_dn
```

```bash
ffmpeg -framerate 24 -i blender/out/fotogrammi_dn/%04d.png -vf format=yuv420p -c:v libx264 -preset slow -crf 19 -tune film -movflags +faststart taenia_saginata_cycles.mp4
```

`--video file.mp4` fa una bozza direttamente dai fotogrammi grezzi (stessa codifica, senza filtro).
Altre opzioni come in *solium*: `--res LxA`, `--campioni N` (default 48), `--mb` (sfocatura di
movimento, sconsigliata), `--blend file.blend`.

## Limiti (da sapere prima di usarlo a scopo didattico)

- **Scolice**: dimensione dentro l'intervallo delle fonti (1–2 mm), ma la forma è quella di *solium*
  senza armatura, ritoccata a occhio. Diametro e posizione delle ventose non hanno una misura di riferimento.
  La depressione apicale viene da una sola fonte. Le foto vere di scolici freschi andrebbero confrontate.
- **Collo**: 10 mm è una stima.
- **Atlante degli organi**: schematico come in *solium*. L'utero ha il numero di rami giusto, ma la
  forma dei rami (biforcazioni, spessori) è disegnata a occhio. L'ovaio bilobato non è verificato su fonte primaria.
- **Lunghezza**: le fonti non concordano; 5,8 m è una scelta dentro gli intervalli più citati.
- **Groviglio**: con lo stesso numero di passi per metro di nastro restano più compenetrazioni da
  separare che in *solium* (fino a ~0,6 mm prima della separazione finale contro ~0,3).
- Tutti gli altri limiti del README di *solium* valgono anche qui (spessore stimato, diffusione
  sottosuperficiale approssimata nelle zone sfocate, regia del verme ammassato su un piano).

## Fonti

- CDC DPDx, *Taeniasis*: https://www.cdc.gov/dpdx/taeniasis/index.html — lunghezza "usually 5 m or
  less" (fino a 25 m), 1000–2000 proglottidi, scolice con "four large suckers" senza rostello né uncini,
  12–30 rami uterini laterali, passaggio delle proglottidi "active and passive". (Letta per intero.)
- CDC DPDx, tavole morfologiche comparative (Table 10 e 11: proglottidi gravide e scolici):
  https://www.cdc.gov/dpdx/diagnosticprocedures/stool/morphcomp.html — gravide "16-20 mm long × 5-7 mm wide"
  con "15-20 main lateral branches on each side", "may be single detached proglottids"; scolice "1 to 2 mm
  in diameter. Rounded or slightly pyriform". Per *solium*: 12 × 5–7 mm, 7–13 rami, "short chains of 2-3
  proglottids", scolice "approximately 1 mm". (Letta per intero.)
- CDC, *Clinical Overview of Taeniasis*: https://www.cdc.gov/taeniasis/hcp/clinical-overview/index.html — "usually
  4 – 12 m", 1000–2000 proglottidi; *solium* 2–8 m. (Letta per intero.)
- Verster A. (1967) *Redescription of Taenia solium Linnaeus, 1758 and Taenia saginata Goeze, 1782*.
  Z Parasitenkd 29(4):313–328. https://doi.org/10.1007/BF00259983 — sfintere vaginale come carattere
  differenziale (dall'estratto; testo intero non letto).
- Eom K.S., Rim H.J. (1993) *Morphologic descriptions of Taenia asiatica sp. n.* Korean J Parasitol 31(1):1–6.
  https://doi.org/10.3347/kjp.1993.31.1.1 — confronto con *T. saginata* (solo il riassunto).
- Zein U. et al. (2019) *Human Tapeworm from Simalungun, Indonesia*. Acta Med Indones 51(2):177–178 — caso
  (probabile *T. asiatica*): scolice 1,5 mm senza rostello, rami uterini *saginata* 18–32 paia.
- Wikipedia, *Taenia saginata*: https://en.wikipedia.org/wiki/Taenia_saginata — "normally 4 to 10 m"; "the ovaries are bilobed and testes are twice as many"; gravide "shed individually" e mobili. Fonte secondaria. (Letta per intero.)
- Animal Diversity Web, *Taenia saginata*: https://animaldiversity.org/accounts/Taenia_saginata/ — scolice senza uncini; "a neck about half as wide as the scolex"; 300–400 testicoli; gravide mobili. Fonte secondaria, con almeno un errore (dice che in *solium* il poro genitale è al centro). (Letta per intero.)
