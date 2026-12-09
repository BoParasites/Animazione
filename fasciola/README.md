# Il ciclo vitale di *Fasciola hepatica*: animazione

Due video nella cartella principale del repository (1920 × 1080, 30 fps, 2 min 11 s, senza audio):

- `fasciola_hepatica_ciclo_didascalie.mp4`: con titolo, didascalie, indicatore del tempo, luogo e barra di scala;
- `fasciola_hepatica_ciclo.mp4`: solo immagini.

Tutto è generato da codice (Python, NumPy, OpenCV): non ci sono fotogrammi, foto o modelli 3D presi da altre
fonti. Il riferimento visivo è il video *The Life Cycle of Fasciola hepatica* di C. Bennett e D. Barlow (2021),
<https://youtu.be/CV5liUm5it4>: da lì vengono l'aspetto delle riprese (DIC blu-violetto in acqua, rosa-rossastro
nell'ospite, adulto in macro su fondo nero), l'ordine degli eventi e l'uso di velocità dichiarate (×4, ×5, ×20).

## Sequenza

| # | Inquadratura | Cosa si vede | Tempo |
|---|---|---|---|
| – | `adulto` | adulto vivo su fondo nero, titolo | tempo reale |
| 1 | `uova` | uova appena emesse, poi sviluppo del miracidio nell'uovo | tempo reale, poi time-lapse (~2 settimane) |
| 2 | `schiusa` | l'opercolo si apre, il miracidio esce | ×5 |
| 3 | `miracidio` | nuoto, camera che insegue | tempo reale |
| 4 | `penetrazione` | il miracidio si fissa all'epitelio di *Galba truncatula*, perde le placche ciliate ed entra | tempo reale, ×4, ×20 |
| 5 | `sporocisti` | sporocisti estratta dalla lumaca, masse germinali | time-lapse |
| 6 | `redia` | redia che striscia; una cercaria esce dal poro di nascita | tempo compresso |
| 7 | `cercarie` | cercarie libere che nuotano | tempo reale |
| 8 | `incistamento` | la cercaria si fissa a una foglia, perde la coda, metacercaria | tempo compresso |
| 9 | `excistamento` | la metacercaria si attiva e la giovane fasciola esce dal tappo ventrale | tempo compresso |
| 10 | `giovane` | la giovane fasciola entra nella parete intestinale (ex vivo) | tempo compresso |
| 11 | `crescita` | crescita nel fegato, l'intestino si ramifica | time-lapse (~7 settimane) |
| 12 | `adultouova` | parte anteriore dell'adulto: le uova escono dal poro genitale | tempo compresso |
| 1 | `ripresa` | di nuovo uova in acqua: il ciclo ricomincia; titoli di coda | tempo reale |

"Tempo compresso" vuol dire che l'evento è accelerato senza un fattore preciso; dove il fattore è noto
(×4, ×5, ×20) è indicato.

## Come sono fatte le immagini

- **Stadi microscopici (DIC).** Ogni oggetto contribuisce una differenza di cammino ottico (Δn × spessore); il
  segnale DIC è il gradiente di questa differenza lungo la direzione di taglio dei prismi. Il colore nasce
  dall'interferenza in luce bianca, calcolata lunghezza d'onda per lunghezza d'onda con le funzioni colorimetriche
  CIE 1931 (approssimazione di Wyman, Sloan e Shirley 2013). La profondità di campo è resa con strati di
  profondità sfocati separatamente. È un modello semplificato: niente rifrazione 3D vera, niente diffrazione.
- **Movimento.** Il nuoto della cercaria è calcolato con la teoria delle forze resistive a partire dalla
  deformazione della coda; il miracidio ruota sul proprio asse con traiettoria elicoidale; la giovane fasciola
  avanza come una sanguisuga, alternando gli appigli delle due ventose.
- **Adulto (macro).** Il corpo è una foglia deformabile: per ogni pixel si calcolano le coordinate sul corpo,
  da cui spessore, organi interni (ciechi intestinali ramificati, utero con uova, vitellogeni, testicoli
  ramificati, ovario, ventose) e normali della superficie. Luce diffusa nel tessuto (i margini sottili restano
  traslucidi), luce dall'alto con riflessi bagnati e scintillio delle spine del tegumento.

## Dati usati e da dove vengono

| Dato | Valore usato | Fonte |
|---|---|---|
| Uovo | 130–150 × 60–90 µm, opercolato, emesso non embrionato con bile e feci (qui 142 × 80 µm) | CDC DPDx |
| Sviluppo nell'uovo | 13–15 giorni a 26 ± 1 °C | Hussein et al. 2010 |
| Meccanismo di schiusa | vescicole delle cellule vitelline → vacuoli fra embrione e guscio; luce e calore fanno salire la pressione e aprono l'opercolo | Schmidt 1998; Hussein et al. 2010 |
| Miracidio | ~136 × 74 µm; vive al massimo ~10 ore | Hussein et al. 2010 |
| Velocità del miracidio | ~1,6 mm/s (1553–1673 µm/s) | Villa-Mancera et al. 2015 |
| Cisti della metacercaria | parete a strati, tappo ventrale da cui esce la giovane | Dixon 1965 (via ricerca web) |
| Excistamento | attivazione con CO₂ alta, ambiente riducente, ~39 °C; uscita stimolata dalla bile | Dixon 1966 (via ricerca web) |
| Incistamento | su piante (anche crescione) vicino all'acqua | Rondelaud et al. 2020; Dreyfuss et al. 2004 |
| Attraversamento dell'intestino | 2–3 ore dopo l'excistamento | Becerro-Recio et al. 2022 |
| Migrazione nel fegato | ~6–7 settimane, poi dotti biliari (sequenza discussa) | Moazeni e Ahmadi 2016 |
| Crescita del giovane | ramificazione dell'intestino, comparsa della forma adulta | McCusker et al. 2016 |
| Adulto | fino a ~30 × 15 mm; nei dotti biliari; si nutre soprattutto di sangue (anche bile, linfa, tessuto) | CDC DPDx; Stephenson 1947; rassegne di Lalor et al. 2021 e Stuen e Ersdal 2022 |
| Maturazione | 2–3 mesi nei ruminanti; 3–4 mesi nell'uomo | Merck Veterinary Manual; CDC DPDx |
| Uova deposte | 20 000–50 000 al giorno per adulto | NSW Department of Primary Industries (scheda divulgativa) |

## Cosa è stimato o ricostruito

Queste parti non vengono da una misura pubblicata che io abbia potuto verificare. Sono scelte plausibili,
non dati.

- **Misure:** sporocisti ~330 µm; redia ~1,25 mm; corpo della cercaria 280 × 190 µm e coda 560 µm (il video di
  riferimento indica un corpo di 250–350 µm); metacercaria ~0,2 mm (fonti divulgative); giovane appena uscita
  ~290 µm; crescita fino a ~5 mm a 7 settimane; adulto 27 × 12 mm.
- **Miracidio:** 21 placche ciliate in 5 ordini è confermato solo da una fonte secondaria; la ripartizione
  6-6-3-4-2 degli ordini e le loro proporzioni non le ho verificate. Frequenza di rotazione (~1,5 giri/s) stimata.
- **Movimenti:** battito della coda della cercaria, andatura della giovane fasciola, contrazioni dell'adulto,
  dinamica del rilascio delle uova: ricostruiti a occhio sul video di riferimento.
- **Tempi:** l'incistamento non ha una durata verificata (le fonti trovate non concordano); i "tempo compresso"
  non hanno un fattore preciso; la corrispondenza giorni/fotogrammi nei time-lapse è indicativa; il rilascio delle
  uova è accelerato (dichiarato a schermo).
- **Anatomia interna:** disposizione delle cellule nell'uovo, struttura dell'epitelio della lumaca, villi
  intestinali, disposizione degli organi dell'adulto (ciechi, utero, testicoli) sono ricostruzioni dai disegni
  anatomici classici, non copie di un esemplare.
- **Ingresso nei dotti biliari:** la sequenza "6–7 settimane nel parenchima e poi dotti" è quella standard, ma
  Moazeni e Ahmadi (2016) la mettono in discussione.

## Rigenerare il video

```
python3 render_fasciola.py --still uova:1,6,12 schiusa:3,5 --rs 0.5      # fotogrammi di prova
python3 render_fasciola.py --clip schiusa --rs 0.5                       # una sola inquadratura
python3 render_fasciola.py --video -j 4                                  # video completo, due versioni
```

L'uscita va in `out_fasciola/` (non versionata). Su 4 core il video completo richiede circa 75 minuti e i due
master pesano circa 1 GB ciascuno. I file nel repository sono ricodificati in due passate (circa 4,8 Mbit/s)
per stare sotto i 100 MB, il limite di GitHub per file: la grana più fine risulta un po' ammorbidita.

## Fonti

Articoli (PubMed):

- Hussein A-NA, Hassan IM, Khalifa RMA (2010). Development and hatching mechanism of *Fasciola* eggs, light and
  scanning electron microscopic studies. *Saudi J Biol Sci* 17(3):247–251. <https://doi.org/10.1016/j.sjbs.2010.04.010>
- Schmidt J (1998). Glycan vesicle formation in vitellocytes and hatching vacuoles in eggs of *Echinostoma
  caproni* and *Fasciola hepatica* (Digenea). *Tissue Cell* 30(4):416–426. <https://doi.org/10.1016/s0040-8166(98)80056-6>
- Villa-Mancera A et al. (2015). Motility of *Fasciola hepatica* miracidia assessed with a computer-assisted sperm
  analyser. *J Helminthol* 89(4):453–457. <https://doi.org/10.1017/S0022149X14000285>
- Rondelaud D, Vignoles P, Dreyfuss G (2020). *Fasciola hepatica*: the dispersal of cercariae shed by the snail
  *Galba truncatula*. *Parasite* 27:17. <https://doi.org/10.1051/parasite/2020013>
- Dreyfuss G, Abrous M, Vignoles P, Rondelaud D (2004). *Fasciola hepatica* and *Paramphistomum daubneyi*:
  vertical distribution of metacercariae on plants under natural conditions. *Parasitol Res* 94(1):70–73.
  <https://doi.org/10.1007/s00436-004-1173-x>
- Becerro-Recio D et al. (2022). Study of the migration of *Fasciola hepatica* juveniles across the intestinal
  barrier of the host by quantitative proteomics in an ex vivo model. *PLoS Negl Trop Dis* 16(9):e0010766.
  <https://doi.org/10.1371/journal.pntd.0010766>
- McCusker P et al. (2016). Stimulating neoblast-like cell proliferation in juvenile *Fasciola hepatica* supports
  growth and progression towards the adult phenotype in vitro. *PLoS Negl Trop Dis* 10(9):e0004994.
  <https://doi.org/10.1371/journal.pntd.0004994>
- Moazeni M, Ahmadi A (2016). Controversial aspects of the life cycle of *Fasciola hepatica*. *Exp Parasitol*
  169:81–89. <https://doi.org/10.1016/j.exppara.2016.07.010>
- Lalor R et al. (2021). Pathogenicity and virulence of the liver flukes *Fasciola hepatica* and *Fasciola
  gigantica* that cause the zoonosis Fasciolosis. *Virulence* 12(1):2839–2867.
  <https://doi.org/10.1080/21505594.2021.1996520>
- Stuen S, Ersdal C (2022). Fasciolosis: an increasing challenge in the sheep industry. *Animals* 12(12):1491.
  <https://doi.org/10.3390/ani12121491>

Pagine web:

- CDC DPDx, Fascioliasis: <https://www.cdc.gov/dpdx/fascioliasis/index.html>
- Dixon (1966), Physiology of excystment of the metacercaria of *Fasciola hepatica*, *Parasitology*:
  <https://www.cambridge.org/core/journals/parasitology/article/abs/physiology-of-excystment-of-the-metacercaria-of-fasciola-hepatica-l/85238E178E8D970A8AF7FD90012FC221>
- Dixon (1965), Structure and histochemistry of the cyst wall of the metacercaria of *Fasciola hepatica*,
  *Parasitology*: <https://www.cambridge.org/core/journals/parasitology/article/structure-and-histochemistry-of-the-cyst-wall-of-the-metacercaria-of-fasciola-hepatica-l/24C286C788018F7A050BE9A17DC403A7>
- Dawes (1961), Migration of juvenile forms of *Fasciola hepatica* through the wall of the intestines in the
  mouse, *Parasitology*: <https://www.cambridge.org/core/journals/parasitology/article/migration-of-juvenile-forms-of-fasciola-hepatica-l-through-the-wall-of-the-intestines-in-the-mouse-with-some-observations-on-food-and-feeding/13B5B683F33AF4ECC49CD70F5A021F0B>
- Stephenson (1947), Physiological and histochemical observations on the adult liver fluke, II. Feeding,
  *Parasitology*: <https://resolve.cambridge.org/core/journals/parasitology/article/physiological-and-histochemical-observations-on-the-adult-liver-fluke-fasciola-hepatica-l-ii-feeding/368B2662FA84693384020B90FB1E6C69>
- Merck Veterinary Manual, *Fasciola hepatica* in ruminants:
  <https://www.merckvetmanual.com/digestive-system/fluke-infections-in-ruminants/fasciola-hepatica-in-ruminants>
- NSW Department of Primary Industries, Liver fluke disease in sheep and cattle:
  <https://www.dpi.nsw.gov.au/__data/assets/pdf_file/0004/114691/liver-fluke-disease-in-sheep-and-cattle.pdf>
- Ghiandole del miracidio e della sporocisti (ghiandola apicale, ghiandole laterali), *Journal of Helminthology*:
  <https://www.cambridge.org/core/journals/journal-of-helminthology/article/composition-secretion-and-fate-of-the-glands-in-the-miracidium-and-sporocyst-of-fasciola-hepatica-l/85709652340D7A45948948F17165F30F>
- Cellule cistogene della cercaria, *Parasitology*:
  <https://www.cambridge.org/core/journals/parasitology/article/morphological-and-histochemical-study-of-the-cystogenic-cells-of-the-cercaria-of-fasciola-hepatica-l/D7CAA836A463F3AD7CFCC69F2973B6F8>
- Superficie della cercaria al microscopio elettronico a scansione (spine anteriori, coda senza spine), Springer:
  <https://link.springer.com/article/10.1007/BF00390120>
- Placche ciliate del miracidio, motivi argentofili (1980; letto solo l'abstract): <https://www.parasite-journal.org/10.1051/parasite/1980555553>
- Scheda didattica su SlideShare, fonte secondaria usata solo per le 21 placche in 5 ordini:
  <https://fr.slideshare.net/NarendraManwar/life-cycle-of-fasciola-hepaticatrematods>
- Wyman C, Sloan P-P, Shirley P (2013), Simple analytic approximations to the CIE XYZ color matching functions,
  *Journal of Computer Graphics Techniques* 2(2).
