# Il ciclo vitale di *Fasciola hepatica* in 3D: bozza

Bozza di un'animazione ad anello di 72 s: sfondo nero, un solo organismo al centro che "nuota" sul posto, la
camera che gli gira attorno (2 giri), e ogni stadio che si trasforma nel successivo o ne esce come in natura.
L'ultimo fotogramma precede il primo, quindi il video si può ripetere senza stacco. Serve per fissare regia,
tempi e scale prima di rifarlo in Blender.

Video: `fasciola_ciclo_3d_bozza.mp4` nella radice del repository. Nessuna scritta. 1280×720 (render a
960×540 ingrandito), 24 fps.

## Sequenza

| s | Stadio | Cosa succede | Tempo |
|---|---|---|---|
| 0–5 | uovo | l'embrione si segmenta e diventa un miracidio | time-lapse (~2 settimane) |
| 5–8 | schiusa | si gonfiano i vacuoli, l'opercolo salta, il miracidio esce e lascia l'uovo | accelerato |
| 8–14,5 | miracidio | nuota ruotando sul proprio asse; la camera lo segue | rotazione stimata |
| 14,5–18 | nella lumaca | perde le placche ciliate, fila per fila, e diventa una sporocisti | accelerato |
| 18–24,5 | sporocisti | cresce, dentro si formano le redie; una redia esce dalla parete | time-lapse |
| 24,5–31 | redia | cresce; dentro si sviluppa una cercaria, che esce dal poro di nascita | time-lapse |
| 31–37,5 | cercaria | nuota con la coda | battito della coda rallentato |
| 37,5–46 | metacercaria | la coda si stacca e si allontana, il corpo si contrae, si forma la cisti | tempo compresso |
| 46–49 | excistamento | la giovane esce dal tappo ventrale e lascia la cisti vuota | tempo compresso |
| 49–52,5 | giovane | avanza come una sanguisuga | tempo compresso |
| 52,5–61 | crescita | giovane (~0,3 mm) → ~1 mm → ~5 mm → adulto (~27 mm); lo zoom si allarga | time-lapse |
| 61–67 | adulto | uova dal poro genitale | deposizione accelerata |
| 67–72 | anello | la camera segue un uovo fino alla scala del primo fotogramma | — |

La prima versione durava 144 s; questa ha gli stessi eventi a velocità doppia.

I tempi esatti sono in `TL` (in `scena.py`); la fine della schiusa è calcolata dal moto del miracidio.

## Regia (da riportare in Blender)

- **Camera.** Guarda sempre l'origine da 330 unità, campo verticale 24°. Azimut `0,55 + 2π·2·t/72` rad (2 giri,
  quindi l'anello torna uguale), elevazione `0,30 + 0,08·sin(2πt/36 + 0,4)` rad. Su fondo nero girare la camera
  equivale a girare l'organismo: dove serve, l'organismo ruota piano nello stesso verso (l'adulto a metà velocità).
- **Scala.** `k(t)` = µm per unità del mondo, interpolato in scala logaritmica fra le chiavi `K_KEYS`: da 1 (uovo)
  a 190 (adulto) e di nuovo 1 nell'ultimo zoom. Così l'organismo resta di grandezza simile sullo schermo anche se
  la scala reale cambia di quasi 200 volte (uovo di 0,14 mm, adulto di 27 mm).
- **Momenti chiave di traverso.** Gli organismi allungati, visti da una camera che gira, prima o poi si vedono di
  punta. Gli orientamenti sono scelti (funzione `side_yaw`) perché l'uscita della cercaria dalla redia, il
  distacco della coda e la deposizione delle uova cadano quando la camera li vede di fianco; l'adulto mostra il
  ventre (`face_roll`).
- **Uscite.** Redia, cercaria e giovane escono seguendo un percorso (`percorso.py`): il corpo scorre lungo la
  curva, si strozza nel passaggio (parete della sporocisti, poro di nascita, tappo della cisti) e il foro si apre
  solo mentre passa.
- **Anello.** L'ultimo uovo rallenta fino a fermarsi, scivola al centro dello schermo mentre lo zoom passa da
  190 a 1 µm/unità, e si gira nella posa dell'uovo iniziale; l'esposizione è smussata in modo circolare.

## Come sono fatte le immagini

Ogni stadio è una griglia 3D (distanza dalla superficie con segno più canali di materiale: diffusione, assorbimento,
riempimento, rifrazione, tinta, ciglia...), costruita una volta e salvata in `out_fasciola3d/cache`. Le griglie si
piegano lungo una spina (nuoto, strisciamento, onde peristaltiche) e si incrociano fra uno stadio e l'altro. Un
ray marcher volumetrico in C con OpenMP (`vr.c`) le disegna con una resa da campo scuro: emissione e assorbimento
nel volume, bordi luminosi, granuli. Le uova lontane (pochi pixel) sono disegnate anche come punti luminosi,
come si vedrebbero in campo scuro.

È una resa illustrativa: niente ottica vera, niente fisica del nuoto.

## Cosa è stimato

Dati e fonti sono quelli della versione 2D (`fasciola/README.md`). In questa bozza sono stime mie, senza fonte
precisa:

- dimensioni di sporocisti (~330 µm), redia matura (~1,25 mm), corpo della cercaria (280 µm) e coda (~560 µm),
  cisti (~250 µm), giovane appena uscita (~0,3 mm) e stadi intermedi della crescita (~1 e ~5 mm);
- la rotazione del miracidio (1,5 giri/s) e il battito delle ciglia;
- il battito della coda della cercaria (mostrato rallentato, senza un fattore preciso);
- la forma degli stadi intermedi fra giovane e adulto;
- come esce la redia dalla sporocisti (qui da un foro nella parete) e quante redie e cercarie si vedono dentro;
- la velocità e la direzione delle uova appena deposte (il rilascio è accelerato);
- il nuoto "sul posto": in natura il miracidio e la cercaria si spostano, qui resta ferma la camera su di loro.

## Rigenerare

```
python3 -m fasciola3d.montaggio expo            # esposizione, ~5 min
python3 -m fasciola3d.montaggio render 0 1728   # fotogrammi (anche a blocchi: render A B)
python3 -m fasciola3d.montaggio join            # unisce gli spezzoni e codifica il video
```

Le griglie si ricostruiscono da sole se cambia un file dei modelli (la cache porta un'impronta dei sorgenti).
