# Sarcocystis: bradizoite in 3D

Animazione di 57 s (1920×1080, 30 fps) in stile animazione scientifica.

1. **0–13 s**: la camera fa un giro completo attorno al bradizoite, su fondo nero.
2. **13–18 s**: la camera si avvicina e la metà della cellula rivolta verso di lei si dissolve: resta una sezione longitudinale.
3. **18–48 s**: percorso all'interno, dall'apice al polo posteriore, con etichette:
   - apice: conoide, anello polare apicale, microtubuli subpellicolari;
   - terzo anteriore: roptrie, micronemi, pellicola (membrana plasmatica + complesso di membrane interno);
   - centro: apparato di Golgi, apicoplasto, mitocondrio, granuli densi;
   - posteriore: nucleo, nucleolo, reticolo endoplasmatico, granuli di amilopectina.
4. **48–57 s**: visione d'insieme della sezione con tutte le etichette principali.

## File

| File | Contenuto |
| --- | --- |
| `sarcocystis_bradizoite.mp4` | il video |
| `sarcocystis.html` | la stessa animazione in tempo reale, in un unico file (three.js incluso): si apre col browser anche da disco. Spazio = pausa, frecce = ±3 s, clic sulla barra in basso = salta |
| `src/main.js` | geometria della cellula, organelli, timeline della camera, etichette |
| `src/shaders.js` | superfici a granuli, reticolo dei microtubuli, sezione/dissolvenza, profondità di campo |
| `build.mjs` | crea `sarcocystis.html` |
| `render.mjs` | cattura i frame con Chromium headless e li codifica con ffmpeg |
| `preview.mjs` | singoli frame di prova: `node preview.mjs cartella 3 21.5 40` |

```sh
npm install
node build.mjs
node render.mjs --workers 4     # i frame vanno in frames/, poi l'MP4
```

## Basi anatomiche e scelte di modellazione

Lo stadio rappresentato è il **bradizoite** (cistozoite), lo stadio che si trova nelle sarcocisti muscolari.

Dati usati, dalla letteratura (PubMed):

- forma allungata, a banana; dimensioni che variano con la specie, per esempio 14–15 × 3–4 µm in *S. cameli* e 12–13,5 × 2–3 µm in *S. ippeni* ([Dubey et al. 2015](https://doi.org/10.1017/S0031182015000852)), circa 15 × 3 µm in una specie del muflone ([Nigro et al. 1991](https://doi.org/10.7589/0090-3558-27.2.217)), ma solo 5 × 1,2 µm in *S. neurona* ([Dubey et al. 2001](https://doi.org/10.1645/0022-3395(2001)087[1323:SOSNS]2.0.CO;2)). Il modello è lungo 14 µm e largo 3 µm;
- micronemi numerosi, nel terzo anteriore, verso il conoide (*S. neurona*, Dubey et al. 2001);
- micronemi, granuli densi e amilopectina presenti, roptrie poco numerose (*S. muris*, Sheffield et al. 1977, J Parasitol 63:629-41, PMID 407345);
- apicoplasto con quattro membrane ([Tomova et al. 2006](https://doi.org/10.1042/BC20060028), tomografia elettronica su *Sarcocystis* sp. del capriolo).

Elementi generici degli apicomplessi coccidi, rappresentati in forma schematica: conoide con fibre a spirale e anelli preconoidali, anello polare apicale da cui partono i microtubuli subpellicolari, pellicola a tre membrane, Golgi davanti al nucleo, mitocondrio unico, reticolo endoplasmatico con ribosomi.

Licenze artistiche, dichiarate anche nel video:

- microtubuli, ribosomi, pori nucleari e proteine di superficie sono **ingranditi** (i microtubuli circa 2,7 volte) perché si vedano;
- numero e posizione di micronemi, granuli e cromatina sono distribuiti a caso, non ricavati da una cellula reale;
- i 22 microtubuli e le 14 fibre del conoide riprendono i valori noti per *Toxoplasma*: per *Sarcocystis* non li ho verificati, e nel video non compaiono come numeri;
- il nucleo è posto nella metà posteriore, come di solito si disegna nei bradizoiti; non l'ho verificato su una fonte specifica per *Sarcocystis*;
- i colori sono di fantasia, come nelle animazioni scientifiche.
