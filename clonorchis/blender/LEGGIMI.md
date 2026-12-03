# Clonorchis sinensis in Blender

- `forma.py`: profilo a riposo (larghezza e spessore lungo il corpo, in mm).
- `texture_organi.py`: disegna la mappa degli organi interni (`tex/`), dalle posizioni del preparato colorato.
- `moto.py`: locomozione ricalcata sui filmati di Fasciola hepatica adulta forniti come riferimento. Nella prima scena di "Movimento fasciola 2" (camera ferma) la parte anteriore resta attaccata e il corpo dietro di essa si contrae verso la testa: ogni punto avanza in proporzione alla distanza dalla testa (accorciamento del 25-29%), in circa 4 s, lento-veloce-lento. Il modello riproduce questa contrazione: contrazione del 25% in 4,2 s, con la testa ferma. Come nel filmato, la parte posteriore viene trascinata in ritardo: parte un po' dopo, finisce di avanzare per ultima (circa 0,5 s dopo) e si riallinea dietro al collo con un leggero arco. La fase che i filmati non mostrano l'ho dedotta dalla letteratura: la parte posteriore tiene, il corpo si riallunga e la testa avanza sondando. Ci sono due passi completi e una pausa, e il verme avanza di circa 5-6 mm. Il programma dura 20 s ma la clip lo riproduce 1,25 volte più veloce (`VEL` in `moto.py`), quindi dura 16 s e la contrazione circa 3,4 s invece dei 4 s misurati: a velocità misurata il movimento sembrava lento.
  Durata dell'allungamento, pausa e gesti di sondaggio sono stime; le velocità presumono che il filmato sia a velocità reale.
- `scena.py`: parti comuni alle due versioni (mesh lenticolare, armatura e shape key animate da `moto.py`, camere, luci, impostazioni di render).
- `build_scene.py`: versione 3D, crea `clonorchis.blend` (materiale opaco con subsurface, armatura con un keyframe per fotogramma, festoni, camera fissa a 70°). Per dare volume il corpo è 1,6 volte più spesso del profilo di `forma.py` (circa 1 mm al massimo: è una scelta, il preparato è schiacciato e non dà lo spessore vero) e una luce bassa da sinistra modella il dorso bombato e il rilievo degli organi (`--spessore`, `--rilievo` per cambiarli). Con `foto/` presente usa il contorno del verme fotografato e la disposizione vera degli organi (`--organi foto`, predefinito); altrimenti la mappa disegnata di `texture_organi.py` (`--organi disegnati`).
- `build_foto.py`: versione foto, crea `clonorchis_foto.blend`: la foto vera del verme, ritagliata, applicata alla stessa mesh e animata con lo stesso movimento, ripresa esattamente dall'alto.
- `foto_profilo.py`: ritaglia il verme dalla foto (vista dall'alto, sfondo uniforme), lo raddrizza e scrive in `foto/` la texture, la maschera e il profilo (contorno e linea mediana).
- `foto_forma.py`: forma del corpo in mm ricavata da `foto/profilo.json`. Il contorno è già sistemato in `foto_profilo.py`: le punte, che nella foto sono a V, sono arrotondate (apertura morfologica con un disco di raggio pari al 2% della lunghezza) e le piccole irregolarità del bordo del preparato sono levigate.
- `texture_viva.py`: dalla foto del preparato colorato ricava le mappe della versione 3D (`foto/viva_*.png`), ricolorate come i vermi vivi del video di colangioscopia di riferimento. Il grigio del corpo, il bruno-dorato della massa interna e il grigio-azzurro del margine sono misurati sui fotogrammi del video, rispetto alla parete del dotto presa come bianco. La ripartizione del bruno fra utero e vitellogeni e il tono di testicoli e ovario sono scelte mie, perché il video non li distingue. Le ventose sono dischi appena più chiari e rilevati: l'orale dove la mostra il preparato, la ventrale (che nel preparato non si distingue) a un quinto della lunghezza, con un diametro stimato.
- `render.py`: rendering Cycles da riga di comando.

Rigenerare:
- versione 3D senza foto: `python texture_organi.py && python build_scene.py --organi disegnati`;
- con la foto: `python foto_profilo.py FOTO.jpg --testa destra --soglia 50`, poi `python texture_viva.py && python build_scene.py` (3D) e `python build_foto.py` (foto).

Serve `bpy` 5.3 (Python 3.13); `foto_profilo.py` e `texture_viva.py` usano anche `opencv-python` e `numpy`.
La foto del preparato e i file derivati (`foto/`) non sono nel repository, perché non so di chi siano i diritti della foto. I due `.blend` caricano le immagini da `foto/`, quindi senza quella cartella vanno rigenerati.
Aprire i `.blend` in Blender 5.3 o successivo: l'animazione è già nei keyframe, non servono script.
Unità: 1 = 1 mm.

Riferimenti in letteratura (coerenti con i filmati):
- Bennett CE (1975), giovani di F. hepatica: attacco e distacco alternati delle ventose con peristalsi vermiforme. PMID 1185430.
- Holmes SD, Fairweather I (1983), adulto in vitro: movimento ritmico, raffiche di contrazioni più forti alternate a fasi di minore attività. https://doi.org/10.1016/0014-4894(83)90082-6
- Sukhdeo MVK et al. (1988): il ciclo locomotorio è un'azione stereotipata. PMID 3379530.
- Zhang S et al. (2019), Schistosoma: marcia a due ancore (ventosa orale e acetabolo) e onde peristaltiche retrograde. https://doi.org/10.1098/rsif.2018.0675
- Basch PF (1984), Schistosoma: movimento a "looping". https://doi.org/10.4269/ajtmh.1984.33.911
- Krupenko DY, Dobrovolskij AA (2018): l'avantcorpo è più mobile del corpo posteriore. https://doi.org/10.1007/s00436-018-6085-2
