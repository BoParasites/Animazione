# Clonorchis sinensis in Blender

- `forma.py`: profilo a riposo (larghezza e spessore lungo il corpo, in mm).
- `texture_organi.py`: disegna la mappa degli organi interni (`tex/`), dalle posizioni del preparato colorato.
- `moto.py`: locomozione ricalcata sui filmati di Fasciola hepatica adulta forniti come riferimento. Nella prima scena di "Movimento fasciola 2" (camera ferma) la parte anteriore resta attaccata e il corpo dietro di essa si contrae verso la testa: ogni punto avanza in proporzione alla distanza dalla testa (accorciamento del 25-29%), in circa 4 s, lento-veloce-lento. Il modello riproduce questa contrazione: contrazione del 25% in 4,2 s, con la testa ferma. Come nel filmato, la parte posteriore viene trascinata in ritardo: parte un po' dopo, finisce di avanzare per ultima (circa 0,5 s dopo) e si riallinea dietro al collo con un leggero arco. La fase che i filmati non mostrano l'ho dedotta dalla letteratura: la parte posteriore tiene, il corpo si riallunga e la testa avanza sondando. Ci sono due passi completi e una pausa, e il verme avanza di circa 6 mm in 20 s.
  Durata dell'allungamento, pausa e gesti di sondaggio sono stime; le velocità presumono che il filmato sia a velocità reale.
- `build_scene.py`: crea `clonorchis.blend` (mesh, materiale con subsurface, armatura con un keyframe per fotogramma, festoni, luci, camera fissa dall'alto, a 70°, come nei filmati di riferimento).
- `render.py`: rendering Cycles da riga di comando.

Rigenerare: `python texture_organi.py && python build_scene.py` (serve `bpy` 5.3, Python 3.13).
Aprire `clonorchis.blend` in Blender 5.3 o successivo: l'animazione è già nei keyframe, non servono script.
Unità: 1 = 1 mm.

Riferimenti in letteratura (coerenti con i filmati):
- Bennett CE (1975), giovani di F. hepatica: attacco e distacco alternati delle ventose con peristalsi vermiforme. PMID 1185430.
- Holmes SD, Fairweather I (1983), adulto in vitro: movimento ritmico, raffiche di contrazioni più forti alternate a fasi di minore attività. https://doi.org/10.1016/0014-4894(83)90082-6
- Sukhdeo MVK et al. (1988): il ciclo locomotorio è un'azione stereotipata. PMID 3379530.
- Zhang S et al. (2019), Schistosoma: marcia a due ancore (ventosa orale e acetabolo) e onde peristaltiche retrograde. https://doi.org/10.1098/rsif.2018.0675
- Basch PF (1984), Schistosoma: movimento a "looping". https://doi.org/10.4269/ajtmh.1984.33.911
- Krupenko DY, Dobrovolskij AA (2018): l'avantcorpo è più mobile del corpo posteriore. https://doi.org/10.1007/s00436-018-6085-2
