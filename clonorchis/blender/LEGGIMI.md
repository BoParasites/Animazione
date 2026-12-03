# Clonorchis sinensis in Blender

- `forma.py`: profilo a riposo (larghezza e spessore lungo il corpo, in mm).
- `texture_organi.py`: disegna la mappa degli organi interni (`tex/`), dalle posizioni del preparato colorato.
- `moto.py`: movimento ricalcato sui filmati di Fasciola hepatica adulta forniti come riferimento. Il verme resta ancorato con l'acetabolo e non avanza. Si muove l'avantcorpo: si piega lentamente di lato (circa ±18°, 5-10°/s come nei filmati), si allunga e si accorcia fino a circa un quarto, a tratti si solleva dal piano e sonda con la punta, poi si riabbassa. Le fasi di attività si alternano a fasi quasi immobili e i margini si increspano lentamente.
  La sequenza dei movimenti e le ampiezze le ho scelte io entro i valori misurati sui filmati, presumendo che siano a velocità reale.
- `build_scene.py`: crea `clonorchis.blend` (mesh, materiale con subsurface, armatura con un keyframe per fotogramma, festoni, luci, camera fissa).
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
