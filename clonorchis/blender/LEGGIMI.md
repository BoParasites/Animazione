# Clonorchis sinensis in Blender

- `forma.py`: profilo a riposo (larghezza e spessore lungo il corpo, in mm).
- `texture_organi.py`: disegna la mappa degli organi interni (`tex/`), dalle posizioni del preparato colorato.
- `moto.py`: locomozione dei trematodi digenei come descritta per Fasciola hepatica e altri digenei. Le ventose si attaccano a turno: l'acetabolo tiene mentre l'avantcorpo si allunga e sonda; poi la ventosa orale si attacca e l'avantcorpo, accorciandosi, tira avanti il corpo. Durante il trascinamento un'onda peristaltica percorre il corpo all'indietro. I passi vengono a raffiche, con una pausa di quiete.
  Le durate (passo di circa 4 s, 3 passi, pausa di 2,5 s, poi un altro passo) e le ampiezze sono stime: la letteratura trovata descrive il tipo di movimento ma non dà tempi né velocità per l'adulto.
- `build_scene.py`: crea `clonorchis.blend` (mesh, materiale con subsurface, armatura con un keyframe per fotogramma, festoni, luci, camera fissa).
- `render.py`: rendering Cycles da riga di comando.

Rigenerare: `python texture_organi.py && python build_scene.py` (serve `bpy` 5.3, Python 3.13).
Aprire `clonorchis.blend` in Blender 5.3 o successivo: l'animazione è già nei keyframe, non servono script.
Unità: 1 = 1 mm.

Riferimenti per il movimento:
- Bennett CE (1975), giovani di F. hepatica: attacco e distacco alternati delle ventose con peristalsi vermiforme. PMID 1185430.
- Holmes SD, Fairweather I (1983), adulto in vitro: movimento ritmico, raffiche di contrazioni più forti alternate a fasi di minore attività. https://doi.org/10.1016/0014-4894(83)90082-6
- Sukhdeo MVK et al. (1988): il ciclo locomotorio è un'azione stereotipata. PMID 3379530.
- Zhang S et al. (2019), Schistosoma: marcia a due ancore (ventosa orale e acetabolo) e onde peristaltiche retrograde. https://doi.org/10.1098/rsif.2018.0675
- Basch PF (1984), Schistosoma: movimento a "looping". https://doi.org/10.4269/ajtmh.1984.33.911
- Krupenko DY, Dobrovolskij AA (2018): l'avantcorpo è più mobile del corpo posteriore. https://doi.org/10.1007/s00436-018-6085-2
