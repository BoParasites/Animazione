# Clonorchis sinensis in Blender

- `forma.py`: profilo a riposo (larghezza e spessore lungo il corpo, in mm).
- `texture_organi.py`: disegna la mappa degli organi interni (`tex/`), dalle posizioni del preparato colorato.
- `moto.py`: movimento ricavato dal video endoscopico (parte posteriore ferma, avantcorpo che si allunga e si accorcia, ondeggia, si torce; lobi che scorrono sui margini).
- `build_scene.py`: crea `clonorchis.blend` (mesh, materiale con subsurface, armatura con un keyframe per fotogramma, festoni, luci, camera fissa).
- `render.py`: rendering Cycles da riga di comando.

Rigenerare: `python texture_organi.py && python build_scene.py` (serve `bpy` 5.3, Python 3.13).
Aprire `clonorchis.blend` in Blender 5.3 o successivo: l'animazione è già nei keyframe, non servono script.
Unità: 1 = 1 mm.
