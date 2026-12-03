"""Rendering della scena Blender: python render.py --blend clonorchis.blend --outdir DIR
   [--frames 1,100,200 | --start 1 --end 600] [--res 1920x1080] [--samples 64] [--step 1]"""
import bpy, os, sys, time
argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
args = {}
for i, a in enumerate(argv):
    if a.startswith('--'):
        args[a[2:]] = argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith('--') else True
bpy.ops.wm.open_mainfile(filepath=os.path.abspath(args['blend']))
sc = bpy.context.scene
if 'res' in args:
    w, h = map(int, args['res'].split('x'))
    sc.render.resolution_x, sc.render.resolution_y = w, h
if 'samples' in args:
    sc.cycles.samples = int(args['samples'])
if 'mblur' in args:
    sc.render.use_motion_blur = args['mblur'] != '0'
if 'expo' in args:
    sc.view_settings.exposure = float(args['expo'])
sc.render.threads_mode = 'AUTO'
out = os.path.abspath(args['outdir'])
os.makedirs(out, exist_ok=True)
if 'frames' in args:
    frames = [int(float(x)) for x in args['frames'].split(',')]
else:
    frames = list(range(int(args.get('start', 1)), int(args.get('end', sc.frame_end)) + 1, int(args.get('step', 1))))
sc.render.image_settings.file_format = 'PNG'
for f in frames:
    t0 = time.time()
    sc.frame_set(f)
    sc.render.filepath = os.path.join(out, f'f_{f:04d}.png')
    bpy.ops.render.render(write_still=True)
    print(f'fotogramma {f}  {time.time() - t0:.1f} s', flush=True)
