"""Stage 1 of the v6 build: read what the material pass needs out of the v5 master.

  blender --background --python-exit-code 1 --python scripts/prepare_rin_v6.py

Writes assets/rin/blender/production-v6/build/ (regenerable, not shipped):
  albedo.png     the packed colour atlas, at 4096 px
  regions.npz    every UV triangle with the part it belongs to and where it sits on the body

Nothing in the v5 file is changed. Stage 2 (scripts/make_rin_v6_textures.py, ordinary
Python) turns these into the roughness/metal and emission maps; stage 3
(scripts/build_rin_v6.py) builds the model.
"""
from pathlib import Path
import time

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets/rin/blender/production-v5/rin-articulated-v5.blend"
BUILD = ROOT / "assets/rin/blender/production-v6/build"
PARTS = {"Rin_Body_v5": 1, "Rin_Jacket_v5": 2, "Rin_Hair_v5": 3, "Rin_Face_v5": 4}
START = time.monotonic()


def log(message):
    print("RIN_V6_PREPARE", round(time.monotonic() - START, 1), message, flush=True)


bpy.ops.wm.open_mainfile(filepath=str(SOURCE))
BUILD.mkdir(parents=True, exist_ok=True)

image = bpy.data.images["Image_0"]
copy = image.copy()
copy.scale(4096, 4096)
copy.filepath_raw = str(BUILD / "albedo.png")
copy.file_format = "PNG"
copy.save()
log("saved albedo.png")

uvs, parts, centres = [], [], []
for name, part in PARTS.items():
    mesh = bpy.data.objects[name].data
    mesh.calc_loop_triangles()
    count = len(mesh.loop_triangles)
    loops = np.empty(count * 3, np.int32)
    mesh.loop_triangles.foreach_get("loops", loops)
    vertices = np.empty(count * 3, np.int32)
    mesh.loop_triangles.foreach_get("vertices", vertices)
    uv = np.empty(len(mesh.loops) * 2, np.float32)
    mesh.uv_layers["UVMap"].data.foreach_get("uv", uv)
    co = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    uvs.append(uv.reshape(-1, 2)[loops].reshape(count, 3, 2))
    centres.append(co.reshape(-1, 3)[vertices].reshape(count, 3, 3).mean(axis=1))
    parts.append(np.full(count, part, np.uint8))
    log({name: count})
np.savez_compressed(BUILD / "regions.npz", uv=np.concatenate(uvs).astype(np.float32),
                    centre=np.concatenate(centres).astype(np.float32), part=np.concatenate(parts))
log("saved regions.npz")
