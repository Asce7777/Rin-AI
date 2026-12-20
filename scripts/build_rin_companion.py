"""Model Rin's floating instrument companion and export it for the desktop renderer.

  blender --background --python-exit-code 1 --python scripts/build_rin_companion.py

Everything is generated here: a segmented ivory shell ring on a dark metal
frame, brass couplings, amber indicator lights and a large teal-lensed eye carried on
a single vertical axle, like a gyroscope (see assets/rin/design/rin-technician-reference.png). The parts are
separate objects so the renderer can spin the shell, aim the eye and pulse the
lens:

  Companion            root (empty)
    Companion_Shell    ivory segments and their brass trim
    Companion_Frame    frame ring, spokes, couplings and indicator lights
    Companion_Eye      housing, bezel, lens and iris

Outputs go to assets/rin/blender/production-v6/: rin-companion.blend,
rin-companion.glb and review renders. One Blender unit is one metre; the ring
faces -Y in Blender, which is +Z (toward the viewer) in the exported glTF.
"""
from math import cos, pi, sin, sqrt, tau
from pathlib import Path
import hashlib
import json
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/rin/blender/production-v6"
REVIEW = OUT / "review"

RING_RADIUS = 0.104      # centre line of the shell segments
SHELL_RADIAL = 0.0205    # half-width of a segment across the ring
SHELL_AXIAL = 0.0128     # half-thickness of a segment along the ring's axis
SEGMENTS = 4
SEGMENT_ARC = 73.0       # degrees covered by each ivory segment
FRAME_RADIUS = 0.0985
FRAME_TUBE = 0.0072
EYE_RADIUS = 0.044        # the eye is the heart of it: a third of the ring across, as on the design sheet


def material(name, color, *, metallic=0.0, roughness=0.5, coat=0.0, coat_roughness=0.05,
             emission=None, emission_strength=0.0, sheen=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = mat.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (*color, 1.0)
    shader.inputs["Metallic"].default_value = metallic
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Coat Weight"].default_value = coat
    shader.inputs["Coat Roughness"].default_value = coat_roughness
    shader.inputs["Sheen Weight"].default_value = sheen
    if emission is not None:
        shader.inputs["Emission Color"].default_value = (*emission, 1.0)
        shader.inputs["Emission Strength"].default_value = emission_strength
    return mat


def superellipse(angle, half_width, half_height, power=3.2):
    """A rounded-box cross-section point for a parameter around the profile."""
    c, s = cos(angle), sin(angle)
    return (half_width * abs(c) ** (2.0 / power) * (1 if c >= 0 else -1),
            half_height * abs(s) ** (2.0 / power) * (1 if s >= 0 else -1))


def ring_point(theta, radial, axial, radius):
    """A point on a ring lying in the XZ plane whose axis is Y."""
    r = radius + radial
    return Vector((r * cos(theta), axial, r * sin(theta)))


def swept_arc(bm, *, radius, half_width, half_height, start, length, steps=40, profile=20,
              power=3.2, closed=False, round_ends=0.16, material_index=0):
    """Sweep a rounded profile along an arc; open arcs taper into rounded, capped ends."""
    rows = []
    count = steps if closed else steps + 1
    for i in range(count):
        u = i / steps
        scale = 1.0
        if not closed and round_ends > 0:
            edge = min(u, 1.0 - u) / round_ends
            if edge < 1.0:
                scale = max(0.06, sqrt(max(0.0, 1.0 - (1.0 - edge) ** 2)))
        theta = start + length * u
        row = []
        for j in range(profile):
            x, y = superellipse(tau * j / profile, half_width * scale, half_height * scale, power)
            row.append(bm.verts.new(ring_point(theta, x, y, radius)))
        rows.append(row)
    for i in range(len(rows) - (0 if closed else 1)):
        a, b = rows[i], rows[(i + 1) % len(rows)]
        for j in range(profile):
            face = bm.faces.new((a[j], a[(j + 1) % profile], b[(j + 1) % profile], b[j]))
            face.material_index = material_index
            face.smooth = True
    if not closed:
        for row, flip in ((rows[0], True), (rows[-1], False)):
            face = bm.faces.new(row if not flip else list(reversed(row)))
            face.material_index = material_index
            face.smooth = True
    return rows


def add_sphere(bm, center, radius, *, scale=(1, 1, 1), material_index=0, u=28, v=18):
    result = bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=radius)
    matrix = Matrix.Translation(center) @ Matrix.Diagonal((*scale, 1.0))
    bmesh.ops.transform(bm, matrix=matrix, verts=result["verts"])
    for face in {f for vert in result["verts"] for f in vert.link_faces}:
        face.material_index = material_index
        face.smooth = True


def add_cylinder(bm, start, end, radius, *, radius_end=None, material_index=0, sides=18):
    start, end = Vector(start), Vector(end)
    axis = end - start
    result = bmesh.ops.create_cone(bm, cap_ends=True, segments=sides, radius1=radius,
                                   radius2=radius if radius_end is None else radius_end, depth=axis.length)
    rotation = Vector((0, 0, 1)).rotation_difference(axis.normalized()).to_matrix().to_4x4()
    bmesh.ops.transform(bm, matrix=Matrix.Translation((start + end) / 2) @ rotation, verts=result["verts"])
    for face in {f for vert in result["verts"] for f in vert.link_faces}:
        face.material_index = material_index
        face.smooth = len(face.verts) == 4


def add_axial_torus(bm, y, major, minor, *, material_index=0, steps=48, profile=12):
    """A torus around the Y axis at height ``y`` (used for bezels and iris rings)."""
    rows = []
    for i in range(steps):
        theta = tau * i / steps
        row = []
        for j in range(profile):
            phi = tau * j / profile
            r = major + minor * cos(phi)
            row.append(bm.verts.new((r * cos(theta), y + minor * sin(phi), r * sin(theta))))
        rows.append(row)
    for i in range(steps):
        a, b = rows[i], rows[(i + 1) % steps]
        for j in range(profile):
            face = bm.faces.new((a[j], b[j], b[(j + 1) % profile], a[(j + 1) % profile]))
            face.material_index = material_index
            face.smooth = True


def add_lens(bm, y, radius, bulge, *, material_index=0, rings=10, steps=48):
    """A shallow dome facing -Y."""
    center = bm.verts.new((0, y - bulge, 0))
    previous = None
    for ring in range(1, rings + 1):
        t = ring / rings
        r = radius * t
        depth = y - bulge * (1.0 - t * t)
        current = [bm.verts.new((r * cos(tau * i / steps), depth, r * sin(tau * i / steps))) for i in range(steps)]
        for i in range(steps):
            j = (i + 1) % steps
            face = (bm.faces.new((center, current[j], current[i])) if previous is None
                    else bm.faces.new((previous[i], previous[j], current[j], current[i])))
            face.material_index = material_index
            face.smooth = True
        previous = current


def finish(name, bm, materials, parent):
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for mat in materials:
        mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = parent
    return obj


def build(scene_is_new=True):
    """Create the companion in the current scene and return its root object."""
    ivory = material("Companion_Ivory", (0.62, 0.585, 0.52), roughness=0.38, coat=0.45, coat_roughness=0.12)
    dark = material("Companion_DarkMetal", (0.045, 0.05, 0.06), metallic=1.0, roughness=0.36)
    brass = material("Companion_Brass", (0.80, 0.52, 0.20), metallic=1.0, roughness=0.27)
    lens = material("Companion_Lens", (0.0, 0.16, 0.17), roughness=0.08, coat=1.0, coat_roughness=0.03,
                    emission=(0.02, 0.80, 0.74), emission_strength=2.6)
    amber = material("Companion_Amber", (0.25, 0.12, 0.02), roughness=0.25,
                     emission=(1.0, 0.56, 0.12), emission_strength=3.0)
    teal_line = material("Companion_TealLine", (0.01, 0.07, 0.08), roughness=0.3,
                         emission=(0.10, 0.85, 0.80), emission_strength=1.6)
    glass = material("Companion_Glass", (0.012, 0.016, 0.02), roughness=0.05, coat=1.0, coat_roughness=0.02)

    root = bpy.data.objects.new("Companion", None)
    root.empty_display_size = 0.05
    bpy.context.scene.collection.objects.link(root)

    # --- shell: four ivory segments, each two plates on a dark carrier ----------------
    bm = bmesh.new()
    arc = SEGMENT_ARC * pi / 180.0
    seam = 1.3 * pi / 180.0                               # panel gap between the two plates
    plate = (arc - seam) / 2
    for index in range(SEGMENTS):
        middle = pi / 4 + index * tau / SEGMENTS
        # The carrier shows through the panel gap and lines the inside of the ring.
        swept_arc(bm, radius=RING_RADIUS - 0.0012, half_width=SHELL_RADIAL * 0.93, half_height=SHELL_AXIAL * 0.80,
                  start=middle - arc * 0.485, length=arc * 0.97, steps=40, profile=20, power=4.0,
                  round_ends=0.05, material_index=2)
        for start in (middle - arc / 2, middle + seam / 2):
            swept_arc(bm, radius=RING_RADIUS, half_width=SHELL_RADIAL, half_height=SHELL_AXIAL,
                      start=start, length=plate, steps=26, profile=28, power=5.2, round_ends=0.09)
        # Brass trim along the inner edge of both faces, and a teal light line inside the ring.
        for side in (-1, 1):
            before = len(bm.verts)
            swept_arc(bm, radius=RING_RADIUS - SHELL_RADIAL * 0.66, half_width=0.0013, half_height=0.0011,
                      start=middle - arc * 0.42, length=arc * 0.84, steps=34, profile=8, power=2.0,
                      round_ends=0.06, material_index=1)
            bm.verts.ensure_lookup_table()
            for vert in bm.verts[before:]:
                vert.co.y += side * (SHELL_AXIAL * 0.995)
        swept_arc(bm, radius=RING_RADIUS - SHELL_RADIAL * 0.985, half_width=0.0010, half_height=0.0030,
                  start=middle - arc * 0.40, length=arc * 0.80, steps=34, profile=8, power=2.4,
                  round_ends=0.08, material_index=3)
    shell = finish("Companion_Shell", bm, [ivory, brass, dark, teal_line], root)

    # --- frame: ring, spokes, couplings and indicator lights -----------------------
    bm = bmesh.new()
    swept_arc(bm, radius=FRAME_RADIUS, half_width=FRAME_TUBE, half_height=FRAME_TUBE * 0.9, start=0.0, length=tau,
              steps=96, profile=14, power=2.0, closed=True)
    for index in range(SEGMENTS):
        gap = index * tau / SEGMENTS                      # the gaps sit on the axes
        direction = Vector((cos(gap), 0, sin(gap)))
        tangent = Vector((-sin(gap), 0, cos(gap)))
        # Brass coupling block bridging two segments, with an amber light on its face.
        swept_arc(bm, radius=RING_RADIUS, half_width=SHELL_RADIAL * 0.70, half_height=SHELL_AXIAL * 0.74,
                  start=gap - 0.105, length=0.21, steps=10, profile=16, power=4.0, round_ends=0.0, material_index=1)
        add_sphere(bm, direction * (RING_RADIUS + SHELL_RADIAL * 0.10) + Vector((0, -SHELL_AXIAL * 0.74, 0)),
                   0.0046, scale=(1.0, 0.30, 1.0), material_index=2, u=16, v=10)
        add_sphere(bm, direction * (RING_RADIUS + SHELL_RADIAL * 0.70), 0.0036, scale=(0.45, 1.6, 0.45),
                   material_index=2, u=14, v=8)
        # The eye hangs on one vertical axle (top and bottom), so the ring can turn about it
        # like a gyroscope. Each half has a collar at the housing and at the frame.
        if abs(direction.z) > 0.5:
            inner, outer = direction * (EYE_RADIUS * 0.92), direction * (FRAME_RADIUS - FRAME_TUBE * 0.4)
            add_cylinder(bm, inner, outer, 0.0036, material_index=0)
            add_cylinder(bm, direction * (EYE_RADIUS * 0.96), direction * (EYE_RADIUS * 0.96 + 0.012), 0.0068,
                         radius_end=0.0048, material_index=1)
            add_cylinder(bm, outer - direction * 0.011, outer, 0.0050, radius_end=0.0066, material_index=1)
        # Small bolt heads either side of each coupling.
        for sign in (-1, 1):
            bolt = direction * RING_RADIUS + tangent * sign * 0.0135 + Vector((0, -SHELL_AXIAL * 0.76, 0))
            add_cylinder(bm, bolt, bolt + Vector((0, -0.0016, 0)), 0.0021, material_index=0, sides=6)
    frame = finish("Companion_Frame", bm, [dark, brass, amber], root)

    # --- eye: housing, bezel, lens, iris and a rear cap ------------------------------
    bm = bmesh.new()
    add_sphere(bm, (0, 0, 0), EYE_RADIUS, scale=(1.0, 0.86, 1.0), material_index=0, u=40, v=24)
    front = -EYE_RADIUS * 0.86
    k = EYE_RADIUS / 0.034                                                        # detail sizes follow the housing
    add_axial_torus(bm, front + 0.0075 * k, 0.0252 * k, 0.0040 * k, material_index=1)        # brass bezel
    add_axial_torus(bm, front + 0.0050 * k, 0.0200 * k, 0.0017 * k, material_index=3)        # glass retaining ring
    add_lens(bm, front + 0.0052 * k, 0.0196 * k, 0.0068 * k, material_index=2)               # glowing lens
    add_axial_torus(bm, front - 0.0006 * k, 0.0128 * k, 0.0007 * k, material_index=3, steps=40, profile=8)   # outer iris ring
    add_axial_torus(bm, front - 0.0011 * k, 0.0074 * k, 0.0006 * k, material_index=3, steps=36, profile=8)   # inner iris ring
    add_lens(bm, front - 0.0015 * k, 0.0030 * k, 0.0011 * k, material_index=3, rings=4, steps=24)             # pupil
    add_axial_torus(bm, -front - 0.0060 * k, 0.0200 * k, 0.0030 * k, material_index=1)       # rear brass ring
    add_cylinder(bm, (0, -front - 0.004 * k, 0), (0, -front + 0.0075 * k, 0), 0.0150 * k, radius_end=0.0100 * k, material_index=0, sides=24)
    add_sphere(bm, (0, -front + 0.0078 * k, 0), 0.0046 * k, scale=(1, 0.5, 1), material_index=4, u=14, v=8)   # rear status light
    # Equatorial accent band around the housing.
    swept_arc(bm, radius=EYE_RADIUS * 1.004, half_width=0.0013, half_height=0.0034, start=0.0, length=tau,
              steps=64, profile=8, power=2.2, closed=True, material_index=1)
    eye = finish("Companion_Eye", bm, [dark, brass, lens, glass, amber], root)

    for obj in (shell, frame, eye):
        obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
        modifier = obj.modifiers.new("Weighted normals", "WEIGHTED_NORMAL")
        modifier.keep_sharp = True
    root["rin_part"] = "Floating instrument companion"
    root["rin_units"] = "metres; ring faces -Y; the ring turns about the vertical axle (Z) while the eye stays aimed"
    return root


def render_review(root):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x, scene.render.resolution_y = 1100, 1100
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    world = bpy.data.worlds.new("Companion review")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.045, 0.06, 0.08, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    scene.world = world
    for name, location, energy, color, size in (
        ("Key", (-0.45, -0.75, 0.55), 16, (1.0, 0.93, 0.84), 0.5),
        ("Fill", (0.60, -0.50, -0.10), 5, (0.70, 0.86, 1.0), 0.8),
        ("Rim", (0.25, 0.60, 0.45), 22, (0.55, 0.95, 1.0), 0.4),
    ):
        data = bpy.data.lights.new(name, "AREA")
        data.energy, data.color, data.size = energy, color, size
        light = bpy.data.objects.new(name, data)
        light.location = location
        scene.collection.objects.link(light)
        light.rotation_euler = (Vector((0, 0, 0)) - Vector(location)).to_track_quat("-Z", "Y").to_euler()
    camera_data = bpy.data.cameras.new("Companion camera")
    camera_data.lens = 85
    camera = bpy.data.objects.new("Companion camera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    REVIEW.mkdir(parents=True, exist_ok=True)
    shots = []
    for name, position in (("companion-front", (0.0, -0.72, 0.0)), ("companion-three-quarter", (0.42, -0.58, 0.20)),
                           ("companion-side", (0.74, -0.06, 0.05)), ("companion-back", (-0.30, 0.62, 0.22))):
        camera.location = position
        camera.rotation_euler = (Vector((0, 0, 0)) - Vector(position)).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(REVIEW / f"{name}.png")
        bpy.ops.render.render(write_still=True)
        shots.append(f"{name}.png")
    for obj in list(scene.collection.objects):
        if obj.type in {"LIGHT", "CAMERA"}:
            bpy.data.objects.remove(obj)
    return shots


def export(root):
    OUT.mkdir(parents=True, exist_ok=True)
    blend, glb = OUT / "rin-companion.blend", OUT / "rin-companion.glb"
    bpy.ops.object.select_all(action="DESELECT")
    for obj in [root, *root.children]:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = root
    bpy.ops.export_scene.gltf(filepath=str(glb), export_format="GLB", use_selection=True, export_apply=True,
                              export_yup=True, export_tangents=False, export_cameras=False, export_lights=False,
                              export_animations=False, export_extras=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True)
    return blend, glb


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    root = build()
    bpy.context.view_layer.update()
    meshes = [child for child in root.children if child.type == "MESH"]
    triangles = sum(len(p.vertices) - 2 for mesh in meshes for p in mesh.data.polygons)
    corners = [mesh.matrix_world @ Vector(corner) for mesh in meshes for corner in mesh.bound_box]
    size = [round(max(c[i] for c in corners) - min(c[i] for c in corners), 4) for i in range(3)]
    shots = render_review(root) if "--no-render" not in sys.argv else []
    blend, glb = export(root)
    report = {
        "asset": str(glb.relative_to(ROOT)).replace("\\", "/"),
        "authoring": str(blend.relative_to(ROOT)).replace("\\", "/"),
        "bytes": glb.stat().st_size, "sha256": hashlib.sha256(glb.read_bytes()).hexdigest(),
        "triangles": triangles, "size_m": size,
        "parts": [mesh.name for mesh in meshes],
        "materials": sorted({slot.material.name for mesh in meshes for slot in mesh.material_slots}),
        "review": shots,
    }
    (ROOT / "docs/rin-companion-build.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("RIN_COMPANION", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
