r"""Verify the v6 runtime model against v5: same surface and colour, new materials and joints.

  .venv\Scripts\python.exe scripts\check_rin_v6.py

Writes docs/rin-v6-check.json and exits non-zero when a check fails.
"""
from io import BytesIO
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_rin_glb import GLB

V5 = ROOT / "assets/rin/blender/production-v5/rin-articulated-v5.glb"
V6 = ROOT / "assets/rin/blender/production-v6/rin-articulated-v6.glb"
COMPANION = ROOT / "assets/rin/blender/production-v6/rin-companion.glb"
NEW_JOINTS = {"JacketHem.Back", "JacketCollar.L", "JacketCollar.R"}
Image.MAX_IMAGE_PIXELS = None


def surface(glb):
    return np.concatenate([np.column_stack((glb.accessor(p["attributes"]["POSITION"]), glb.accessor(p["attributes"]["TEXCOORD_0"])))
                           for mesh in glb.doc["meshes"] for p in mesh["primitives"]])


def image_bytes(glb, index):
    view = glb.doc["bufferViews"][glb.doc["images"][index]["bufferView"]]
    start = glb.binary + view.get("byteOffset", 0)
    return glb.raw[start:start + view["byteLength"]]


def texture_image(glb, reference):
    return glb.doc["textures"][reference["index"]]["source"]


def main():
    old, new = GLB(V5), GLB(V6)
    errors = []
    report = {"sha256": hashlib.sha256(new.raw).hexdigest(), "bytes": len(new.raw), "errors": errors}

    # The drawn surface and its UVs are exactly v5's.
    a, b = surface(old), surface(new)
    report["max_position_uv_error"] = float(cKDTree(a).query(b)[0].max())
    report["max_missing_source_vertex_error"] = float(cKDTree(b).query(a)[0].max())
    report["triangles"] = sum(new.doc["accessors"][p["indices"]]["count"] // 3 for m in new.doc["meshes"] for p in m["primitives"])
    if max(report["max_position_uv_error"], report["max_missing_source_vertex_error"]) > 1e-6:
        errors.append("Surface or UVs differ from v5")
    if report["triangles"] != 1269332:
        errors.append("Triangle count changed")

    # Colour and normal maps are byte-identical to v5; the roughness/metal map is the new one.
    old_images = {hashlib.sha256(image_bytes(old, i)).hexdigest() for i in range(len(old.doc["images"]))}
    materials = {m["name"]: m for m in new.doc["materials"]}
    report["materials"] = {}
    for name in ("Rin_Body_v6", "Rin_Jacket_v6", "Rin_Hair_v6"):
        material = materials.get(name)
        if material is None:
            errors.append(f"Missing material {name}")
            continue
        pbr = material["pbrMetallicRoughness"]
        colour = hashlib.sha256(image_bytes(new, texture_image(new, pbr["baseColorTexture"]))).hexdigest()
        normal = hashlib.sha256(image_bytes(new, texture_image(new, material["normalTexture"]))).hexdigest()
        orm = Image.open(BytesIO(image_bytes(new, texture_image(new, pbr["metallicRoughnessTexture"]))))
        channels = np.asarray(orm.convert("RGB").resize((1024, 1024)), dtype=np.float32) / 255
        extensions = sorted(material.get("extensions", {}))
        report["materials"][name] = {
            "colour_identical_to_v5": colour in old_images, "normal_identical_to_v5": normal in old_images,
            "orm_size": list(orm.size), "roughness_p02_p98": [round(float(np.percentile(channels[..., 1], p)), 3) for p in (2, 98)],
            "metallic_share": round(float((channels[..., 2] > 0.5).mean()), 4), "extensions": extensions,
            "emissive": "emissiveTexture" in material,
            # Baked occlusion lives in the red channel of the same image.
            "occlusion_declared": material.get("occlusionTexture", {}).get("index") == pbr["metallicRoughnessTexture"]["index"],
            "occlusion_p02_p98": [round(float(np.percentile(channels[..., 0], p)), 3) for p in (2, 98)],
        }
        entry = report["materials"][name]
        if not (entry["colour_identical_to_v5"] and entry["normal_identical_to_v5"]):
            errors.append(f"{name}: colour or normal map changed")
        if entry["roughness_p02_p98"][1] - entry["roughness_p02_p98"][0] < 0.25 or entry["metallic_share"] < 0.01:
            errors.append(f"{name}: surface map does not differentiate materials")
        if not entry["occlusion_declared"] or entry["occlusion_p02_p98"][1] - entry["occlusion_p02_p98"][0] < 0.2:
            errors.append(f"{name}: baked occlusion is missing")
    if "KHR_materials_sheen" not in report["materials"].get("Rin_Jacket_v6", {}).get("extensions", []):
        errors.append("Jacket has no cloth sheen")
    if not report["materials"].get("Rin_Body_v6", {}).get("emissive"):
        errors.append("Body indicators are not emissive")

    # Skin: the 64 v5 joints plus the three jacket joints, valid normalized weights.
    joints = [new.doc["nodes"][i]["name"] for i in new.doc["skins"][0]["joints"]]
    old_joints = {old.doc["nodes"][i]["name"] for i in old.doc["skins"][0]["joints"]}
    report["joints"] = len(joints)
    if set(joints) != old_joints | NEW_JOINTS or len(joints) != 67:
        errors.append("Unexpected joint set")
    report["new_joint_vertices"] = {}
    for mesh in new.doc["meshes"]:
        for primitive in mesh["primitives"]:
            attrs = primitive["attributes"]
            weights, indices = new.accessor(attrs["WEIGHTS_0"]), new.accessor(attrs["JOINTS_0"])
            if not np.isfinite(weights).all() or not np.allclose(weights.sum(1), 1, atol=1e-5) or indices.max() >= len(joints):
                errors.append(f"Invalid skin weights in {mesh['name']}")
            for name in NEW_JOINTS:
                used = int(((indices == joints.index(name)) & (weights > 0.01)).any(1).sum())
                if used:
                    report["new_joint_vertices"][name] = report["new_joint_vertices"].get(name, 0) + used
    if set(report["new_joint_vertices"]) != NEW_JOINTS:
        errors.append("A new jacket joint moves no vertices")
    report["animations"] = sorted(a["name"] for a in new.doc.get("animations", []))
    if not {"Rin_Idle", "Rin_Walk", "Rin_Run", "Rin_Wave"} <= set(report["animations"]):
        errors.append("Missing baked clips")
    morphs = sorted({name for mesh in new.doc["meshes"] for name in mesh.get("extras", {}).get("targetNames", [])})
    report["morph_targets"] = morphs
    if morphs != sorted(["JawOpen", "Smile", "Concern", "BrowRaise", "BlinkLeft", "BlinkRight"]):
        errors.append("Facial shapes changed")

    companion = GLB(COMPANION)
    nodes = {node.get("name") for node in companion.doc["nodes"]}
    names = {m["name"] for m in companion.doc["materials"]}
    report["companion"] = {
        "sha256": hashlib.sha256(companion.raw).hexdigest(), "bytes": len(companion.raw),
        "triangles": sum(companion.doc["accessors"][p["indices"]]["count"] // 3 for m in companion.doc["meshes"] for p in m["primitives"]),
        "parts": sorted(n for n in nodes if n and n.startswith("Companion")), "materials": sorted(names),
    }
    if not {"Companion", "Companion_Shell", "Companion_Frame", "Companion_Eye"} <= nodes:
        errors.append("Companion parts missing")
    if not {"Companion_Lens", "Companion_Ivory", "Companion_DarkMetal"} <= names:
        errors.append("Companion materials missing")
    report["ok"] = not errors
    (ROOT / "docs/rin-v6-check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
