"""Select the verified v6 model and her companion; v5 remains available for rollback
(run scripts/select_rin_v5.py)."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
build = json.loads((ROOT / "docs/rin-v6-build.json").read_text())
check = json.loads((ROOT / "docs/rin-v6-check.json").read_text())
if not check["ok"]:
    raise RuntimeError("v6 validation has not passed")
if check["sha256"] != build["sha256"]:
    raise RuntimeError("v6 validation belongs to a different build")
asset = ROOT / build["runtime_asset"]
if hashlib.sha256(asset.read_bytes()).hexdigest() != build["sha256"]:
    raise RuntimeError("v6 asset does not match the validated build")
companion = ROOT / "assets/rin/blender/production-v6/rin-companion.glb"
if hashlib.sha256(companion.read_bytes()).hexdigest() != check["companion"]["sha256"]:
    raise RuntimeError("Companion does not match the validated build")
spec = {
    "id": "rin-articulated-v6", "name": "Rin Articulated v6",
    "url": "../blender/production-v6/rin-articulated-v6.glb",
    "sha256": build["sha256"], "bytes": asset.stat().st_size,
    "triangles": 1269332, "joints": 67, "morph_targets": build["morph_targets"],
    "authoring_master": build["authoring_master"],
    "source_master": "assets/rin/blender/production-v5/rin-articulated-v5.blend",
    "runtime_color_size": 8192, "master_color_size": 8192,
    "parts": ["body", "face", "hair", "jacket"], "finger_bones": 30, "twist_bones": 8,
    "secondary_bones": ["HairSway.L", "HairSway.R", "HairSway.Back", "JacketHem.L", "JacketHem.R",
                        "JacketHem.Back", "JacketCollar.L", "JacketCollar.R"],
    "preserve_source_detail": True,
    "companion": {"url": "../blender/production-v6/rin-companion.glb", "sha256": check["companion"]["sha256"],
                  "bytes": companion.stat().st_size, "triangles": check["companion"]["triangles"]},
}
path = ROOT / "assets/rin/design/runtime-model.json"
temporary = path.with_suffix(".json.tmp")
temporary.write_text(json.dumps(spec, indent=2) + "\n")
temporary.replace(path)
print(json.dumps(spec, indent=2))
