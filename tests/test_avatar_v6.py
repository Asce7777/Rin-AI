"""Rin's v6 model, her companion, and the Control Center's model panel and gauges."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

ROOT = Path(__file__).resolve().parents[1]


def glb_document(path):
    from scripts.check_rin_glb import GLB
    return GLB(path)


def test_selected_model_is_the_verified_v6_build_with_its_companion():
    from avatar.model import current_model
    spec, path = current_model()
    assert spec["id"] == "rin-articulated-v6" and path.name == "rin-articulated-v6.glb"
    build = json.loads((ROOT / "docs/rin-v6-build.json").read_text())
    check = json.loads((ROOT / "docs/rin-v6-check.json").read_text())
    assert check["ok"] and check["errors"] == []
    assert spec["sha256"] == build["sha256"] == check["sha256"]
    # Nothing of her surface or colour changed; only how it responds to light and moves.
    assert check["max_position_uv_error"] < 1e-6 and check["triangles"] == 1269332
    assert all(m["colour_identical_to_v5"] and m["normal_identical_to_v5"] for m in check["materials"].values())
    companion = ROOT / "assets/rin/web" / spec["companion"]["url"]
    assert companion.resolve().is_relative_to((ROOT / "assets/rin").resolve())
    assert hashlib.sha256(companion.read_bytes()).hexdigest() == spec["companion"]["sha256"] == check["companion"]["sha256"]


def test_v6_materials_tell_surfaces_apart_and_the_jacket_is_cloth():
    from avatar.model import current_model
    _, path = current_model()
    document = glb_document(path).doc
    materials = {m["name"]: m for m in document["materials"]}
    assert {"Rin_Body_v6", "Rin_Jacket_v6", "Rin_Hair_v6"} <= set(materials)
    assert "KHR_materials_sheen" in materials["Rin_Jacket_v6"].get("extensions", {})
    assert "KHR_materials_sheen" not in materials["Rin_Hair_v6"].get("extensions", {})   # a sheen tinted her hair teal
    assert "emissiveTexture" in materials["Rin_Body_v6"] and "emissiveTexture" not in materials["Rin_Hair_v6"]
    # All three share one colour atlas and one roughness/metal map.
    trio = [materials[name] for name in ("Rin_Body_v6", "Rin_Jacket_v6", "Rin_Hair_v6")]
    colour = {document["textures"][m["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"] for m in trio}
    surface = {document["textures"][m["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"]]["source"] for m in trio}
    assert len(colour) == 1 and len(surface) == 1
    check = json.loads((ROOT / "docs/rin-v6-check.json").read_text())
    low, high = check["materials"]["Rin_Body_v6"]["roughness_p02_p98"]
    assert high - low > 0.3 and check["materials"]["Rin_Body_v6"]["metallic_share"] > 0.01


def test_new_jacket_joints_move_cloth_and_never_more_than_the_body_keeps():
    from avatar.model import current_model
    _, path = current_model()
    glb = glb_document(path)
    joints = [glb.doc["nodes"][i]["name"] for i in glb.doc["skins"][0]["joints"]]
    mesh = next(m for m in glb.doc["meshes"] if "Jacket" in m["name"])
    moved = {}
    for primitive in mesh["primitives"]:
        weights = glb.accessor(primitive["attributes"]["WEIGHTS_0"])
        indices = glb.accessor(primitive["attributes"]["JOINTS_0"])
        for name in ("JacketHem.Back", "JacketCollar.L", "JacketCollar.R"):
            share = np.where(indices == joints.index(name), weights, 0).sum(1)
            moved[name] = (int((share > 0.01).sum()), float(share.max()))
    for name, (count, strongest) in moved.items():
        assert count > 3000, name                     # a real region, not a few stray vertices
        assert strongest <= 0.5, name                 # the body always keeps at least half of every vertex


def test_companion_model_has_the_parts_and_materials_the_renderer_drives():
    document = glb_document(ROOT / "assets/rin/blender/production-v6/rin-companion.glb").doc
    nodes = {node.get("name"): node for node in document["nodes"]}
    assert {"Companion", "Companion_Shell", "Companion_Frame", "Companion_Eye"} <= set(nodes)
    materials = {m["name"]: m for m in document["materials"]}
    for name in ("Companion_Lens", "Companion_TealLine", "Companion_Amber"):
        assert max(materials[name].get("emissiveFactor", [0, 0, 0])) > 0, name
    assert materials["Companion_DarkMetal"]["pbrMetallicRoughness"].get("metallicFactor", 1) == 1
    assert "KHR_materials_clearcoat" in materials["Companion_Ivory"].get("extensions", {})
    primitives = [p for m in document["meshes"] for p in m["primitives"]]
    triangles = sum(document["accessors"][p["indices"]]["count"] // 3 for p in primitives)
    assert 10_000 < triangles < 80_000                # detailed, but nothing next to her 1.27 million
    # About the size of her head: a quarter of a metre across, and flat like a ring.
    low = np.min([document["accessors"][p["attributes"]["POSITION"]]["min"] for p in primitives], axis=0)
    high = np.max([document["accessors"][p["attributes"]["POSITION"]]["max"] for p in primitives], axis=0)
    size = high - low
    assert 0.20 < size[0] < 0.30 and 0.20 < size[1] < 0.30 and size[2] < 0.10


def test_recorded_runtime_check_belongs_to_this_build_and_shows_smoother_transitions():
    from avatar.model import current_model
    spec, _ = current_model()
    report = json.loads((ROOT / "docs/rin-v6-runtime-check.json").read_text())
    assert report["ok"] and report["errors"] == [] and report["model_sha256"] == spec["sha256"]
    assert len(report["poses"]) == 30 and all(p["finite"] for p in report["poses"])
    motion = report["motion"]
    assert motion["mean_peak_inertial"] < 0.6 * motion["mean_peak_crossfade"]
    # Her companion dims when she sleeps and brightens when she speaks.
    glow = {p["action"]: p["companion_glow"] for p in report["poses"]}
    assert glow["sleep"] < glow["idle"] < glow["wave"]
    # Cloth lifts on steps and hops, and no spring runs away.
    assert motion["lift_peak"] > 0.01
    assert all(0 < max(v["x"], v["z"]) < 0.25 for v in motion["secondary_peak"].values())


def test_renderer_sources_wire_the_companion_inertia_and_stage_mode():
    web = ROOT / "assets/rin/web"
    character = (web / "character.js").read_text(encoding="utf-8")
    native = (web / "native-character.js").read_text(encoding="utf-8")
    life = (web / "native-life.js").read_text(encoding="utf-8")
    viewer = (web / "viewer.js").read_text(encoding="utf-8")
    assert "beginInertia" in character and "legacyBlend" in character      # the old cross-fade stays measurable
    assert "createCompanion(current.companion" in native and "companion?.update" in native
    for joint in ("JacketHemBack", "JacketCollarL", "JacketCollarR"):
        assert joint in life
    assert "parameters.has('stage')" in viewer
    page = (web / "index.html").read_text(encoding="utf-8")
    assert 'id="hud"' in page and "body.stage" in page
    # The page still may not load anything from the network.
    assert "default-src 'self' file: qrc: data:" in page
    assert "http://" not in page and "https://" not in page


@pytest.mark.parametrize("rgb,expected", [
    ((0.95, 0.55, 0.10), "orange"), ((0.15, 0.85, 0.80), "teal"), ((0.93, 0.76, 0.68), "skin"),
    ((0.94, 0.94, 0.92), "white"), ((0.08, 0.08, 0.10), "dark"), ((0.16, 0.22, 0.42), "navy"), ((0.50, 0.50, 0.52), "grey"),
])
def test_texture_pass_classifies_her_palette(rgb, expected):
    from scripts.make_rin_v6_textures import colour_classes
    classes = colour_classes(np.array([[rgb]], dtype=np.float32))
    assert bool(classes[expected][0, 0]), {name: bool(mask[0, 0]) for name, mask in classes.items()}
    if expected in {"orange", "teal"}:                 # the two that change the material most must not overlap others
        assert not classes["skin"][0, 0] and not classes["white"][0, 0]


# ---------------------------------------------------------------------------
# Control Center widgets
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def app():
    instance = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    instance.setQuitOnLastWindowClosed(False)
    return instance


def test_ring_gauge_clamps_and_shows_an_unknown_reading_as_empty(app):
    from rin_app.hud import RingGauge
    gauge = RingGauge()
    assert gauge.value() is None
    gauge.set_value(0.42, "gold")
    assert gauge.value() == pytest.approx(0.42) and gauge.tone() == "gold"
    gauge.set_value(7, "nonsense")
    assert gauge.value() == 1.0 and gauge.tone() == "neutral"
    gauge.set_value(-3)
    assert gauge.value() == 0.0
    gauge.set_value(None)
    assert gauge.value() is None
    gauge.grab()                                        # paints in every state without error


def test_model_panel_shows_a_still_until_asked_and_can_unload(app, tmp_path):
    from rin_app.hud import ModelStage
    created, states = [], []

    def factory(parent):
        created.append(QtWidgets.QLabel("live", parent))
        return created[-1]
    stage = ModelStage(tmp_path / "missing.png", model_name="Rin Test", view_factory=factory)
    stage.changed.connect(states.append)
    assert not stage.live and created == []             # building the panel loads nothing
    assert stage.artwork.pixmap.isNull() and stage.caption.text() == "RIN TEST"
    stage.artwork.grab()                                # a missing still is drawn as a message, not an error
    assert stage.load() and stage.live and len(created) == 1
    assert stage.caption.text() == "LIVE" and stage.load_button.isHidden() and not stage.unload_button.isHidden()
    assert stage.load() and len(created) == 1           # asking twice does not start a second renderer
    stage.unload()
    assert not stage.live and stage.unload_button.isHidden() and not stage.load_button.isHidden()
    assert stage.caption.text() == "RIN TEST" and states == [True, False]
    stage.unload()                                      # harmless when nothing is loaded
    stage.deleteLater()


def test_model_panel_reports_a_renderer_that_cannot_start(app, tmp_path):
    from rin_app.hud import ModelStage

    def broken(parent):
        raise RuntimeError("no GPU process")
    stage = ModelStage(tmp_path / "missing.png", view_factory=broken)
    assert stage.load() is False and not stage.live
    assert "could not start" in stage.status.text() and not stage.load_button.isHidden()
    stage.deleteLater()
