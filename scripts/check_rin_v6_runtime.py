r"""Render the selected v6 model off-screen and check poses, the companion and motion quality.

  .venv\Scripts\python.exe scripts\check_rin_v6_runtime.py

A hidden renderer is started on its own; Rin's desktop host and the microphone are not
touched. Writes docs/rin-v6-runtime-check.json and captures under
assets/rin/blender/production-v6/review/runtime/.

Motion quality is measured, not asserted by eye: the same sequence of actions is played
through the old cross-fade and the new inertial transitions, and the peak angular
acceleration of her hips, chest, head and upper arms around each change of action is
compared. A hard cut in velocity shows up as a spike there.
"""
from pathlib import Path
import base64
import hashlib
import json
import math
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from avatar.renderer3d import View
from avatar.behavior import ANIMATIONS
from avatar.model import current_model

SPEC, MODEL = current_model()
MODEL_SHA256 = hashlib.sha256(MODEL.read_bytes()).hexdigest()
if SPEC["id"] != "rin-articulated-v6" or MODEL_SHA256 != SPEC["sha256"]:
    raise RuntimeError("Select the current verified v6 build before running this check")

OUT = ROOT / "assets/rin/blender/production-v6/review/runtime"
OUT.mkdir(parents=True, exist_ok=True)
SECONDARY = {"HairSwayL", "HairSwayR", "HairSwayBack", "JacketHemL", "JacketHemR", "JacketHemBack",
             "JacketCollarL", "JacketCollarR"}
CAPTURED = {"idle", "wave", "run", "walk", "sit", "lie", "stretch", "held", "sleep"}
app = QApplication([])
app.setQuitOnLastWindowClosed(False)
view = View(workshop=True, offscreen=True)
report = {"model_id": SPEC["id"], "model_sha256": MODEL_SHA256, "asset": str(MODEL.relative_to(ROOT)),
          "errors": [], "poses": [], "captures": [], "motion": None}
state = {"index": 0, "done": False, "exit": 1, "start": time.monotonic()}
cases = sorted(ANIMATIONS | {"reach"})

MOTION_SCRIPT = r"""(()=>{
  const dt=1/60,base={bodyHeight:440,motion:{EyeOpenLeft:.92,EyeOpenRight:.92}};
  const sequence=[['idle',45],['walk',96],['wave',54],['idle',48],['sit',60],['idle',60],['hop',51],['idle',45],['run',60],['idle',60]];
  function play(legacy){
    const frames=[],changes=[];
    window.rin.advanceReview({...base,action:'idle',elapsed:0,snapPose:true},dt);
    let x=0;
    for(const[action,count]of sequence){
      changes.push({action,frame:frames.length});
      for(let i=0;i<count;i++){
        const speed=action==='walk'?150:action==='run'?330:0;x+=speed*dt;
        const frame={...base,action,elapsed:i*dt,legacyBlend:legacy,facing:1,position:[x,900],velocity:[speed,0],travelling:speed>0};
        const info=window.rin.advanceReview(frame,dt);
        frames.push({q:info.bodyRotations,secondary:info.life.secondary,lift:info.life.lift,finite:info.finite,companion:info.companion});
      }
    }
    return {frames,changes};
  }
  function angular(a,b){ // angular velocity vector (rad/s) taking quaternion a to b
    let w=b[3]*a[3]+b[0]*a[0]+b[1]*a[1]+b[2]*a[2],x=b[0]*a[3]-b[3]*a[0]-b[1]*a[2]+b[2]*a[1],y=b[1]*a[3]-b[3]*a[1]-b[2]*a[0]+b[0]*a[2],z=b[2]*a[3]-b[3]*a[2]-b[0]*a[1]+b[1]*a[0];
    if(w<0){w=-w;x=-x;y=-y;z=-z;}
    const s=Math.hypot(x,y,z);if(s<1e-9)return[0,0,0];const angle=2*Math.atan2(s,w)/dt;return[x/s*angle,y/s*angle,z/s*angle];
  }
  function measure(run){
    const names=Object.keys(run.frames[0].q),result=[];
    for(const change of run.changes.slice(1)){
      let peak=0;
      for(let i=Math.max(2,change.frame-1);i<Math.min(run.frames.length,change.frame+10);i++)for(const name of names){
        const v1=angular(run.frames[i-2].q[name],run.frames[i-1].q[name]),v2=angular(run.frames[i-1].q[name],run.frames[i].q[name]);
        peak=Math.max(peak,Math.hypot(v2[0]-v1[0],v2[1]-v1[1],v2[2]-v1[2])/dt);
      }
      result.push({into:change.action,peak_angular_acceleration:Math.round(peak*10)/10});
    }
    return result;
  }
  const legacy=play(true),inertial=play(false);
  const sway={};
  for(const frame of inertial.frames)for(const s of frame.secondary){const m=sway[s.name]||(sway[s.name]={x:0,z:0});m.x=Math.max(m.x,Math.abs(s.x));m.z=Math.max(m.z,Math.abs(s.z));}
  const last=inertial.frames[inertial.frames.length-1];
  return JSON.stringify({sequence:sequence.map(s=>s[0]),crossfade:measure(legacy),inertial:measure(inertial),
    secondary_peak:sway,lift_peak:Math.max(...inertial.frames.map(f=>Math.abs(f.lift||0))),
    finite:inertial.frames.every(f=>f.finite)&&legacy.frames.every(f=>f.finite),
    companion_moved:inertial.frames.some(f=>f.companion&&Math.abs(f.companion.position[0]-inertial.frames[0].companion.position[0])>.05),
    companion_finite:inertial.frames.every(f=>f.companion&&f.companion.finite),companion:last.companion});
})()"""


def finish(error=None):
    if state["done"]:
        return
    state["done"] = True
    if error:
        report["errors"].append(str(error))
    report["errors"].extend(getattr(view.page(), "js_errors", []))
    report["seconds"] = round(time.monotonic() - state["start"], 2)
    report["ok"] = not report["errors"] and len(report["poses"]) == len(cases) and bool(report["motion"])
    state["exit"] = 0 if report["ok"] else 1
    (ROOT / "docs/rin-v6-runtime-check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("ok", "errors", "motion", "captures", "seconds")}, indent=1), flush=True)
    view.close()
    QTimer.singleShot(100, app.quit)


def next_pose():
    if state["done"]:
        return
    if state["index"] == len(cases):
        finish()
        return
    action = cases[state["index"]]
    phase = "sleeping" if action == "sleep" else "speaking" if action == "wave" else "idle"
    view.page().runJavaScript("window.rin.preview(" + json.dumps(
        {"action": action, "elapsed": 1.2, "expression": "neutral", "phase": phase,
         "motion": {"EyeOpenLeft": .92, "EyeOpenRight": .92, "MouthOpen": .5 if action == "wave" else 0}}) + ")")

    def inspected(raw):
        try:
            info = json.loads(raw)
            twists, companion = info["life"]["twistJoints"], info.get("companion")
            names = {item["name"] for item in info["life"]["secondary"]}
            if info["model"] != SPEC["name"] or not info["finite"] or info["triangles"] != 1269332:
                raise RuntimeError("Invalid v6 skin in " + action)
            if len(twists) != 8 or not all(math.isfinite(j["angle"]) for j in twists):
                raise RuntimeError("Invalid twist driver in " + action)
            if names != SECONDARY:
                raise RuntimeError(f"Secondary joints differ in {action}: {sorted(names ^ SECONDARY)}")
            if not companion or not companion["loaded"] or not companion["finite"]:
                raise RuntimeError("Companion missing or invalid in " + action)
            report["poses"].append({"action": action, "finite": True, "contact": info["contact"],
                                    "companion": [round(v, 3) for v in companion["position"]],
                                    "companion_glow": round(companion["glow"], 2)})

            def advance(encoded=None):
                if encoded:
                    path = OUT / (action + ".png")
                    path.write_bytes(base64.b64decode(encoded))
                    report["captures"].append(str(path.relative_to(ROOT)).replace("\\", "/"))
                state["index"] += 1
                QTimer.singleShot(10, next_pose)
            if action == "idle":
                # Also a transparent still: the Control Center shows it in its model panel.
                def still(encoded):
                    (OUT / "idle-still.png").write_bytes(base64.b64decode(encoded))
                    view.page().runJavaScript("window.rin.capture('#151c26')", advance)
                view.page().runJavaScript("window.rin.capture()", still)
            elif action in CAPTURED:
                view.page().runJavaScript("window.rin.capture('#151c26')", advance)
            else:
                advance()
        except Exception as error:
            finish(error)
    QTimer.singleShot(250, lambda: view.page().runJavaScript("JSON.stringify(window.rin.diagnostics())", inspected))


def motion():
    def measured(raw):
        try:
            result = json.loads(raw)
            report["motion"] = result
            if not result["finite"] or not result["companion_finite"]:
                raise RuntimeError("A pose or the companion was not finite during the motion sequence")
            old = [item["peak_angular_acceleration"] for item in result["crossfade"]]
            new = [item["peak_angular_acceleration"] for item in result["inertial"]]
            result["mean_peak_crossfade"] = round(sum(old) / len(old), 1)
            result["mean_peak_inertial"] = round(sum(new) / len(new), 1)
            if result["mean_peak_inertial"] >= result["mean_peak_crossfade"]:
                raise RuntimeError("Inertial transitions are not smoother than the cross-fade")
            if result["lift_peak"] < 0.01 or result["secondary_peak"]["JacketHemBack"]["x"] < 0.01:
                raise RuntimeError("Cloth does not respond to steps and hops")
            if any(max(v["x"], v["z"]) > 0.6 for v in result["secondary_peak"].values()):
                raise RuntimeError("A cloth or hair spring ran away")
            if not result["companion_moved"]:
                raise RuntimeError("The companion did not follow her")
            next_pose()
        except Exception as error:
            finish(error)
    view.page().runJavaScript(MOTION_SCRIPT, measured)


def ready():
    if state["done"]:
        return
    if view.ready:
        motion()
    elif getattr(view.page(), "js_errors", []):
        finish("Renderer failed to initialize")
    else:
        QTimer.singleShot(150, ready)


view.page().renderProcessTerminated.connect(lambda status, code: finish(f"Renderer terminated: {code}"))
QTimer.singleShot(150, ready)
QTimer.singleShot(120000, lambda: finish("Renderer timed out"))
app.exec()
raise SystemExit(state["exit"])
