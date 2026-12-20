"""Render selected v5 offscreen and check real poses without host credentials."""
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
if SPEC['id'] != 'rin-articulated-v5' or MODEL_SHA256 != SPEC['sha256']:
    raise RuntimeError('Select the current verified v5 build before running this check')

OUT = ROOT/'assets/rin/blender/production-v5/review/runtime'
OUT.mkdir(parents=True, exist_ok=True)
app = QApplication([])
app.setQuitOnLastWindowClosed(False)
view = View(workshop=True, offscreen=True)
report = {'model_id': SPEC['id'], 'model_sha256': MODEL_SHA256,
          'asset': str(MODEL.relative_to(ROOT)),
          'errors': [], 'poses': [], 'captures': [], 'twist_regression': None}
state = {'index': 0, 'done': False, 'exit': 1, 'start': time.monotonic()}
cases = sorted(ANIMATIONS | {'reach'})


def finish(error=None):
    if state['done']:
        return
    state['done'] = True
    if error:
        report['errors'].append(str(error))
    report['errors'].extend(getattr(view.page(), 'js_errors', []))
    report['seconds'] = round(time.monotonic()-state['start'], 2)
    report['ok'] = not report['errors'] and len(report['poses']) == len(cases) and bool(report['twist_regression'])
    state['exit'] = 0 if report['ok'] else 1
    (ROOT/'docs/rin-v5-runtime-check.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)
    view.close()
    QTimer.singleShot(100, app.quit)


def next_pose():
    if state['done']:
        return
    if state['index'] == len(cases):
        finish()
        return
    action = cases[state['index']]
    view.page().runJavaScript('window.rin.preview('+json.dumps({'action': action, 'elapsed': 1.2, 'expression': 'neutral', 'motion': {'EyeOpenLeft': .92, 'EyeOpenRight': .92}})+')')

    def inspected(raw):
        try:
            info = json.loads(raw)
            joints = info['life']['twistJoints']
            if info['model'] != SPEC['name'] or not info['finite'] or info['triangles'] != 1269332 or len(joints) != 8 or not all(math.isfinite(j['angle']) for j in joints):
                raise RuntimeError('Invalid v5 skin or twist driver in '+action)
            report['poses'].append({'action': action, 'finite': info['finite'], 'twists': joints, 'contact': info['contact']})

            def advance(encoded=None):
                if encoded:
                    path = OUT/(action+'.png')
                    path.write_bytes(base64.b64decode(encoded))
                    report['captures'].append(str(path.relative_to(ROOT)))
                state['index'] += 1
                QTimer.singleShot(10, next_pose)
            if action in {'idle', 'wave', 'run', 'walk', 'sit', 'lie', 'stretch', 'held'}:
                view.page().runJavaScript("window.rin.capture('#252932')", advance)
            else:
                advance()
        except Exception as error:
            finish(error)
    QTimer.singleShot(250, lambda: view.page().runJavaScript('JSON.stringify(window.rin.diagnostics())', inspected))


def regression():
    # Exercise the actual JS module with neutral bind frames, signed source
    # quaternions and the swing singularity; these catch Euler-roll and NaN bugs.
    script = r'''(async()=>{
      const T=await import('three'), {createTwistRig}=await import(new URL('./native-twist.js',location.href).href);
      const bones={},bind=new Map(),axis=new T.Vector3(0,1,0);
      for(const side of ['L','R'])for(const name of ['UpperArm','Hand','UpperArmTwist1','UpperArmTwist2','ForearmTwist1','ForearmTwist2']){
        const bone=new T.Bone();bone.name=name+side;bones[bone.name]=bone;bind.set(bone.name,{q:new T.Quaternion()});
      }
      const rig=createTwistRig(bones,bind);
      bones.UpperArmL.quaternion.setFromAxisAngle(axis,.8);bones.HandL.quaternion.setFromAxisAngle(axis,1.2);rig.update();
      const first=rig.diagnostics(),expected={UpperArmTwist1L:-.6,UpperArmTwist2L:-.32,ForearmTwist1L:.6,ForearmTwist2L:1.2};
      if(first.some(x=>Math.abs(x.angle-(expected[x.name]||0))>1e-6))throw Error('twist factors');
      const q=bones.HandL.quaternion;q.set(-q.x,-q.y,-q.z,-q.w);rig.update();
      if(rig.diagnostics().some((x,i)=>Math.abs(x.angle-first[i].angle)>1e-6))throw Error('quaternion sign');
      bones.HandL.quaternion.set(1,0,0,0);rig.update();
      if(rig.diagnostics().some(x=>!Number.isFinite(x.angle)))throw Error('180 degree swing');
      const legacy=createTwistRig({},new Map());legacy.update();if(legacy.diagnostics().length)throw Error('legacy no-op');
      window.__v5twistCheck={ok:true,checks:['8 joint factors','quaternion sign equivalence','180 degree swing singularity','legacy no-op']};
    })().catch(e=>window.__v5twistCheck={error:String(e)});'''
    view.page().runJavaScript(script)

    def poll_regression():
        if state['done']:
            return

        def got(raw):
            result = json.loads(raw or 'null')
            if result is None:
                QTimer.singleShot(100, poll_regression)
            elif result.get('error'):
                finish(result['error'])
            else:
                report['twist_regression'] = result
                next_pose()
        view.page().runJavaScript('JSON.stringify(window.__v5twistCheck??null)', got)
    QTimer.singleShot(100, poll_regression)


def ready():
    if state['done']:
        return
    if view.ready:
        regression()
    elif getattr(view.page(), 'js_errors', []):
        finish('Renderer failed to initialize')
    else:
        QTimer.singleShot(150, ready)


view.page().renderProcessTerminated.connect(lambda status, code: finish(f'Renderer terminated: {code}'))
QTimer.singleShot(150, ready)
QTimer.singleShot(90000, lambda: finish('Renderer timed out'))
app.exec()
raise SystemExit(state['exit'])
