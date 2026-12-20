"""Render the actual desktop page and exercise its real loopback motion path.

No microphone, TTS provider, chat model, desktop screenshot or personal .env.
Captures contain only Rin's own WebGL canvas. Requires working Qt WebEngine GPU.
"""
from pathlib import Path
import base64
import hashlib
import json
import os
import sys
import threading
import time
from dataclasses import replace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ['PYTHON_DOTENV_DISABLED']='1'
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from avatar.renderer3d import View
from avatar.settings import Settings
from avatar.native import NativeService
from avatar.presentation import Presentation
from avatar.transport import HostTransport,AvatarClient
from avatar.behavior import ANIMATIONS
from avatar.model import current_model
SPEC,MODEL=current_model()

OUT=ROOT/'.test_runs/rin-native';OUT.mkdir(parents=True,exist_ok=True)
REVIEW=MODEL.parent/'review';REVIEW.mkdir(parents=True,exist_ok=True)
REVISION=SPEC['id'].rsplit('-',1)[-1]
report={'errors':[],'poses':[],'faces':[],'pipeline':{},'captures':[]}
app=QApplication([]);app.setQuitOnLastWindowClosed(False)
settings=Settings(enabled=True,renderer='native3d',port=0,directory=OUT/'auth')
service=NativeService(settings);presentation=Presentation(440);stop=threading.Event()
transport=HostTransport(settings,service,presentation,stop);transport.start()
client=AvatarClient(replace(settings,port=transport.socket.getsockname()[1]))
view=View(workshop=True,service=None,offscreen=True)
original_console=view.page().javaScriptConsoleMessage
def console(level,message,line,source):
    if 'ErrorMessageLevel' in str(level):report['errors'].append(message[:1000])
    original_console(level,message,line,source)
view.page().javaScriptConsoleMessage=console
state={'done':False,'index':0,'started':time.monotonic(),'exit':1}
cases=[('pose-'+name,{'action':name,'elapsed':1.2,'motion':{'EyeOpenLeft':.92,'EyeOpenRight':.92}},False) for name in sorted(ANIMATIONS|{'reach'})]
cases += [(name,{'action':'idle','elapsed':1.2,'expression':mood,'motion':{'EyeOpenLeft':eyes,'EyeOpenRight':eyes,'MouthOpen':mouth},'gaze':[gaze,0]},True)
          for name,mood,eyes,mouth,gaze in [('face-neutral','neutral',.92,0,0),('face-blink','neutral',.015,0,0),('face-speaking','neutral',.92,.65,0),('face-gaze-left','neutral',.92,0,-1),('face-gaze-right','neutral',.92,0,1),('face-amused','amused',.92,0,0),('face-concerned','concerned',.92,0,0),('face-sleepy','sleepy',.92,0,0),('face-surprised','surprised',.92,0,0)]]
capture_names={'pose-idle','pose-wave','pose-walk','pose-run','pose-sit','pose-lie','pose-floor_sit','pose-stretch','pose-held','face-neutral','face-blink','face-speaking','face-gaze-left','face-gaze-right','face-amused','face-concerned','face-sleepy','face-surprised'}
def finish(error=None):
    if state['done']:return
    state['done']=True
    if error:report['errors'].append(str(error))
    report['errors'].extend(getattr(view.page(),'js_errors',[]))
    # Check rendered pixels as well as controller values: a shader that never
    # uses its uniforms can otherwise appear to pass every numeric test.
    if len(report['faces'])>=9:
        import numpy as np
        from PIL import Image
        neutral=np.asarray(Image.open(REVIEW/'face-neutral.png').convert('RGB')).astype(int)
        report['visible_face_changes']={}
        for name,region in [('face-blink',(.34,.57,.67,.66)),('face-speaking',(.43,.70,.56,.77)),('face-gaze-left',(.34,.57,.67,.66)),('face-amused',(.43,.70,.56,.77))]:
            other=np.asarray(Image.open(REVIEW/(name+'.png')).convert('RGB')).astype(int)
            h,w=neutral.shape[:2];x0,y0,x1,y1=region
            changed=np.max(np.abs(other-neutral),axis=2)[int(y0*h):int(y1*h),int(x0*w):int(x1*w)]>8
            count=int(changed.sum());report['visible_face_changes'][name]=count
            if count<100:report['errors'].append('Facial shader did not visibly change '+name)
    report['seconds']=round(time.monotonic()-state['started'],2)
    report['ok']=not report['errors'] and len(report['poses'])>=29 and len(report['faces'])>=9 and report['pipeline'].get('cancel_closes_mouth',False)
    state['exit']=0 if report['ok'] else 1
    (ROOT/f'docs/rin-{REVISION}-integration-check.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in {'poses','faces'}}),flush=True)
    client.disconnect();transport.close();service.stop();view.close();QTimer.singleShot(100,app.quit)
def inspect(callback):
    view.page().runJavaScript('JSON.stringify(window.rin.diagnostics())',lambda raw:callback(json.loads(raw or '{}')))
def cases_next():
    if state['done']:return
    if state['index']==len(cases):
        view.page().runJavaScript('window.rin.export()')
        def exported():
            source=MODEL
            destination=ROOT/'assets/rin/models/rin-native-export.glb'
            report['source_export_byte_identical']=destination.is_file() and hashlib.sha256(destination.read_bytes()).digest()==hashlib.sha256(source.read_bytes()).digest()
            if not report['source_export_byte_identical']:report['errors'].append('Workshop source export differs from master')
            pipeline()
        QTimer.singleShot(600,exported)
        return
    name,frame,portrait=cases[state['index']]
    frame={'expression':'neutral',**frame}
    js="document.querySelector('#framing').value="+json.dumps('face' if portrait else 'body')+";document.querySelector('#framing').dispatchEvent(new Event('change'));window.rin.preview("+json.dumps(frame)+")"
    view.page().runJavaScript(js)
    def after():
        def got(info):
            if not info.get('finite'):finish('Nonfinite skin '+name);return
            if info.get('triangles')!=SPEC['triangles']:finish('Unexpected runtime geometry '+name);return
            data={k:info[k] for k in ['action','elapsed','face','finite','contact','joints']};data['name']=name
            report['faces' if portrait else 'poses'].append(data)
            def advance(encoded=None):
                if encoded:
                    path=REVIEW/(name+'.png');path.write_bytes(base64.b64decode(encoded));report['captures'].append(str(path.relative_to(ROOT)))
                print('RIN_NATIVE_CASE',name,info['contact'],flush=True)
                state['index']+=1;QTimer.singleShot(10,cases_next)
            if name in capture_names:view.page().runJavaScript("window.rin.capture('#252932')",advance)
            else:advance()
        inspect(got)
    QTimer.singleShot(450,after)
def pipeline():
    # These envelopes use exactly the authenticated transport and Motion used
    # by audio/playback.py. They contain no real audio and make no API calls.
    client.set_phase('speaking')
    def send_sample(label,next_step):
        sample=service.motion.sample()
        view.page().runJavaScript('window.rin.preview('+json.dumps({'action':'idle','elapsed':1.2,'motion':sample,'phase':'speaking'})+')')
        def got(info):
            report['pipeline'][label]={'motion_mouth':sample.get('MouthOpen',0),'rendered_mouth':info['face']['mouthOpen']}
            next_step()
        QTimer.singleShot(450,lambda:inspect(got))
    def audio():
        now=time.monotonic();client.audio([[now+.01+i*.03,.72,.6] for i in range(20)])
        QTimer.singleShot(150,lambda:send_sample('audio',cancel))
    def cancel():
        client.cancel_audio()
        def finish_cancel():
            report['pipeline']['cancel_closes_mouth']=report['pipeline']['cancel']['motion_mouth']==0 and report['pipeline']['cancel']['rendered_mouth']<.001
            report['pipeline']['speaking_label_is_silent']=report['pipeline']['phase_only']['rendered_mouth']<.001
            report['pipeline']['audio_drives_mouth']=report['pipeline']['audio']['rendered_mouth']>.4
            if not all(report['pipeline'][k] for k in ['cancel_closes_mouth','speaking_label_is_silent','audio_drives_mouth']):report['errors'].append('Audio/mouth integration failed')
            finish()
        QTimer.singleShot(100,lambda:send_sample('cancel',finish_cancel))
    QTimer.singleShot(100,lambda:send_sample('phase_only',audio))
def poll():
    if state['done']:return
    if view.ready:
        inspect(lambda info:(report.update(model={k:v for k,v in info.items() if k not in {'vertices','joints','face'}}),cases_next()))
    elif getattr(view.page(),'js_errors',[]):finish('JavaScript failed to initialize')
    else:QTimer.singleShot(200,poll)
view.page().renderProcessTerminated.connect(lambda status,code:finish(f'Renderer terminated {code}'))
QTimer.singleShot(200,poll);QTimer.singleShot(180000,lambda:finish('Timed out loading/running Rin'))
app.exec()
raise SystemExit(state['exit'])
