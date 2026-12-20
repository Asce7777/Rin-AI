"""Verify the real NativeService -> desktop tick -> WebGL path off screen.

Uses a private, ephemeral loopback port. No AI providers, audio devices,
personal .env, or desktop screenshots. Only Rin's own canvas is captured.
"""
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import base64
import json
import os
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['PYTHON_DOTENV_DISABLED']='1'
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from avatar.settings import Settings
from avatar.native import NativeService
from avatar.presentation import Presentation
from avatar.transport import HostTransport,AvatarClient
from avatar.renderer3d import View
from avatar.model import current_model
SPEC,MODEL=current_model()

OUT=ROOT/'.test_runs/rin-desktop';OUT.mkdir(parents=True,exist_ok=True)
REVIEW=ROOT/'assets/rin/blender/production-v4/review';REVIEW.mkdir(parents=True,exist_ok=True)
app=QApplication([]);app.setQuitOnLastWindowClosed(False)
settings=Settings(enabled=True,renderer='native3d',port=0,directory=OUT/'auth')
service=NativeService(settings);presentation=Presentation(440);stop=threading.Event()
transport=HostTransport(settings,service,presentation,stop);transport.start()
client=AvatarClient(replace(settings,port=transport.socket.getsockname()[1]))
view=View(settings=settings,presentation=presentation,service=service,stop=stop,offscreen=True)
worker=ThreadPoolExecutor(max_workers=1)
report={'errors':[],'controls':[],'samples':{},'captures':[]}
state={'done':False,'started':time.monotonic(),'exit':1}

def finish(error=None):
    if state['done']:return
    state['done']=True
    if error:report['errors'].append(str(error))
    report['errors']+=getattr(view.page(),'js_errors',[])
    report['seconds']=round(time.monotonic()-state['started'],2)
    report['ok']=not report['errors'] and all(report.get(k,False) for k in ['connected_to_revised_model','speaking_label_silent','audio_moves_visible_mouth','cancel_closes_mouth','transparent_body_mask','hide_show_works','resized'])
    state['exit']=0 if report['ok'] else 1
    (ROOT/'docs/rin-v4-desktop-check.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report),flush=True)
    client.disconnect();transport.close();service.stop();worker.shutdown(wait=False,cancel_futures=True)
    view.tray.hide();view.touch.shutdown()
    if view.scene_events:view.scene_events.close()
    view.close();QTimer.singleShot(100,app.quit)

def control(action,callback,**kwargs):
    future=worker.submit(client.request,action,**kwargs)
    def poll():
        if state['done']:return
        if not future.done():QTimer.singleShot(30,poll);return
        try:
            result=future.result();report['controls'].append({'action':action,'ok':True});callback(result)
        except Exception as error:finish(error)
    QTimer.singleShot(30,poll)

def inspect(name,callback,capture=False):
    def got(raw):
        try:
            info=json.loads(raw or '{}')
            if not info.get('finite'):raise ValueError('Invalid skin/contact: '+name)
            report['samples'][name]={k:info[k] for k in ['action','phase','face','contact','renderStats']}
            if capture:
                def saved(encoded):
                    path=REVIEW/('desktop-'+name+'.png');path.write_bytes(base64.b64decode(encoded));report['captures'].append(str(path.relative_to(ROOT)));callback(info)
                view.page().runJavaScript('window.rin.capture()',saved)
            else:callback(info)
        except Exception as error:finish(error)
    view.page().runJavaScript('JSON.stringify(window.rin.diagnostics())',got)

def start():
    status=service.status()
    report['connected_to_revised_model']=status['connected'] and status.get('model_asset')==SPEC['url']
    report['transparent_body_mask']=view.touch.have_mask
    if not report['connected_to_revised_model']:finish('Wrong model connected');return
    control('roam',lambda _:control('resize',resized,height=560),enabled=False)

def resized(_):
    def checked():
        report['resized']=view.height()==560
        control('animate',lambda _:QTimer.singleShot(1100,wave),name='wave',duration=3)
    QTimer.singleShot(200,checked)

def wave():
    inspect('wave',lambda _:control('move',lambda _:QTimer.singleShot(600,running),position='bottom-left',speed=450),True)

def running():
    def checked(info):
        report['fast_move_uses_running']=info['action']=='run'
        if not report['fast_move_uses_running']:finish('Fast move did not select running');return
        control('animate',lambda _:QTimer.singleShot(1000,sit),name='sit',duration=4)
    inspect('run',checked,True)

def sit():
    inspect('sit',lambda _:control('animate',lambda _:QTimer.singleShot(1200,lie),name='lie',duration=4),True)

def lie():
    inspect('lie',lambda _:control('animate',lambda _:QTimer.singleShot(900,speech),name='idle',duration=6),True)

def speech():
    client.set_phase('speaking')
    def checked(info):
        report['speaking_label_silent']=info['face']['mouthOpen']<.001
        now=time.monotonic();client.audio([[now+.01+i*.025,.8,.6] for i in range(20)])
        QTimer.singleShot(180,lambda:inspect('speech',spoken,True))
    QTimer.singleShot(200,lambda:inspect('phase-only',checked))

def spoken(info):
    report['audio_moves_visible_mouth']=info['face']['mouthOpen']>.5
    client.cancel_audio()
    QTimer.singleShot(350,lambda:inspect('cancelled',cancelled,True))

def cancelled(info):
    report['cancel_closes_mouth']=info['face']['mouthOpen']<.01
    client.set_phase('idle')
    control('expression',lambda _:control('gesture',lambda _:control('hide',hidden),name='nod'),name='amused',duration=4)

def hidden(_):
    def checked():
        report['hidden']=not view.isVisible()
        control('show',lambda _:QTimer.singleShot(800,shown))
    QTimer.singleShot(200,checked)

def shown():
    report['hide_show_works']=report['hidden'] and view.isVisible()
    report['transparent_body_mask']=view.touch.have_mask
    report['desktop']={k:v for k,v in presentation.status().items() if k in {'renderer','render_fps','triangles','receiving','error','hit_mask_ready','animation','grounded'}}
    inspect('resumed',lambda _:finish(),True)

def poll():
    if state['done']:return
    if view.ready:QTimer.singleShot(2300,start)
    elif getattr(view.page(),'js_errors',[]):finish('Desktop page failed')
    else:QTimer.singleShot(200,poll)

view.page().renderProcessTerminated.connect(lambda status,code:finish(f'Renderer terminated {code}'))
QTimer.singleShot(200,poll);QTimer.singleShot(90000,lambda:finish('Timed out'))
app.exec()
raise SystemExit(state['exit'])
