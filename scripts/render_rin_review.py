"""Repeatable hidden captures of Rin's actual renderer, plus optional GLB export.

Run with the project's Python environment. Captures use the same materials,
geometry, lights and animation code as the desktop avatar. No desktop capture.
"""
from __future__ import annotations
import argparse
import base64
import json
from pathlib import Path
import struct
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from PySide6.QtCore import Qt,QTimer,Slot
from PySide6.QtWidgets import QApplication
from PySide6.QtWebEngineCore import QWebEnginePage
from avatar import renderer3d

PRESETS=[
    ('face-front','face',0,'idle','neutral'),
    ('face-three-quarter','face',30,'idle','neutral'),
    ('face-profile','face',90,'idle','neutral'),
    ('face-back','face',180,'idle','neutral'),
    ('body-front','body',0,'idle','neutral'),
    ('body-three-quarter','body',30,'idle','neutral'),
    ('body-back','body',180,'idle','neutral'),
    ('face-amused','face',10,'idle','amused'),
    ('face-concerned','face',10,'idle','concerned'),
    ('face-surprised','face',10,'idle','surprised'),
    ('face-sleepy','face',10,'idle','sleepy'),
    ('body-sit','body',30,'sit','neutral'),
    ('body-lie','body',20,'lie','sleepy'),
    ('body-wave','body',15,'wave','amused'),
]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--export',action='store_true')
    parser.add_argument('--background',default=None,help='Optional CSS capture background; transparent by default')
    parser.add_argument('--only',nargs='+',help='Capture only these preset names')
    parser.add_argument('--timeout',type=float,default=180)
    args=parser.parse_args()
    presets=[p for p in PRESETS if not args.only or p[0] in args.only]
    if not presets:parser.error('No matching capture presets')
    args.output.mkdir(parents=True,exist_ok=True)
    report={'captures':[],'errors':[],'export':None,'metrics':[]}
    started=time.monotonic();state={'index':0,'finished':False,'exit':1}
    model=ROOT/'assets/rin/models/rin-technician.glb'
    old_mtime=model.stat().st_mtime_ns if model.exists() else None
    class ReviewPage(renderer3d.Page):
        def javaScriptConsoleMessage(self,level,message,line,source):
            if level==QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel:
                report['errors'].append({'kind':'javascript','message':message,'source':source,'line':line})
            super().javaScriptConsoleMessage(level,message,line,source)
    class ReviewBridge(renderer3d.Bridge):
        @Slot(str)
        def metrics(self,value):
            try:report['metrics'].append(json.loads(value))
            except ValueError:pass
            super().metrics(value)
    renderer3d.Bridge=ReviewBridge
    renderer3d.Page=ReviewPage
    class HiddenView(renderer3d.View):
        def show(self):
            self.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen,True)
            super().show()
    app=QApplication.instance() or QApplication([]);app.setQuitOnLastWindowClosed(False)
    view=HiddenView(workshop=True)
    def finish(error=None):
        if state['finished']:return
        state['finished']=True
        if error:report['errors'].append({'kind':'review','message':str(error)})
        report['elapsed_seconds']=round(time.monotonic()-started,2)
        report['renderer_failures']=view.renderer_failures
        report['ok']=not report['errors'] and not view.renderer_failures and len(report['captures'])==len(presets) and (not args.export or report['export'] is not None)
        state['exit']=0 if report['ok'] else 1
        destination=args.output/'review.json';destination.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({'ok':report['ok'],'captures':len(report['captures']),'errors':len(report['errors']),'report':str(destination)}),flush=True)
        view.close();QTimer.singleShot(50,app.quit)
    def validate_export(result):
        try:
            if not model.exists() or model.stat().st_mtime_ns==old_mtime:raise RuntimeError('Export did not update model file')
            data=model.read_bytes();magic,version,size=struct.unpack_from('<4sII',data)
            if magic!=b'glTF' or version!=2 or size!=len(data):raise RuntimeError('Invalid GLB header')
            count,kind=struct.unpack_from('<II',data,12)
            if kind!=0x4e4f534a:raise RuntimeError('Missing GLB JSON')
            gltf=json.loads(data[20:20+count])
            if result.get('bytes')!=len(data):raise RuntimeError('GLB byte count differs from renderer')
            from avatar.behavior import ANIMATIONS
            if {a['name'] for a in gltf['animations']}!=ANIMATIONS:raise RuntimeError('Animation set changed')
            if len(gltf.get('skins',[]))!=8:raise RuntimeError('Expected eight weighted skins')
            report['export']={'path':str(model),'bytes':len(data),'meshes':len(gltf['meshes']),'nodes':len(gltf['nodes']),'skins':len(gltf['skins']),'animations':[a['name'] for a in gltf['animations']],'validation':'GLB container and rig contract; run Khronos validator separately'}
            finish()
        except Exception as exc:finish(exc)
    def poll_export():
        if state['finished']:return
        def received(raw):
            try:
                result=json.loads(raw or 'null')
                if result is None:QTimer.singleShot(250,poll_export)
                elif 'error' in result:finish(result['error'])
                else:QTimer.singleShot(500,lambda:validate_export(result))
            except Exception as exc:finish(exc)
        view.page().runJavaScript('JSON.stringify(window.__rinReviewExport??null)',received)
    def next_view():
        if state['finished']:return
        if state['index']==len(presets):
            if args.export:
                view.page().runJavaScript('window.__rinReviewExport=null;window.rin.export().then(r=>window.__rinReviewExport=r,e=>window.__rinReviewExport={error:String(e)});')
                QTimer.singleShot(250,poll_export)
            else:finish()
            return
        name,framing,angle,action,mood=presets[state['index']]
        pose={'action':action,'elapsed':1.2,'expression':mood,'motion':{'EyeOpenLeft':1,'EyeOpenRight':1}}
        script="const f=document.querySelector('#framing');f.value="+json.dumps(framing)+";f.dispatchEvent(new Event('change'));document.querySelector('#angle').value="+str(angle)+";window.rin.preview("+json.dumps(pose)+");"
        def captured(encoded):
            try:
                if not encoded:raise RuntimeError('Empty capture: '+name)
                content=base64.b64decode(encoded,validate=True)
                if content[:8]!=b'\x89PNG\r\n\x1a\n':raise RuntimeError('Invalid PNG: '+name)
                width,height=struct.unpack_from('>II',content,16)
                destination=args.output/(name+'.png');destination.write_bytes(content)
                report['captures'].append({'name':name,'path':str(destination),'width':width,'height':height,'bytes':len(content),'angle':angle,'action':action,'expression':mood})
                print('[review] '+name,flush=True);state['index']+=1;QTimer.singleShot(0,next_view)
            except Exception as exc:finish(exc)
        view.page().runJavaScript("(()=>{"+script+"})()")
        QTimer.singleShot(650,lambda:view.page().runJavaScript('window.rin.capture('+json.dumps(args.background)+')',captured) if not state['finished'] else None)
    def ready():
        if state['finished']:return
        if view.ready:QTimer.singleShot(350,next_view)
        else:QTimer.singleShot(100,ready)
    QTimer.singleShot(100,ready);QTimer.singleShot(round(args.timeout*1000),lambda:finish('Review timed out'))
    app.exec();return state['exit']

if __name__=='__main__':raise SystemExit(main())
