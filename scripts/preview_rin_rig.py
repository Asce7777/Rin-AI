"""Local-only Rin animation viewer; --capture verifies GLB playback off screen."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import argparse
import base64
import json
import math
import hashlib
import threading
import webbrowser

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'assets/rin/blender'
VENDOR=ROOT/'assets/rin/web/vendor'
ROUTES={'/':OUT/'preview.html','/preview.html':OUT/'preview.html',
        '/model.glb':OUT/'rin-body-rig-v1.glb'}
for name in ['build/three.module.js','build/three.core.js','examples/jsm/loaders/GLTFLoader.js','examples/jsm/utils/BufferGeometryUtils.js','examples/jsm/utils/SkeletonUtils.js']:
    ROUTES['/vendor/'+name]=VENDOR/name

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path=ROUTES.get(self.path.split('?')[0])
        if path is None or not path.is_file(): self.send_error(404);return
        self.send_response(200)
        self.send_header('Content-Type','text/javascript' if path.suffix=='.js' else 'text/html; charset=utf-8' if path.suffix=='.html' else 'model/gltf-binary')
        self.send_header('Content-Length',str(path.stat().st_size))
        self.send_header('Cache-Control','no-cache')
        self.end_headers()
        with path.open('rb') as stream:
            while data:=stream.read(1024*1024): self.wfile.write(data)
    def log_message(self,*args): pass

def capture(server,url,model):
    from PySide6.QtCore import Qt,QUrl,QTimer
    from PySide6.QtWidgets import QApplication
    from PySide6.QtWebEngineWidgets import QWebEngineView
    from PySide6.QtWebEngineCore import QWebEnginePage,QWebEngineProfile
    app=QApplication([]);app.setQuitOnLastWindowClosed(False)
    report={'errors':[],'captures':[],'model':str(model.relative_to(ROOT)),'model_sha256':hashlib.sha256(model.read_bytes()).hexdigest()};state={'done':False,'index':0,'exit':1}
    presets=[('Idle',0,False),('Wave',1.5,False),('LookAround',1.5,True),('WalkInPlace',.25,False),('Rest',0,True)]
    review=model.parent/'review';review.mkdir(parents=True,exist_ok=True)
    report_name='rin-face-v2-playback-check.json' if model.stem=='rin-face-v2' else 'rin-blender-playback-check.json'
    class Page(QWebEnginePage):
        def javaScriptConsoleMessage(self,level,message,line,source):
            if level==QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel:report['errors'].append(message)
            print('RIN_VIEWER',message[:250],flush=True)
    view=QWebEngineView();view.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen,True)
    profile=QWebEngineProfile(app);page=Page(profile,view);view.setPage(page);view.resize(1000,1100);view.show()
    def finish(error=None):
        if state['done']:return
        state['done']=True
        if error:report['errors'].append(str(error))
        samples=[c.pop('sample') for c in report['captures']]
        if samples:
            report['finite_skin_samples']=all(math.isfinite(v) for sample in samples for v in sample)
            report['maximum_wave_sample_displacement_m']=max(math.dist(samples[0][i:i+3],samples[1][i:i+3]) for i in range(0,len(samples[0]),3)) if len(samples)>1 else 0
        if len(samples)==len(presets):report['idle_to_unanimated_rest_max_sample_difference_m']=max(math.dist(samples[0][i:i+3],samples[-1][i:i+3]) for i in range(0,len(samples[0]),3))
        report['ok']=not report['errors'] and len(samples)==len(presets) and report.get('finite_skin_samples') and report.get('maximum_wave_sample_displacement_m',0)>.1 and report.get('idle_to_unanimated_rest_max_sample_difference_m',1)<1e-5
        state['exit']=0 if report['ok'] else 1
        (ROOT/'docs'/report_name).write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True);view.close();server.shutdown();QTimer.singleShot(100,app.quit)
    def next_capture():
        if state['done']:return
        if state['index']==len(presets):finish();return
        name,t,face=presets[state['index']]
        def captured(raw):
            try:
                result=json.loads(raw)
                dest=review/('web-'+name.lower()+'.png')
                dest.write_bytes(base64.b64decode(result.pop('image')))
                report['captures'].append({**result,'path':str(dest.relative_to(ROOT))})
                state['index']+=1;QTimer.singleShot(100,next_capture)
            except Exception as error:finish(error)
        page.runJavaScript('window.rinPreview.capture('+json.dumps(name)+','+str(t)+','+str(face).lower()+')',captured)
    def ready(raw):
        if state['done']:return
        try:
            result=json.loads(raw or '{}')
            if result.get('error'):finish(result['error'])
            elif result.get('ready'):report['info']=result['info'];QTimer.singleShot(300,next_capture)
            else:QTimer.singleShot(150,poll)
        except Exception as error:finish(error)
    def poll():
        if not state['done']:page.runJavaScript('JSON.stringify({ready:window.rinPreview?.ready,error:window.rinPreview?.error,info:window.rinPreview?.info})',ready)
    page.renderProcessTerminated.connect(lambda status,code:finish(f'Renderer exited: {status} {code}'))
    view.setUrl(QUrl(url));QTimer.singleShot(200,poll);QTimer.singleShot(120000,lambda:finish('Timed out'))
    app.exec()
    return state['exit']

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',action='store_true')
    parser.add_argument('--no-browser',action='store_true')
    parser.add_argument('--model',type=Path,help='GLB inside this project; defaults to the newest completed revision')
    args=parser.parse_args()
    revised=OUT/'face-v2/rin-face-v2.glb'
    model=(args.model or (revised if revised.is_file() else OUT/'rin-body-rig-v1.glb')).resolve()
    if not model.is_relative_to(ROOT) or model.suffix.lower()!='.glb' or not model.is_file():
        parser.error('Choose an existing GLB inside the project')
    ROUTES['/model.glb']=model
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    url=f'http://127.0.0.1:{server.server_port}/'
    print('Rin preview:',url,flush=True)
    if args.capture:
        threading.Thread(target=server.serve_forever,daemon=True).start()
        return capture(server,url,model)
    if not args.no_browser:webbrowser.open(url)
    print('Keep this window open. Press Ctrl+C to stop.',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
    return 0

if __name__=='__main__':raise SystemExit(main())
