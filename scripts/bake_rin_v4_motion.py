"""Capture the actual full-body app rig for portable Blender/glTF actions."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from avatar.renderer3d import View
app=QApplication([]);app.setQuitOnLastWindowClosed(False);view=View(workshop=True,offscreen=True);state={'done':False,'exit':1}
def finish(raw=None,error=None):
    if state['done']:return
    state['done']=True
    if raw:
        data=json.loads(raw);assert len(data)==4
        path=ROOT/'assets/rin/blender/production-v4/runtime-motion.json';path.write_text(json.dumps(data,separators=(',',':'))+'\n')
        print(json.dumps({'baked':[(a['name'],len(a['frames'])) for a in data],'bytes':path.stat().st_size}),flush=True);state['exit']=0
    else:print('BAKE_FAILED',error,flush=True)
    view.close();QTimer.singleShot(100,app.quit)
def poll():
    if state['done']:return
    if view.ready:view.page().runJavaScript('JSON.stringify(window.rin.bakeReview())',finish)
    elif getattr(view.page(),'js_errors',[]):finish(error='Renderer failed')
    else:QTimer.singleShot(150,poll)
QTimer.singleShot(200,poll);QTimer.singleShot(60000,lambda:finish(error='Timed out'));app.exec();raise SystemExit(state['exit'])
