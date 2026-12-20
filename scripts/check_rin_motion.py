"""Compare actual motion and GPU buffer sizes of the runtime and v2 master."""
from pathlib import Path
import json,math,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from avatar.renderer3d import View
app=QApplication([]);app.setQuitOnLastWindowClosed(False)
report={'errors':[],'models':{}};state={'quality':'master','done':False,'exit':1}
view=None
AUDIT=r'''JSON.stringify((()=>{
  const samples=[],checks=[];let i=0;
  for(;i<360;i++){
    const d=window.rin.advanceReview({action:'walk',elapsed:i/60,position:[i*3,900],velocity:[180,0],bodyHeight:440,facing:1,motion:{EyeOpenLeft:.92,EyeOpenRight:.92}},1/60);
    if(i>90)samples.push({phase:d.gaitPhase,x:i*3,joints:d.joints,contact:d.contact,finite:d.finite});
  }
  let elapsed=0;
  for(const action of ['idle','sit','sit_wave','lie','idle','held','fall','land','sit']){
    for(let f=0;f<60;f++){
      const d=window.rin.advanceReview({action,elapsed:f/60,position:[1080,900],velocity:[0,0],bodyHeight:440,landingPose:'sit',facing:1,motion:{EyeOpenLeft:.92,EyeOpenRight:.92}},1/60);
      checks.push({action,frame:f,joints:d.joints,finite:d.finite,contact:d.contact});
    }
  }
  return {samples,checks,info:window.rin.diagnostics()};
})())'''
def finish(error=None):
    if state['done']:return
    state['done']=True
    if error:report['errors'].append(str(error))
    report['ok']=not report['errors'] and len(report['models'])==2
    state['exit']=0 if report['ok'] else 1
    (ROOT/'docs/rin-v3-motion-check.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    if view:view.close()
    QTimer.singleShot(100,app.quit)
def evaluate(raw):
    try:
        result=json.loads(raw);samples=result['samples'];slips=[];contacts=[]
        for prev,cur in zip(samples,samples[1:]):
            contacts.append(cur['contact'][1])
            for offset,j in [(.5,12),(0,15)]:
                a=(prev['phase']+offset)%1;b=(cur['phase']+offset)%1
                if .08<a<b<.52:
                    vx=(cur['joints'][j]-prev['joints'][j])*440/4.1+cur['x']-prev['x']
                    slips.append(vx*60)
        if not all(x['finite'] for x in samples+result['checks']):report['errors'].append('Nonfinite motion '+state['quality'])
        steps=[]
        for prev,cur in zip(result['checks'],result['checks'][1:]):
            steps.append(max(math.dist(prev['joints'][j:j+3],cur['joints'][j:j+3]) for j in range(0,18,3)))
        info=result['info'];report['models'][state['quality']]={'triangles':info['triangles'],'estimatedTextureMiB':info['estimatedTextureMiB'],'geometryMiB':info['geometryMiB'],'stance_ankle_drift_rms_px_per_second':math.sqrt(sum(v*v for v in slips)/len(slips)),'stance_samples':len(slips),'support_range_m':max(contacts)-min(contacts),'largest_joint_step_m':max(steps),'all_finite':True,'pose_samples':len(result['checks'])+len(samples)}
        report['errors']+=getattr(view.page(),'js_errors',[])
        view.close()
        if state['quality']=='master':state['quality']='runtime';QTimer.singleShot(250,start)
        else:
            old=report['models']['master'];new=report['models']['runtime']
            report['stance_drift_reduction_percent']=100*(1-new['stance_ankle_drift_rms_px_per_second']/old['stance_ankle_drift_rms_px_per_second'])
            if new['stance_ankle_drift_rms_px_per_second']>old['stance_ankle_drift_rms_px_per_second']:report['errors'].append('New foot IK did not improve stance drift')
            finish()
    except Exception as error:finish(error)
def poll():
    if state['done']:return
    if view.ready:view.page().runJavaScript(AUDIT,evaluate)
    elif getattr(view.page(),'js_errors',[]):finish('Renderer failed')
    else:QTimer.singleShot(150,poll)
def start():
    global view
    view=View(workshop=True,offscreen=True,preview_quality=state['quality']);QTimer.singleShot(200,poll)
start();QTimer.singleShot(90000,lambda:finish('Timed out'));app.exec()
raise SystemExit(state['exit'])
