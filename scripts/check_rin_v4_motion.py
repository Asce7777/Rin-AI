"""Exercise complete gaits, transitions, secondary motion and real finger skin."""
from pathlib import Path
import json,math,sys,time,base64
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from avatar.renderer3d import View
OUT=ROOT/'assets/rin/blender/production-v4/review';OUT.mkdir(exist_ok=True)
app=QApplication([]);app.setQuitOnLastWindowClosed(False)
view=View(workshop=True,offscreen=True);state={'done':False,'exit':1};report={'errors':[],'gaits':{}}
AUDIT=r'''JSON.stringify((()=>{
 const result={},dt=1/60;
 for(const [action,speed]of [['idle',0],['walk',180],['run',450]]){
  const samples=[];
  for(let i=0;i<720;i++){
   const d=window.rin.advanceReview({action,elapsed:i*dt,position:action==='idle'?undefined:[i*speed*dt,900],velocity:[speed,0],bodyHeight:440,facing:1,motion:{EyeOpenLeft:.92,EyeOpenRight:.92}},dt);
   if(i>120)samples.push({phase:d.gaitPhase,x:i*speed*dt,joints:d.joints,rotations:d.bodyRotations,contact:d.contact,finite:d.finite,life:d.life,handVertices:d.handVertices});
  }
  result[action]=samples;
 }
 const transitions=[];
 for(const action of ['walk','run','idle','wave','sit','sit_wave','lie','held','fall','land','sit','idle'])for(let i=0;i<90;i++){
  const d=window.rin.advanceReview({action,elapsed:i*dt,position:undefined,velocity:[0,0],bodyHeight:440,landingPose:'sit',facing:1,motion:{EyeOpenLeft:.92,EyeOpenRight:.92}},dt);
  transitions.push({action,frame:i,joints:d.joints,finite:d.finite});
 }
 return {samples:result,transitions,info:window.rin.diagnostics()};
})())'''
def finish(error=None):
    if state['done']:return
    state['done']=True
    if error:report['errors'].append(str(error))
    report['errors']+=getattr(view.page(),'js_errors',[])
    report['ok']=not report['errors'];state['exit']=0 if report['ok'] else 1
    (ROOT/'docs/rin-v4-motion-check.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
    view.close();QTimer.singleShot(100,app.quit)
def evaluated(raw):
    try:
        data=json.loads(raw);report['model']={k:data['info'][k] for k in ['model','asset','triangles','jointCount','parts']}
        assert data['info']['life']['fingerJoints']==30
        for action,samples in data['samples'].items():
            assert all(s['finite'] for s in samples),action+' nonfinite'
            joints=np.array([s['joints'] for s in samples]).reshape(-1,6,3)
            steps=np.linalg.norm(np.diff(joints,axis=0),axis=2)
            hands=np.array([s['handVertices'] for s in samples]).reshape(len(samples),-1,3)
            finger_travel=np.linalg.norm(hands.max(0)-hands.min(0),axis=1)
            breath=np.array([s['life']['breath'] for s in samples]);finger=np.array([s['life']['fingerAngles'] for s in samples])
            rotations={name:float(np.max(np.linalg.norm(np.diff(np.array([s['rotations'][name] for s in samples]),axis=0),axis=1))) for name in ['Hips','Chest','Head','UpperArmL','UpperArmR']}
            slip=[];stance=.38 if action=='run' else .62
            for a,b in zip(samples,samples[1:]):
                for offset,j in [(.5,12),(0,15)]:
                    pa=(a['phase']+offset)%1;pb=(b['phase']+offset)%1
                    if .06<pa<pb<stance-.05:slip.append(((b['joints'][j]-a['joints'][j])*440/4.1+b['x']-a['x'])*60)
            result={'samples':len(samples),'max_joint_step_m':float(steps.max()),'body_quaternion_max_step':rotations,'ribcage_depth_range':float(np.ptp(breath[:,2])),'finger_angle_range_rad':float(np.max(np.ptp(finger,axis=0))),'max_real_finger_skin_travel_m':float(finger_travel.max()),'contact_height_range_m':float(np.ptp([s['contact'][1] for s in samples])),'secondary_angle_max':max(abs(s['life']['secondary'][i][axis]) for s in samples for i in range(5) for axis in ['x','z'])}
            if slip:result['stance_ankle_drift_rms_px_per_second']=float(np.sqrt(np.mean(np.square(slip))));result['stance_samples']=len(slip)
            report['gaits'][action]=result
            assert result['max_joint_step_m']<(.18 if action=='run' else .12),action+' joint discontinuity'
            assert result['max_real_finger_skin_travel_m']>.0001,action+' rigid fingers'
            assert result['secondary_angle_max']<.125,action+' secondary instability'
            if action!='idle':assert result['stance_ankle_drift_rms_px_per_second']<1,action+' slipping stance'
        assert report['gaits']['idle']['ribcage_depth_range']>.01,'No ribcage breathing'
        assert all(s['finite'] for s in data['transitions'])
        report['transition_samples']=len(data['transitions'])
        pairs=list(zip(data['transitions'],data['transitions'][1:]));ranked=sorted([(math.dist(a['joints'][j:j+3],b['joints'][j:j+3]),a['action'],b['action'],b['frame'],j//3) for a,b in pairs for j in range(0,18,3)],reverse=True)
        report['largest_transition_joint_step_m']=ranked[0][0];report['largest_transition_steps']=ranked[:8]
        assert report['largest_transition_joint_step_m']<.20,'Sudden full-body transition'
        captures_next()
    except Exception as error:finish(error)
captures=[(action,k) for action in ['walk','run'] for k in range(8)]+[('idle',8),('hand',0),('hand',1)]
def captures_next():
    if not captures:finish();return
    action,k=captures.pop(0);hand=action=='hand';actual='idle' if hand else action
    duration=.68 if action=='run' else 1.10
    js="""(()=>{document.querySelector('#framing').value=%s;document.querySelector('#framing').dispatchEvent(new Event('change'));for(let i=0;i<180;i++)window.rin.advanceReview({action:%s,elapsed:(%s+i/60),motion:{EyeOpenLeft:.92,EyeOpenRight:.92}},1/60);return window.rin.capture('#252a32');})()"""%(json.dumps('hand' if hand else 'body'),json.dumps(actual),str(k*duration/8 if not hand else k*3))
    def saved(encoded):
        if not encoded:finish('Missing gait capture');return
        (OUT/f'cycle-{action}-{k}.png').write_bytes(base64.b64decode(encoded));QTimer.singleShot(1,captures_next)
    view.page().runJavaScript(js,saved)
def poll():
    if state['done']:return
    if view.ready:view.page().runJavaScript(AUDIT,evaluated)
    elif getattr(view.page(),'js_errors',[]):finish('Renderer failed')
    else:QTimer.singleShot(150,poll)
QTimer.singleShot(200,poll);QTimer.singleShot(100000,lambda:finish('Timed out'));app.exec();raise SystemExit(state['exit'])
