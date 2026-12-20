/* Layers on the full-detail skin: breathing, articulated hands and inertial
   secondary motion. No per-frame dense-mesh edits or texture changes. */
import * as T from 'three';
import {createTwistRig} from './native-twist.js';
const clamp=T.MathUtils.clamp,TAU=Math.PI*2;
export function createLivingRig(bones,bind){
  const twists=createTwistRig(bones,bind);
  let time=0,lastVelocity=0,lastHead=new T.Quaternion(),headReady=false;
  const fingers=[],springs=[],q=new T.Quaternion(),axis=new T.Vector3(),headQ=new T.Quaternion(),headDelta=new T.Quaternion(),spreadAxis=new T.Vector3(1,0,0),springEuler=new T.Euler(),samplePoint=new T.Vector3();
  for(const side of ['L','R'])for(const[name,index]of[['Index',0],['Middle',1],['Ring',2],['Little',3],['Thumb',4]])for(let j=1;j<=3;j++){
    const bone=bones[name+j+side];if(!bone)continue;
    const base=bind.get(bone.name),sign=side==='L'?1:-1;
    axis.set(0,0,-sign).applyQuaternion(base.world.clone().invert()).normalize();
    fingers.push({bone,base,axis:axis.clone(),side,index,segment:j,value:0});
  }
  // Each free-hanging section is a damped spring in the model's own axes: x swings it
  // front-to-back, z side-to-side. `flare` is which way it lifts when her body drops away
  // from under it (a step, a hop, a landing); `inward` limits how far it may press into her.
  // Stiffness is squared angular frequency, so 40 settles in about a second with one soft
  // overshoot at this damping. Joints a model lacks (v5 has no collar) are simply skipped.
  for(const[name,kind,weight,stiffness,damping,phase,flare]of[
    ['HairSwayL','hair',1,44,.50,.2,[0,.6]],['HairSwayR','hair',.9,40,.50,1.4,[0,-.6]],['HairSwayBack','hair',.8,36,.48,2.6,[.8,0]],
    ['JacketHemL','hem',.55,68,.55,.7,[0,1]],['JacketHemR','hem',.55,68,.55,1.8,[0,-1]],['JacketHemBack','hem',.62,60,.52,2.9,[1,0]],
    ['JacketCollarL','collar',.34,115,.62,1.1,[0,.5]],['JacketCollarR','collar',.34,115,.62,2.3,[0,-.5]],
  ])if(bones[name])springs.push({bone:bones[name],base:bind.get(name),kind,weight,stiffness,damping,phase,flare,x:0,z:0,vx:0,vz:0});
  const chestQ=new T.Quaternion(),lastChest=new T.Quaternion(),hipPoint=new T.Vector3();
  let chestReady=false,lastHipY=null,hipVelocity=0,lift=0;
  function update(state,dt,driver){
    dt=clamp(Number.isFinite(dt)?dt:0,0,.08);time+=dt;
    const action=state.action||'idle',running=action==='run',walking=action==='walk'||running,rest=action.startsWith('lie')||action==='sleep',held=action==='held';
    const b=Math.sin(TAU*time/(rest?7.3:5.2)),chest=bones.Chest;
    // Expand the ribcage, rather than lifting the entire avatar with each breath.
    chest.scale.set(1+.0045*b,1+.0025*b,1+.010*b);
    chest.position.y+=.0007*b;
    for(const side of ['L','R'])if(bones['Shoulder'+side])bones['Shoulder'+side].position.y+=.0007*b;
    for(const f of fingers){
      const oldSide=f.side==='L'?'R':'L',old=driver.joints['Finger'+oldSide+Math.min(3,f.index)];
      const gesture=old?clamp(old.rotation.x,0,.65):.13;
      const loose=(action==='wave'||action==='sit_wave'||action==='lie_wave')&&f.side==='L';
      const stagger=1+f.index*.065,segment=f.segment===1?.60:f.segment===2?.95:.65;
      let curl=(gesture*.8+(running?.08:0))*stagger*segment;
      if(f.index===4)curl*=.65;
      if(!loose)curl+=.010*Math.sin(time*1.35+f.index*.71+(f.side==='L'?0:1.5));
      const spread=(loose?.013:.004)*(f.index-1.5);
      f.value+=(curl-f.value)*(state.snapPose?1:1-Math.exp(-dt*12));
      q.setFromAxisAngle(f.axis,f.value);f.bone.quaternion.copy(f.base.q).multiply(q);
      if(f.segment===1&&f.index<4){q.setFromAxisAngle(spreadAxis,spread);f.bone.quaternion.multiply(q);}
    }
    twists.update();
    // Head turning, gait and acceleration drive individual damped sections.
    // Roots stay attached through their original weights; free ends can lag.
    bones.Head.getWorldQuaternion(headQ);
    let headX=0,headZ=0;
    if(headReady&&dt>0){headDelta.copy(lastHead).invert().multiply(headQ);if(headDelta.w<0)headDelta.set(-headDelta.x,-headDelta.y,-headDelta.z,-headDelta.w);headX=clamp(headDelta.x*2/Math.max(dt,.008),-3,3);headZ=clamp(headDelta.z*2/Math.max(dt,.008),-3,3);}
    lastHead.copy(headQ);headReady=true;
    const velocity=clamp((state.velocity?.[0]||0)/Math.max(180,state.bodyHeight||440),-2,2),acceleration=clamp((velocity-lastVelocity)/Math.max(dt,.008),-5,5);lastVelocity=velocity;
    // Torso twist and lean rates move the jacket the way head turns move the hair.
    bones.Chest.getWorldQuaternion(chestQ);let chestX=0,chestY=0,chestZ=0;
    if(chestReady&&dt>0){headDelta.copy(lastChest).invert().multiply(chestQ);if(headDelta.w<0)headDelta.set(-headDelta.x,-headDelta.y,-headDelta.z,-headDelta.w);const rate=2/Math.max(dt,.008);chestX=clamp(headDelta.x*rate,-3,3);chestY=clamp(headDelta.y*rate,-3,3);chestZ=clamp(headDelta.z*rate,-3,3);}
    lastChest.copy(chestQ);chestReady=true;
    // Vertical acceleration of the pelvis: when she drops (the down-beat of a step, the top of
    // a hop, a landing) loose cloth and hair keep going and lift away; `lift` is that impulse.
    const hipY=bones.Hips.getWorldPosition(hipPoint).y;
    if(lastHipY===null||state.snapPose||dt<=0){lastHipY=hipY;hipVelocity=0;lift=0;}
    else{const v=(hipY-lastHipY)/Math.max(dt,.008),a=clamp((v-hipVelocity)/Math.max(dt,.008),-40,40);hipVelocity=v;lastHipY=hipY;lift+=(clamp(-a*.011,-.10,.22)-lift)*(1-Math.exp(-dt*26));}
    for(const s of springs){
      const phase=TAU*driver.gaitPhase(),hair=s.kind==='hair',collar=s.kind==='collar';
      const gaitAmplitude=hair?(running?.065:.035):collar?(running?.016:.008):(running?.040:.024);
      let targetX=s.weight*((walking?gaitAmplitude*Math.sin(phase+s.phase*.10):(hair?.010:collar?.003:.006)*Math.sin(time*1.7+s.phase))-.014*acceleration-(hair?.035*headX:collar?.012*headX:.030*chestX));
      let targetZ=s.weight*(-.027*velocity-.018*clamp(state.sway||0,-1,1)-(hair?.040*headZ:collar?.014*headZ:.034*chestZ+.022*chestY)+(held?.008*Math.sin(time*2+s.phase):0));
      targetX+=s.weight*s.flare[0]*lift;targetZ+=s.weight*s.flare[1]*lift;
      if(state.snapPose){s.x=targetX;s.z=targetZ;s.vx=s.vz=0;}
      else{const steps=Math.max(1,Math.ceil(dt/.008)),h=dt/steps,drag=2*Math.sqrt(s.stiffness)*s.damping;
        for(let i=0;i<steps;i++){s.vx+=(s.stiffness*(targetX-s.x)-drag*s.vx)*h;s.vz+=(s.stiffness*(targetZ-s.z)-drag*s.vz)*h;s.x+=s.vx*h;s.z+=s.vz*h;}}
      // Hair may swing freely; cloth may lift away from her but only press in a little.
      const limit=hair?.20:collar?.10:.20,inward=hair?limit:collar?.04:.05;
      const x=s.flare[0]?clamp(s.x,-inward,limit):clamp(s.x,-limit*.6,limit*.6);
      const z=s.flare[1]>0?clamp(s.z,-inward,limit):s.flare[1]<0?clamp(s.z,-limit,inward):clamp(s.z,-limit*.6,limit*.6);
      q.setFromEuler(springEuler.set(x,0,z));
      headDelta.copy(s.base.world).invert().multiply(q).multiply(s.base.world);
      s.bone.quaternion.copy(s.base.q).multiply(headDelta);
    }
  }
  function diagnostics(){return {breath:bones.Chest.scale.toArray(),fingerJoints:fingers.length,fingerAngles:fingers.map(f=>f.value),fingerTips:fingers.filter(f=>f.segment===3).map(f=>f.bone.getWorldPosition(samplePoint).toArray()),twistJoints:twists.diagnostics(),secondary:springs.map(s=>({name:s.bone.name,x:s.x,z:s.z})),lift,parts:Object.keys(bones).filter(n=>/^(Index|Middle|Ring|Little|Thumb)\d[LR]$/.test(n))};}
  return {update,diagnostics};
}
