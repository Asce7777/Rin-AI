/* Rin: contact-aware motion, smooth transitions, and independent expression layers.
   Deterministic poses are shared by the live renderer and the exported glTF clips. */
import * as T from 'three';
import {buildRin,palette} from './mesh.js';
import {buildMotionRig} from './motion-rig.js';
import {GaitClock} from './gait-clock.js';
export {palette};
export const clips=['idle','walk','run','climb','sit','lie','sleep','wave','stretch','yawn','peek','dance','celebrate','shrug','inspect','hop','reach','held','sit_wave','sit_kick','sit_stretch','sit_giggle','lie_wave','lie_kick','lie_stretch','lie_peek','pet','floor_sit','fall','land'];
const clamp=T.MathUtils.clamp,TAU=Math.PI*2;
const unit=x=>clamp(x,0,1);
const ease=x=>{x=unit(x);return x*x*x*(x*(x*6-15)+10);};
const ramp=(t,a,b)=>ease((t-a)/(b-a));
const pulse=(t,a,b,c,d)=>ramp(t,a,b)*(1-ramp(t,c,d));
const cycle=(t,d)=>((t%d)+d)%d/d;
const durations={idle:6,walk:1.10,run:.68,climb:1.6,sit:6,lie:8,sleep:8,inspect:6,dance:4,held:4,fall:2.4,land:.68,hop:.85,floor_sit:6};
const isLying=a=>a.startsWith('lie')||a==='sleep';
const isSitting=a=>a.startsWith('sit')||a==='inspect'||a==='floor_sit';

export function createRin(colors={},options={}){
  const model=options.motionOnly?buildMotionRig(colors):buildRin(colors),{root,joints,bases,face,mats,hips,spine,head,instrument,stars,hearts}=model,c=model.palette;
  const entries=Object.entries(joints),bindHips=bases.get('Hips').position.clone(),legLengths={};
  const targetRotation=new T.Quaternion();
  const landPose=new Map(entries.map(([name,joint])=>[name,{p:joint.position.clone(),q:joint.quaternion.clone()}]));
  let posedSupport=[1,0,0],renderedSupport=[1,0,0],outgoingSupport=[1,0,0];
  for(const side of ['L','R'])legLengths[side]=[bases.get(`Knee${side}`).position.length(),bases.get(`Ankle${side}`).position.length()];
  const rot=(n,x=0,y=0,z=0)=>{if(joints[n])joints[n].rotation.set(x,y,z);};
  const blendRotation=(n,x,y,z,weight)=>{targetRotation.setFromEuler(new T.Euler(x,y,z));joints[n].quaternion.slerp(targetRotation,weight);};
  function reset(){for(const [name,base]of bases){joints[name].position.copy(base.position);joints[name].quaternion.copy(base.rotation);}}
  function fingers(side,curl=.13,spread=.012){for(let i=0;i<4;i++)rot(`Finger${side}${i}`,curl*(.9+i*.12),0,(i-1.5)*spread);}
  // Sagittal two-bone IK keeps planted feet flat instead of drawing sine arcs through the ground.
  function leg(side,z,ankleY,pitch=0){
    const [a,b]=legLengths[side],hip=joints[`Hip${side}`],down=hips.position.y+hip.position.y-ankleY;
    const d=clamp(Math.hypot(down,z),Math.abs(a-b)+.001,a+b-.001);
    const bend=Math.PI-Math.acos(clamp((a*a+b*b-d*d)/(2*a*b),-1,1));
    const thigh=Math.atan2(-z,down)-Math.acos(clamp((d*d+a*a-b*b)/(2*d*a),-1,1));
    rot(`Hip${side}`,thigh);rot(`Knee${side}`,bend);rot(`Ankle${side}`,pitch-thigh-bend);
  }
  function standingFeet(crouch=0){
    hips.position.y=bindHips.y-crouch;
    for(const side of ['L','R']){const[a,b]=legLengths[side],y=bindHips.y+bases.get(`Hip${side}`).position.y-a-b;leg(side,0,y);}
  }
  function relaxedArms(){rot('ShoulderL',-.04,0,-.085);rot('ShoulderR',-.025,0,.095);rot('ElbowL',-.12);rot('ElbowR',-.15);fingers('L');fingers('R');}
  function bentLimb(first,second,end,endTarget,pole,endRotation=new T.Quaternion()){
    const hip=joints[first],knee=joints[second],a=bases.get(second).position.length(),b=bases.get(end).position.length(),target=new T.Vector3(...endTarget),axis=target.clone().sub(hip.position),d=clamp(axis.length(),.001,a+b-.001);
    axis.normalize();const along=(a*a-b*b+d*d)/(2*d),height=Math.sqrt(Math.max(0,a*a-along*along));
    const outward=new T.Vector3(...pole);outward.addScaledVector(axis,-outward.dot(axis)).normalize();
    const kneePoint=hip.position.clone().addScaledVector(axis,along).addScaledVector(outward,height),upper=kneePoint.clone().sub(hip.position).normalize(),lower=target.sub(kneePoint).normalize();
    const bend=Math.acos(clamp(upper.dot(lower),-1,1)),y=upper.clone().negate(),z=lower.clone().addScaledVector(upper,-upper.dot(lower)).normalize().negate(),x=new T.Vector3().crossVectors(y,z).normalize();
    hip.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(x,y,z));knee.rotation.set(bend,0,0);
    joints[end].quaternion.copy(hip.quaternion).multiply(knee.quaternion).invert().multiply(endRotation);
  }
  function restingSit(t,floorRest=false){
    const b=Math.sin(TAU*t/6);hips.position.y=1.18+.003*b;rot('Spine',-.025+.008*b,0,.006*b);
    rot('HipL',-1.35,0,-.055);rot('HipR',-1.35,0,.055);rot('KneeL',1.32+.018*b);rot('KneeR',1.34-.015*b);rot('AnkleL',.035);rot('AnkleR',.015);
    rot('ShoulderL',-.24,0,.18);rot('ShoulderR',-.22,0,-.18);rot('ElbowL',-.40);rot('ElbowR',-.43);rot('WristL',.12,0,-.035);rot('WristR',.12,0,.035);fingers('L',.20);fingers('R',.18);
    if(floorRest){hips.position.y=.32+.002*b;bentLimb('HipL','KneeL','AnkleL',[.25,-.12,.44],[-1,0,.2],new T.Quaternion().setFromEuler(new T.Euler(0,0,Math.PI/2)));bentLimb('HipR','KneeR','AnkleR',[-.25,-.12,.34],[1,0,.2],new T.Quaternion().setFromEuler(new T.Euler(0,0,-Math.PI/2)));rot('ShoulderL',-.27,0,-.045);rot('ShoulderR',-.27,0,.045);rot('ElbowL',-.45);rot('ElbowR',-.45);}
  }
  function restingLie(t,sleep=false){
    const b=Math.sin(TAU*t/8);hips.position.set(.05,.40,0);rot('Hips',0,0,1.48);rot('Spine',-.008*b,.035,-.20);rot('Head',.015,-.12,-.10+.006*b);
    rot('HipL',-.06,0,.09);rot('HipR',-.20,0,-.14);rot('KneeL',.16);rot('KneeR',.51+.012*b);rot('AnkleL',-.05);rot('AnkleR',-.16);
    bentLimb('ShoulderL','ElbowL','WristL',[-.15,1.295,.025],[-1,0,0]);
    rot('ShoulderR',-.13,0,-.20);rot('ElbowR',-1.25);rot('WristR',.16,0,-.10);fingers('L',.18);fingers('R',.26);
    if(sleep){rot('Head',.035,-.15,-.13);rot('ShoulderR',-.28,0,-.12);rot('ElbowR',-1.42);}
  }
  function raisedWave(t,context='standing'){
    const lying=context==='lie',sitting=context==='sit';
    const f=ramp(t,0,.52)*(1-ramp(t,3.35,4)),wave=pulse(t,.36,.70,2.85,3.42),p=TAU*(t-.6)*1.65,start=lying?-.20:.095;
    const shoulderX=lying?-.13:sitting?-.22:-.025,elbowX=lying?-1.25:sitting?-.43:-.15;
    rot('ShoulderR',shoulderX*(1-f)-.22*f,lying?.18*f:0,(sitting?-.18:start)+((lying?1.35:2.45)-(sitting?-.18:start))*f);rot('ElbowR',elbowX*(1-f)+(lying?-.25*f:0),0,(-.70+Math.sin(p)*.16*wave)*f);
    rot('WristR',(lying?.16:sitting?.10:0)*(1-f)+.12*f,.09*Math.sin(p-Math.PI/4)*wave*f,.16*Math.sin(p)*wave*f);fingers('R',(lying?.26:sitting?.18:.13)*(1-f)+.025*f,.012+.012*f);rot('Head',.015,lying?-.10:-.045,-.055*f);
  }
  function pose(action,t,floorRest=false,signals={}){
    const variant=action;if(action==='floor_sit'){floorRest=true;action='sit';}if(action.startsWith('sit_'))action='sit';if(action.startsWith('lie_'))action='lie';
    reset();relaxedArms();const breath=Math.sin(TAU*t/(isLying(action)?8:5.2));hips.position.y+=.003*breath;rot('Spine',.006*breath,0,.004*Math.sin(TAU*t/7.3));rot('Head',.007*Math.sin(TAU*t/6.1+.7),.017*Math.sin(TAU*t/9.7),.008*Math.sin(TAU*t/8.3+.4));
    if(action==='idle'){
      const shift=.014*Math.sin(TAU*t/11.7)+.004*Math.sin(TAU*t/4.9);
      hips.position.x=shift;rot('Hips',0,.012*Math.sin(TAU*t/13),shift*.55);rot('Spine',.006*breath,-.009*Math.sin(TAU*t/13),-shift*.70);
      rot('HipL',.006,0,-.035);rot('HipR',-.006,0,.025);rot('AnkleL',-.006,0,.035);rot('AnkleR',.006,0,-.025);
      for(const[side,s]of[['L',-1],['R',1]]){rot('Elbow'+side,-.15+.018*Math.sin(TAU*t/7.1+s));rot('Wrist'+side,.018*Math.sin(TAU*t/6.7+s),.015*Math.sin(TAU*t/9+s),s*.012);fingers(side,.12+.025*Math.sin(TAU*t/7.3+s));}
    }
    if(action==='walk'||action==='run'){
      const running=action==='run',p=signals.gaitPhase??cycle(t,running?.68:1.10),stride=running?.56:.40,stance=running?.38:.62;
      hips.position.y=bindHips.y-(running?.125:.080)+(running?.050:.014)*Math.cos(TAU*(p-(running?.44:.31))*2);hips.position.x=(running?.025:.020)*Math.cos(TAU*p);
      rot('Hips',running?.035:0,(running?.085:.060)*Math.sin(TAU*p),(running?.035:.026)*Math.cos(TAU*p));rot('Spine',running?.14:.035,(running?-.115:-.085)*Math.sin(TAU*p),(running?-.030:-.022)*Math.cos(TAU*p));
      for(const[side,offset]of[['L',0],['R',.5]]){
        const phase=(p+offset)%1,planted=phase<stance,u=planted?phase/stance:(phase-stance)/(1-stance),m=-2*stride*(1-stance)/stance;
        // Hermite endpoint velocities match the stance trajectory. Sin^2 lift
        // also has zero endpoint velocity, avoiding the old toe-off hitch.
        const z=planted?stride*(1-2*u):stride*(-1+6*u*u-4*u*u*u)+m*(2*u*u*u-3*u*u+u);
        const toeOff=running?.36:.23,lift=planted?0:(running?.30:.175)*Math.pow(Math.sin(Math.PI*u),2),pitch=planted?-.13*(1-ramp(u,0,.24))+toeOff*ramp(u,.72,1):toeOff*(1-ease(u))-.13*ease(u)-.20*Math.pow(Math.sin(Math.PI*u),2);
        const[a,b]=legLengths[side],baseY=bindHips.y+bases.get(`Hip${side}`).position.y-a-b,roll=.315*(Math.cos(pitch)-1)+(pitch>0?.34:-.17)*Math.sin(pitch);
        leg(side,z,baseY+lift+roll,pitch);const arm=Math.sin(TAU*(p+offset)),s=side==='L'?-1:1;
        rot(`Shoulder${side}`,-arm*(running?.53:.32),s*.035*Math.cos(TAU*(p+offset)),s*(running?.13:.09));rot(`Elbow${side}`,-(running?.95:.24)-(running?.19:.13)*Math.max(0,arm));rot(`Wrist${side}`,.025*arm,0,s*.016);fingers(side,running?.28:.14+.025*arm,.010);
      }rot('Head',running?-.035:-.010,-(running?.040:.035)*Math.sin(TAU*p),-.014*Math.cos(TAU*p));
    }else if(action==='climb'){
      const p=cycle(t,1.6),s=Math.sin(TAU*p),rise=.5-.5*Math.cos(TAU*p*2);hips.position.y=bindHips.y-.08+.025*rise;rot('Spine',.12,0,.028*s);rot('Head',-.10,0,-.018*s);
      for(const[side,offset,sign]of[['L',0,-1],['R',.5,1]]){const phase=(p+offset)%1,reach=phase<.58?1-ease(phase/.58):ease((phase-.58)/.42);rot(`Shoulder${side}`,-1.78-.75*reach,0,sign*.20);rot(`Elbow${side}`,-.30-.78*(1-reach));rot(`Wrist${side}`,.20,0,sign*.10);rot(`Hip${side}`,-.38-.65*(1-reach));rot(`Knee${side}`,.72+.64*(1-reach));rot(`Ankle${side}`,-.17);fingers(side,.55,.006);}
    }else if(action==='sit'||action==='inspect'){
      restingSit(t,floorRest);if(action==='inspect'){const f=.5-.5*Math.cos(TAU*t/6);rot('Head',.035,-.12+.26*f,-.07);rot('ShoulderR',-.65,0,-.22);rot('ElbowR',-1.42);rot('WristR',.13,-.12,-.04);fingers('R',.22);}
    }else if(action==='lie'||action==='sleep')restingLie(t,action==='sleep');
    else if(action==='wave'||action==='celebrate'){
      raisedWave(t);if(action==='celebrate'){const f=pulse(t,0,.48,3.3,4),bounce=Math.sin(TAU*t*1.5),lift=.065*Math.pow(Math.max(0,bounce),2)*f;standingFeet(.025*f);hips.position.y+=lift;rot('ShoulderL',-.18*f,0,-2.43*f);rot('ElbowL',0,0,(.60+.10*Math.sin(TAU*t*1.5))*f);rot('WristL',0,0,.10*Math.sin(TAU*t*1.5)*f);fingers('L',.025,.024);}
    }else if(action==='stretch'||action==='yawn'){
      const f=pulse(t,.10,.95,2.75,4),s=.025*Math.sin(TAU*t/4)*f;rot('ShoulderL',-.10*f,0,-2.66*f);rot('ShoulderR',-.10*f,0,2.66*f);rot('ElbowL',0,0,.32*f);rot('ElbowR',0,0,-.32*f);rot('Spine',-.07*f,0,s);rot('Head',-.09*f,0,-s*.6);fingers('L',.12);fingers('R',.12);if(action==='yawn'){rot('ShoulderR',-1.05*f,0,-.12*f);rot('ElbowR',-1.82*f);rot('WristR',.18*f);fingers('R',.31);}
    }else if(action==='peek'){const f=pulse(t,.1,.95,2.75,4);rot('Spine',0,.065*f,.12*f);rot('Head',.018,.22*f,-.13*f);hips.position.x=.018*f;}
    else if(action==='dance'){
      const p=TAU*t/2,s=Math.sin(p),c2=Math.cos(2*p);standingFeet(.045+.025*c2);hips.position.x=.065*s;rot('Hips',0,.065*s,.09*s);rot('Spine',-.035,-.10*s,-.07*s);rot('ShoulderL',.18*Math.cos(p),0,-.52-.18*s);rot('ShoulderR',-.18*Math.cos(p),0,.52-.18*s);rot('ElbowL',-.84);rot('ElbowR',-.84);rot('WristL',0,.14*Math.sin(p+.4),-.12);rot('WristR',0,-.14*Math.sin(p+.4),.12);rot('Head',-.015,-.08*s,-.055*s);
    }else if(action==='shrug'){
      const f=pulse(t,.12,.65,2.6,3.8);rot('ShoulderL',-.08*f,0,-.48*f);rot('ShoulderR',-.08*f,0,.48*f);rot('ElbowL',-1.36*f);rot('ElbowR',-1.36*f);rot('WristL',0,0,-.65*f);rot('WristR',0,0,.65*f);rot('Head',.025*f,0,-.105*f);spine.position.y+=.018*f;fingers('L',.09,.022);fingers('R',.09,.022);
    }else if(action==='hop'){
      // The clip starts from her standing pose and sinks into its crouch: a clip that began already
      // crouched left the anticipation to the transition blend, which hid it (and, with the inertial
      // blend, lifted her off the ground before the jump). Arms move out from their relaxed rest.
      const prepare=pulse(t,0,.11,.13,.25),air=pulse(t,.17,.34,.56,.70),touch=pulse(t,.58,.67,.75,.85);standingFeet(.10*prepare+.13*touch);hips.position.y+=.20*Math.sin(Math.PI*unit((t-.21)/.45))*air;rot('ShoulderL',-.04-.15*air,0,-.085-.22*air);rot('ShoulderR',-.025-.15*air,0,.095+.22*air);rot('Spine',.045*prepare-.035*air+.045*touch);rot('Head',-.025*air);
    }else if(action==='reach'){
      const f=pulse(t,.06,.72,2.9,4);rot('ShoulderR',-1.32*f,0,-.22*f);rot('ElbowR',-.20*f);rot('WristR',.05,.20*f);rot('Head',.015,-.14*f,-.025*f);rot('Spine',-.025*f,-.045*f);fingers('R',.04,.008);rot('FingerR0',.17);
    }else if(action==='held'){
      const b=Math.sin(TAU*t/4),react=signals.baking?0:1-ramp(t,0,.40);hips.position.y=bindHips.y+.003*b;rot('ShoulderL',-.08,0,-.34-.16*react);rot('ShoulderR',-.08,0,.38+.16*react);rot('ElbowL',-.30);rot('ElbowR',-.28);rot('HipL',-.085,0,-.045);rot('HipR',.055,0,.045);rot('KneeL',.27+.035*b);rot('KneeR',.30-.03*b);rot('AnkleL',.08);rot('AnkleR',.065);rot('Head',.025,0,-.065+.015*b);rot('Spine',-.012,0,.016*b);fingers('L',.22);fingers('R',.20);
    }else if(action==='fall'){
      const flinch=signals.baking?0:pulse(t,0,.14,.24,.52),b=Math.sin(TAU*t/2.4),speed=clamp(signals.fallSpeed??.6,0,1),drift=clamp((signals.velocity?.[0]||0)/600,-1,1);hips.position.y=bindHips.y+.003*b;rot('Hips',-.025,0,-.045*drift+.012*b);rot('Spine',-.035-.025*speed,0,.04*drift);rot('Head',-.055+.02*flinch,0,-.065-.025*drift);rot('ShoulderL',-.12,0,-.63-.40*flinch-.06*b);rot('ShoulderR',-.12,0,.67+.40*flinch-.06*b);rot('ElbowL',-.28-.16*flinch);rot('ElbowR',-.28-.16*flinch);rot('WristL',.10,0,-.11);rot('WristR',.10,0,.11);rot('HipL',-.17-.12*flinch,0,-.05);rot('HipR',-.10-.12*flinch,0,.05);rot('KneeL',.38+.18*flinch);rot('KneeR',.31+.18*flinch);rot('AnkleL',.04);rot('AnkleR',.06);fingers('L',.06,.025);fingers('R',.06,.025);
    }else if(action==='land'){
      const impact=clamp(signals.landingImpact??signals.impact??.65,.1,1),compress=Math.exp(-Math.pow((t-.115)/.12,2)),recover=1-ramp(t,.08,.68),amount=.075+.125*impact;standingFeet(amount*compress+.018*recover);rot('Spine',.095*compress);rot('Head',-.055*compress+.016*Math.sin(Math.PI*unit(t/.68)));rot('ShoulderL',-.10*recover,0,-.42*recover);rot('ShoulderR',-.10*recover,0,.42*recover);rot('ElbowL',-.24*recover);rot('ElbowR',-.24*recover);rot('WristL',.08*recover,0,-.08*recover);rot('WristR',.08*recover,0,.08*recover);fingers('L',.16);fingers('R',.16);
      const settle=ramp(t,.22,.68),rest=signals.landingPose==='lie'?'lie':'sit';
      if(settle>0){
        for(const[name,joint]of entries){landPose.get(name).p.copy(joint.position);landPose.get(name).q.copy(joint.quaternion);}
        pose(rest,0,Boolean(signals.landingFloor||floorRest));
        for(const[name,joint]of entries){const from=landPose.get(name);joint.position.lerpVectors(from.p,joint.position,settle);targetRotation.copy(joint.quaternion);joint.quaternion.copy(from.q).slerp(targetRotation,settle);}
      }
    }else if(action==='pet'){
      const f=pulse(t,.08,.50,2.95,4),p=TAU*t;rot('Head',.075*f+.012*Math.sin(p)*f,0,-.075*f);rot('Spine',-.018*f,0,-.012*f);rot('ShoulderL',-.12*f,0,-.07);rot('ShoulderR',-.12*f,0,.07);fingers('L',.23);fingers('R',.23);
    }
    // Additive rest gestures retain the planted pelvis and supporting arm.
    if(variant==='sit_wave'||variant==='lie_wave')raisedWave(t,variant==='lie_wave'?'lie':'sit');
    else if(variant==='sit_kick'){
      const f=pulse(t,.12,.65,3.1,4),kick=Math.sin(TAU*t*.75)*f;if(floorRest){joints.AnkleL.rotateX(.10*kick);joints.AnkleR.rotateX(-.10*kick);}else{rot('KneeL',1.3+.24*kick);rot('KneeR',1.3-.24*kick);rot('AnkleL',.055-.08*kick);rot('AnkleR',.055+.08*kick);}rot('Head',0,0,.025*kick);
    }else if(variant==='sit_stretch'){
      const f=pulse(t,.1,.95,2.75,4);rot('ShoulderL',-.24*(1-f)-.10*f,0,.18-2.80*f);rot('ShoulderR',-.22*(1-f)-.10*f,0,-.18+2.80*f);rot('ElbowL',-.40*(1-f),0,.34*f);rot('ElbowR',-.43*(1-f),0,-.34*f);rot('Spine',-.025-.040*f);rot('Head',-.065*f);
    }else if(variant==='sit_giggle'){
      const f=pulse(t,.12,.64,2.8,4),giggle=Math.sin(TAU*t*3)*.008*f;rot('Head',.065*f,0,.035*f+.009*Math.sin(TAU*t*1.5)*f);rot('ShoulderR',-.22-.78*f,0,-.18+.01*f);rot('ElbowR',-.43-1.45*f);rot('WristR',.10+.02*f);spine.position.y+=giggle;fingers('R',.18+.10*f);
    }else if(variant==='lie_kick'){
      const f=pulse(t,.15,.70,3.1,4);rot('KneeR',.51+.48*(.5-.5*Math.cos(TAU*t*.75))*f);rot('HipR',-.20,0,-.14-.035*f);rot('AnkleR',-.16-.10*Math.sin(TAU*t*.75)*f);
    }else if(variant==='lie_stretch'){
      const f=pulse(t,.10,.95,2.75,4);blendRotation('ShoulderL',0,0,2.82,f);blendRotation('ElbowL',0,0,.07,f);blendRotation('WristL',0,0,0,f);rot('ShoulderR',-.13*(1-f),0,-.20+2.8*f);rot('ElbowR',-1.25*(1-f),0,-.05*f);rot('KneeR',.51-.37*f);rot('AnkleR',-.16+.10*f);rot('Spine',-.035*f,.035,-.20+.16*f);rot('Head',-.035*f,-.12,-.10);
    }else if(variant==='lie_peek'){
      const f=pulse(t,.10,.65,3.0,4);rot('Head',-.045*f,-.12+.16*f,-.075-.055*f);rot('ShoulderR',-.13-.32*f,0,-.20+.24*f);rot('ElbowR',-1.25-.48*f);rot('WristR',.16+.10*f);
    }
    if(action!=='land'){
      const floatPeriod=durations[variant]||4,float=Math.sin(TAU*t/floatPeriod);if(isLying(action))instrument.position.set(.85,1.10+.022*float,-.03);else if(floorRest&&action==='sit')instrument.position.set(.72,1.48+.025*float,-.06);else instrument.position.y=2.65+.025*float;instrument.rotation.set(.035*Math.sin(TAU*t/floatPeriod),.12*Math.sin(TAU*t/floatPeriod+.6),.045*Math.sin(TAU*t/floatPeriod+.2));
    }
    if(action==='land'){const settle=ramp(t,.22,.68);posedSupport=signals.landingPose==='lie'?[1-settle,0,settle]:[1-settle,settle,0];}
    else posedSupport=isLying(action)?[0,0,1]:action==='sit'||action==='inspect'?[0,1,0]:[1,0,0];
    return joints;
  }

  // Only the entry to a new action is blended. Filtering every pose drags planted feet.
  const outgoing=new Map(entries.map(([name,joint])=>[name,{p:joint.position.clone(),q:joint.quaternion.clone()}]));
  const faceBind=new Map();for(const group of['eyes','irises','brows','lashes'])for(const part of face[group]||[])faceBind.set(part,{p:part.position.clone(),s:part.scale.clone(),q:part.quaternion.clone()});
  const smooth={},secondary={x:0,z:0,vx:0,vz:0},distanceGait=new GaitClock();let currentAction=null,previousElapsed=0,transitionAge=1,transitionLength=.3,gaitPhase=0,lastRootYaw=0;
  // Inertial transitions: instead of cross-fading from a frozen copy of the old pose (which
  // stops her dead for a frame and then eases), the difference between where she was and the
  // new pose is carried forward with its velocity and decayed along a quintic. Motion that was
  // under way keeps its momentum, so a gesture flows out of a walk rather than cutting to it.
  const rendered=new Map(entries.map(([name,joint])=>[name,{p:joint.position.clone(),q:joint.quaternion.clone(),pp:joint.position.clone(),pq:joint.quaternion.clone()}]));
  const inertia=new Map(entries.map(([name])=>[name,{axis:new T.Vector3(1,0,0),x0:0,v0:0,t1:0,dir:new T.Vector3(),d0:0,dv:0,dt1:0}]));
  const earlier=new Map(entries.map(([name,joint])=>[name,{p:joint.position.clone(),q:joint.quaternion.clone()}]));
  const offsetQ=new T.Quaternion(),inverseQ=new T.Quaternion(),offsetP=new T.Vector3();
  let renderedDt=1/60,rootYawVelocity=0;
  // Offset x0 with rate v0 brought smoothly to rest by time t1 (Bollo, "Inertialization").
  function decay(x0,v0,t1,t){
    if(x0<1e-6||t>=t1)return 0;
    if(v0>0)v0=0;if(v0<0)t1=Math.min(t1,-5*x0/v0);
    if(t>=t1)return 0;
    const t2=t1*t1,a0=Math.max(0,(-8*v0*t1-20*x0)/t2);
    const A=-(a0*t2+6*v0*t1+12*x0)/(2*t2*t2*t1),B=(3*a0*t2+16*v0*t1+30*x0)/(2*t2*t2),C=-(3*a0*t2+12*v0*t1+20*x0)/(2*t2*t1);
    return Math.max(0,((((A*t+B)*t+C)*t+a0/2)*t+v0)*t+x0);
  }
  function beginInertia(length){
    // `earlier` holds the new action's pose one frame back; the joints hold it now.
    for(const[name,joint]of entries){
      const was=rendered.get(name),state=inertia.get(name),before=earlier.get(name);
      offsetQ.copy(was.q).multiply(inverseQ.copy(joint.quaternion).invert());if(offsetQ.w<0)offsetQ.set(-offsetQ.x,-offsetQ.y,-offsetQ.z,-offsetQ.w);
      const sine=Math.hypot(offsetQ.x,offsetQ.y,offsetQ.z);
      if(sine<1e-6){state.x0=0;state.t1=0;}
      else{
        state.axis.set(offsetQ.x/sine,offsetQ.y/sine,offsetQ.z/sine);state.x0=2*Math.atan2(sine,offsetQ.w);
        offsetQ.copy(was.pq).multiply(inverseQ.copy(before.q).invert());if(offsetQ.w<0)offsetQ.set(-offsetQ.x,-offsetQ.y,-offsetQ.z,-offsetQ.w);
        const previous=2*Math.atan2(offsetQ.x*state.axis.x+offsetQ.y*state.axis.y+offsetQ.z*state.axis.z,offsetQ.w);
        state.v0=clamp((state.x0-previous)/renderedDt,-12,12);state.t1=length;
      }
      offsetP.copy(was.p).sub(joint.position);state.d0=offsetP.length();
      if(state.d0<1e-6){state.d0=0;state.dt1=0;}
      else{state.dir.copy(offsetP).divideScalar(state.d0);offsetP.copy(was.pp).sub(before.p);state.dv=clamp((state.d0-offsetP.dot(state.dir))/renderedDt,-6,6);state.dt1=length;}
    }
  }
  function spring(targetX,targetZ,dt){
    const count=Math.max(1,Math.ceil(dt/.012)),h=dt/count;for(let i=0;i<count;i++){secondary.vx+=(82*(targetX-secondary.x)-16*secondary.vx)*h;secondary.vz+=(76*(targetZ-secondary.z)-15*secondary.vz)*h;secondary.x+=secondary.vx*h;secondary.z+=secondary.vz*h;}
  }
  const soften=(key,value,speed,dt)=>{smooth[key]=(smooth[key]??value)+(value-(smooth[key]??value))*(1-Math.exp(-dt*speed));return smooth[key];};
  function update(state,dt){
    dt=clamp(Number.isFinite(dt)?dt:1/60,0,.08);const action=clips.includes(state.action)?state.action:'idle',t=Math.max(0,Number.isFinite(state.elapsed)?state.elapsed:0),lying=isLying(action),sitting=isSitting(action);
    let starting=false;
    if(action!==currentAction||t+.12<previousElapsed){
      for(const[name,joint]of entries){outgoing.get(name).p.copy(joint.position);outgoing.get(name).q.copy(joint.quaternion);}outgoingSupport=[...renderedSupport];const old=currentAction;transitionAge=0;transitionLength=action==='land'?.105:action==='fall'?.16:action==='held'?(isLying(old||'')?.72:isSitting(old||'')?.45:.24):lying||isLying(old||'')?.80:sitting||isSitting(old||'')?.56:action==='hop'?.18:.34;if(old==='fall'&&action==='land')secondary.vx+=.35;currentAction=action;if(!['walk','run'].includes(old)||!['walk','run'].includes(action)){gaitPhase=0;distanceGait.reset();}starting=true;
    }previousElapsed=t;transitionAge+=dt;
    const running=action==='run',locomotion=action==='walk'||running,stance=running?.38:.62,stride=running?1.12:.80;
    let phase=cycle(t,running?.68:1.10);if(locomotion){gaitPhase=distanceGait.sample(state,dt,stance*4.1/((state.bodyHeight||440)*stride*Math.sin(Math.PI*.42)),phase);phase=gaitPhase;}
    const signals={...state,gaitPhase:phase},legacy=Boolean(state.legacyBlend);
    if(starting&&!state.snapPose&&!legacy){
      pose(action,Math.max(0,t-renderedDt),Boolean(state.floorRest),signals);
      for(const[name,joint]of entries){earlier.get(name).p.copy(joint.position);earlier.get(name).q.copy(joint.quaternion);}
    }
    pose(action,t,Boolean(state.floorRest),signals);const blend=state.snapPose?1:ease(transitionAge/transitionLength);
    if(state.snapPose){for(const item of inertia.values())item.t1=item.dt1=0;}
    else if(legacy){if(blend<1)for(const[name,joint]of entries){const from=outgoing.get(name);joint.position.lerpVectors(from.p,joint.position,blend);targetRotation.copy(joint.quaternion);joint.quaternion.copy(from.q).slerp(targetRotation,blend);}}
    else{
      if(starting)beginInertia(transitionLength*1.2);
      for(const[name,joint]of entries){
        const item=inertia.get(name);
        if(item.t1>0){const angle=decay(item.x0,item.v0,item.t1,transitionAge);if(angle>0)joint.quaternion.premultiply(offsetQ.setFromAxisAngle(item.axis,angle));else item.t1=0;}
        if(item.dt1>0){const distance=decay(item.d0,item.dv,item.dt1,transitionAge);if(distance>0)joint.position.addScaledVector(item.dir,distance);else item.dt1=0;}
      }
    }
    for(const[name,joint]of entries){const was=rendered.get(name);was.pp.copy(was.p);was.pq.copy(was.q);was.p.copy(joint.position);was.q.copy(joint.quaternion);}
    renderedDt=Math.max(dt,1/240);
    renderedSupport=posedSupport.map((v,i)=>outgoingSupport[i]+(v-outgoingSupport[i])*blend);
    for(const[k,v]of Object.entries(state.motion||{}))if(Number.isFinite(v)){if(options.motionOnly&&(k.startsWith('Mouth')||k.startsWith('EyeOpen')))smooth[k]=v;else soften(k,v,22,dt);}
    const expression=state.expression||'neutral',sleep=action==='sleep'||state.phase==='sleeping',yawning=action==='yawn'?pulse(t,.40,1.0,2.35,3.3):0;
    const happy=['amused','happy','proud','affectionate','excited'].includes(expression)||action==='pet'||action==='sit_giggle',surprised=expression==='surprised'||action==='fall'&&t<.55,sad=expression==='concerned',sleepy=sleep||expression==='sleepy'||yawning>.1;
    const leftOpen=clamp(sleep?.065:(smooth.EyeOpenLeft??.92),.015,1.15),rightOpen=clamp(sleep?.065:(smooth.EyeOpenRight??smooth.EyeOpenLeft??.92),.015,1.15),eyeMood=sleepy?.36:action==='sit_giggle'?.36:happy?.88:surprised?1.10:1;
    const mouthOpen=clamp(Math.max(smooth.MouthOpen||0,yawning*.70,surprised?.20:0),0,1),smile=soften('smile',sad?-.25:happy?.90:.08,7,dt),gazeX=soften('gazeX',clamp(state.gaze?.[0]||0,-1,1),8,dt),gazeY=soften('gazeY',clamp(state.gaze?.[1]||0,-1,1),8,dt),browLift=soften('browLift',surprised?.85:sad?.12:happy?.25:0,8,dt),browTilt=soften('browTilt',expression==='curious'?.15:sad?-.12:0,8,dt);
    if(face.setExpression)face.setExpression({leftOpen:leftOpen*eyeMood,rightOpen:rightOpen*eyeMood,mouthOpen,smile,surprised,sad,sleepy,gazeX,gazeY,browLift,browTilt,expression});
    else{
      (face.eyes||[]).forEach((e,i)=>{const b=faceBind.get(e),open=(i===0?leftOpen:rightOpen)*eyeMood;e.scale.copy(b.s);e.scale.y*=open;const lash=face.lashes?.[i];if(lash){const lb=faceBind.get(lash);lash.position.copy(lb.p);lash.position.y-=(1-open)*.027;lash.scale.copy(lb.s);lash.scale.y*=.25+.75*open;}});
      for(const e of face.irises||[]){const b=faceBind.get(e);e.position.copy(b.p);e.position.x+=gazeX*.008;e.position.y+=gazeY*.005;}(face.brows||[]).forEach((e,i)=>{const b=faceBind.get(e);e.position.copy(b.p);e.position.y+=browLift*.065;e.quaternion.copy(b.q);e.rotateZ((i===0?-1:1)*browTilt);});face.mouth.scale.set(happy?.045:.041,Math.max(.006,mouthOpen*.045),.006);face.lip.visible=mouthOpen<.18;face.lip.scale.y=sad?-.65:happy?1.7:.75;
    }
    for(const e of face.cheeks||[])e.material.opacity=happy?.42:.17;stars.visible=expression==='excited'||expression==='proud';stars.rotation.z=Math.sin(t*1.8)*.065;hearts.visible=expression==='affectionate'||action==='pet'||action==='sit_giggle';hearts.children.forEach((h,i)=>{const f=(t*.44+i*.33)%1;h.position.set((i-1)*.17+Math.sin(t+i)*.018,.31+f*.30,.03);h.scale.setScalar(.47*Math.pow(Math.sin(Math.PI*f),.7));h.rotation.z=Math.sin(t+i)*.08;});
    if(!lying&&action!=='climb'){head.rotation.x+=clamp(smooth.FaceAngleY||0,-18,18)*Math.PI/180;head.rotation.y+=clamp(smooth.FaceAngleX||0,-24,24)*Math.PI/180+gazeX*.10;head.rotation.z+=clamp(smooth.FaceAngleZ||0,-15,15)*Math.PI/180;if(state.phase==='listening'){head.rotation.z-=.025;spine.rotation.x-=.012;}}
    instrument.rotation.z+=state.phase==='processing'?Math.sin(t*3)*.11:state.phase==='listening'?gazeX*.09:0;mats.glow.emissiveIntensity=sleep?.18:.45+mouthOpen*.45+(state.phase==='processing'?.20:0);
    const wantedYaw=locomotion?(state.facing||1)*Math.PI*.42:action==='climb'?Math.PI*.95:0;if(legacy){root.rotation.y+=(wantedYaw-root.rotation.y)*(1-Math.exp(-dt*6));rootYawVelocity=0;}else if(state.snapPose){root.rotation.y=wantedYaw;rootYawVelocity=0;}else{const steps=Math.max(1,Math.ceil(dt/.012)),h=dt/steps;for(let i=0;i<steps;i++){rootYawVelocity+=(110*(wantedYaw-root.rotation.y)-21*rootYawVelocity)*h;root.rotation.y+=rootYawVelocity*h;}}const yawVelocity=dt>0?clamp((root.rotation.y-lastRootYaw)/dt,-4,4):0;lastRootYaw=root.rotation.y;
    const carrySway=clamp(state.sway||0,-1,1),drift=clamp((state.velocity?.[0]||0)/700,-1,1);if(action==='held'){hips.rotation.z+=carrySway*.18;head.rotation.z-=carrySway*.065;}
    spring((action==='fall'?.055*(state.fallSpeed||0):0)+(action==='walk'?.017*Math.sin(TAU*phase):0),-carrySway*.12-drift*.045-yawVelocity*.025,dt);
    for(const[name,weight,offset]of[['HairFrontL',.65,.3],['HairFrontR',.78,1.4],['HairSideL',1,2.1],['HairSideR',.92,3.4],['HairBack',.70,4.1]])if(joints[name]){joints[name].rotation.x+=secondary.x*weight+.004*Math.sin(t*2+offset);joints[name].rotation.z+=secondary.z*weight;}
    for(const[name,sign]of[['JacketHemL',-1],['JacketHemR',1]])if(joints[name]){joints[name].rotation.x+=secondary.x*.40;joints[name].rotation.z+=secondary.z*.32+sign*.005*Math.sin(t*2.1);}
    return state.floorRest||action==='floor_sit'?.96:sitting?.755:lying?.955:.971;
  }
  const contactResult=new T.Vector3(),contactTemp=new T.Vector3();
  function contactPoint(){
    root.updateMatrixWorld(true);
    let feet=Infinity;
    // A sole has a flat base, a square toe and a raised instep. Sample its
    // bottom outline rather than treating the ankle joint as floor contact.
    for(const side of['L','R'])for(const[x,z]of[[-.12,-.14],[.12,-.14],[-.12,.31],[.12,.31],[0,.32]]){
      contactTemp.set(x,-.316,z).applyMatrix4(joints[`Ankle${side}`].matrixWorld);feet=Math.min(feet,contactTemp.y);
    }
    const seat=contactTemp.set(0,-.274,0).applyMatrix4(hips.matrixWorld).y;
    const elbow=contactTemp.set(0,0,0).applyMatrix4(joints.ElbowL.matrixWorld).y-.14;
    const hipSide=contactTemp.set(-.32,0,0).applyMatrix4(hips.matrixWorld).y;
    const lying=Math.min(feet,elbow,hipSide);
    // Horizontal position is deliberately the support origin, so alternating
    // planted feet do not make the transparent desktop window jitter sideways.
    return contactResult.set(0,feet*renderedSupport[0]+seat*renderedSupport[1]+lying*renderedSupport[2],0);
  }
  function animations(){
    const animations=[];for(const action of clips){const duration=durations[action]||4,tracks=[],data={},times=[];for(const[name]of entries)data[name]={p:[],q:[]};const samples=Math.ceil(duration*30);
      for(let frame=0;frame<=samples;frame++){const t=duration*frame/samples;times.push(t);pose(action,t,false,{baking:true});for(const[name,n]of entries){data[name].p.push(...n.position);data[name].q.push(...n.quaternion);}}
      for(const[name,d]of Object.entries(data)){tracks.push(new T.VectorKeyframeTrack(`${name}.position`,times,d.p));tracks.push(new T.QuaternionKeyframeTrack(`${name}.quaternion`,times,d.q));}animations.push(new T.AnimationClip(action,duration,tracks).optimize());
    }reset();return animations;
  }
  reset();return{root,joints,face,pose,update,animations,contactPoint,palette:c,materials:mats,gaitPhase:()=>gaitPhase};
}
