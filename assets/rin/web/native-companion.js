/* Rin's floating instrument: follows her with a little lag, looks where she looks,
   and shows what she is doing through its ring and lens.

   The model (scripts/build_rin_companion.py) is in metres with the ring facing +Z, and is
   parented to Rin's root so it shares her scale. Nothing here touches her skeleton. */
import * as T from 'three';
import {GLTFLoader} from './vendor/examples/jsm/loaders/GLTFLoader.js';
const clamp=T.MathUtils.clamp,TAU=Math.PI*2;
const SCALE=1.12;                 // about the size of her head and hair
const SIDE=.52,FORWARD=.16;       // metres beside her head and toward the viewer
const approach=(value,target,rate,dt)=>value+(target-value)*(1-Math.exp(-dt*rate));

function haloTexture(){
  const canvas=document.createElement('canvas');canvas.width=canvas.height=128;
  const context=canvas.getContext('2d'),glow=context.createRadialGradient(64,64,0,64,64,64);
  glow.addColorStop(0,'rgba(190,255,250,1)');glow.addColorStop(.22,'rgba(90,240,228,.55)');glow.addColorStop(.6,'rgba(40,200,200,.12)');glow.addColorStop(1,'rgba(0,160,170,0)');
  context.fillStyle=glow;context.fillRect(0,0,128,128);
  const texture=new T.CanvasTexture(canvas);texture.colorSpace=T.SRGBColorSpace;return texture;
}

export async function createCompanion(spec,rin){
  if(!spec?.url)return null;
  const loaded=await new GLTFLoader().loadAsync(spec.url);
  const model=loaded.scene.getObjectByName('Companion')||loaded.scene;
  const shell=model.getObjectByName('Companion_Shell'),eye=model.getObjectByName('Companion_Eye');
  if(!shell||!eye)throw new Error('Companion model is missing its shell or eye');
  const materials={};model.traverse(o=>{if(o.isMesh){o.frustumCulled=false;for(const m of Array.isArray(o.material)?o.material:[o.material])materials[m.name]=m;}});
  const lens=materials.Companion_Lens,line=materials.Companion_TealLine,amber=materials.Companion_Amber;
  if(!lens)throw new Error('Companion model has no lens material');
  const group=new T.Group();group.name='Rin_Companion';group.add(model);model.scale.setScalar(SCALE);
  // The ring (shell and frame) turns about the vertical axle that carries the eye, like a
  // gyroscope: the eye keeps looking where it is aimed while the ring swings around it.
  const frame=model.getObjectByName('Companion_Frame'),ring=new T.Group();ring.name='Companion_Ring';
  shell.parent.add(ring);ring.add(shell);if(frame)ring.add(frame);
  const halo=new T.Sprite(new T.SpriteMaterial({map:haloTexture(),blending:T.AdditiveBlending,depthWrite:false,transparent:true,opacity:.5}));
  halo.scale.setScalar(.075);halo.position.set(0,0,.034);eye.add(halo);
  rin.root.add(group);

  const position=new T.Vector3(),velocity=new T.Vector3(),target=new T.Vector3(),head=new T.Vector3(),hips=new T.Vector3();
  let time=0,placed=false,yaw=-.45,pitch=0,roll=0,spin=0,glow=1.3,side=1,blink=0,gyro=.5;
  function update(state,dt){
    dt=clamp(Number.isFinite(dt)?dt:0,0,.08);time+=dt;
    const action=state.action||'idle',phase=state.phase||'idle',sleeping=action==='sleep'||phase==='sleeping';
    const lying=action.startsWith('lie')||action==='sleep',moving=action==='walk'||action==='run',airborne=action==='fall'||action==='held';
    rin.root.worldToLocal(rin.bones.Head.getWorldPosition(head));rin.root.worldToLocal(rin.bones.Hips.getWorldPosition(hips));
    // Beside her head when she is still; trailing behind when she travels; settled low while she sleeps.
    // It keeps clear of her arms: across to her other side for a one-armed wave or reach, and
    // up out of the way when both arms go up.
    const oneArm=action.endsWith('wave')||action==='reach'||action==='inspect'||action==='sit_giggle',armsUp=['stretch','yawn','celebrate','dance','shrug','hop','sit_stretch','lie_stretch','climb'].includes(action);
    if(moving&&Number.isFinite(state.facing))side=-Math.sign(state.facing)||side;else if(!moving)side=oneArm?-1:1;
    if(lying)target.set(hips.x+.30,Math.max(head.y,hips.y)+(armsUp?.46:.34),FORWARD);
    else target.set(head.x+side*SIDE*(moving?.88:armsUp?1.2:1),head.y+(moving?.10:airborne?.16:armsUp?.30:.03),FORWARD);
    if(sleeping)target.y-=.10;
    target.y=Math.max(target.y,.22);
    if(!placed||state.snapPose){position.copy(target);velocity.set(0,0,0);placed=true;}
    else{
      // An under-damped follow: it lags, overshoots a touch and settles, like something hovering.
      const stiffness=airborne?46:moving?26:17,drag=2*Math.sqrt(stiffness)*(airborne?.8:.62),steps=Math.max(1,Math.ceil(dt/.012)),h=dt/steps;
      for(let i=0;i<steps;i++){velocity.x+=(stiffness*(target.x-position.x)-drag*velocity.x)*h;velocity.y+=(stiffness*(target.y-position.y)-drag*velocity.y)*h;velocity.z+=(stiffness*(target.z-position.z)-drag*velocity.z)*h;position.addScaledVector(velocity,h);}
    }
    const calm=sleeping?.35:1;
    group.position.set(position.x+.008*calm*Math.sin(time*.83+2),position.y+calm*(.017*Math.sin(time*1.27)+.006*Math.sin(time*2.9+1.3)),position.z);

    const mouth=clamp(state.motion?.MouthOpen||0,0,1),gazeX=clamp(state.gaze?.[0]||0,-1,1),gazeY=clamp(state.gaze?.[1]||0,-1,1);
    // Where the eye points: at her by default, at you while listening or speaking, sweeping while she thinks.
    let wantedYaw=clamp(Math.atan2(head.x-position.x,.85),-.62,.62),wantedPitch=clamp((position.y-head.y)*.9,-.25,.25),wantedSpin=.38,wantedGlow=1.3;
    if(sleeping){wantedYaw*=.5;wantedPitch=.32;wantedSpin=.04;wantedGlow=.25;}
    else if(phase==='processing'){wantedYaw=.42*Math.sin(time*1.9);wantedPitch=.10*Math.sin(time*2.7);wantedSpin=2.6;wantedGlow=1.7+.9*Math.sin(time*7.5);}
    else if(phase==='listening'){wantedYaw=gazeX*.30;wantedPitch=-gazeY*.18;wantedSpin=.75;wantedGlow=1.9;}
    else if(phase==='speaking'||mouth>.04){wantedYaw=gazeX*.22;wantedPitch=-.04-mouth*.10;wantedSpin=.6;wantedGlow=1.5+mouth*2.4;}
    else if(moving){wantedYaw=clamp(-side*.35,-.5,.5);wantedSpin=1.1;}
    // Up and about while her voice session only waits for its wake word: the lens stays low,
    // so a glance tells you she is not listening yet.
    if(state.offDuty&&!sleeping){wantedGlow=Math.min(wantedGlow,.5);wantedSpin*=.6;}
    yaw=approach(yaw,wantedYaw,sleeping?2:5.5,dt);pitch=approach(pitch,wantedPitch,5.5,dt);
    roll=approach(roll,clamp(-velocity.x*.55,-.40,.40),7,dt);
    spin=approach(spin,wantedSpin,2.2,dt);glow=approach(glow,wantedGlow,phase==='speaking'||mouth>.04?26:6,dt);
    if(state.snapPose){yaw=wantedYaw;pitch=wantedPitch;roll=0;spin=wantedSpin;glow=wantedGlow;}
    group.rotation.set(pitch+clamp(-velocity.y*.25,-.2,.2),yaw,roll,'YXZ');
    // Idle: the ring sways lazily off-axis. Thinking: it spins right round. Listening or
    // speaking: it squares up behind the eye, which is looking at you.
    if(phase==='processing'&&!sleeping)gyro=(gyro+spin*1.5*dt)%TAU;
    else{const facing=phase==='listening'||phase==='speaking'||mouth>.04,rest=sleeping?.15:facing?.10*Math.sin(time*.9):.62*Math.sin(time*.43)+.14*Math.sin(time*1.31);
      let turn=((gyro+Math.PI)%TAU+TAU)%TAU-Math.PI;turn=approach(turn,rest,facing?4:1.6,dt);gyro=turn;}
    if(state.snapPose)gyro=phase==='processing'?gyro:.5;
    ring.rotation.y=gyro;shell.rotation.z=(shell.rotation.z+spin*.12*dt)%TAU;
    lens.emissiveIntensity=Math.max(.15,glow);
    if(line)line.emissiveIntensity=.45+.35*glow;
    blink=phase==='processing'?.5+.5*Math.sin(time*9):1;
    if(amber)amber.emissiveIntensity=sleeping?.3:.7+1.0*blink;
    halo.material.opacity=clamp(.08+.16*glow,0,.8);halo.scale.setScalar(.060+.012*glow);
  }
  function diagnostics(){
    return {loaded:true,position:group.position.toArray(),rotation:[group.rotation.x,group.rotation.y,group.rotation.z],spin,gyro,glow:lens.emissiveIntensity,
      finite:[...group.position.toArray(),group.rotation.x,group.rotation.y,group.rotation.z,spin,gyro,glow].every(Number.isFinite),parts:Object.keys(materials).sort()};
  }
  return {group,update,diagnostics};
}
