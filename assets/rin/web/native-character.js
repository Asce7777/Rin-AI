/* Full-resolution imported Rin, retargeted to the existing desktop director.
   The geometry-free source rig keeps all gestures and their transition rules
   in one place. No replacement body or texture downsampling is performed. */
import * as T from 'three';
import {GLTFLoader} from './vendor/examples/jsm/loaders/GLTFLoader.js';
import {createRin,clips} from './character.js';
import {attachFace} from './native-face.js';
import {createLivingRig} from './native-life.js';
import {createCompanion} from './native-companion.js';
export {clips};
export const MODEL_URL='../blender/face-v2/rin-face-v2.glb';
const clamp=T.MathUtils.clamp;
export async function createNativeRin(options={}){
  const responseSpec=await fetch('../design/runtime-model.json');
  if(!responseSpec.ok)throw new Error('Rin runtime model configuration is missing');
  const current=await responseSpec.json(),modern=options.quality!=='master';
  const modelUrl=modern?current.url:MODEL_URL;
  const loaded=await new GLTFLoader().loadAsync(modelUrl);
  const root=new T.Group();root.name='Rin_Native';root.add(loaded.scene);root.scale.setScalar(2);
  root.updateMatrixWorld(true);
  const bones={},materials={},meshes=[];
  loaded.scene.traverse(o=>{
    if(o.isBone)bones[o.name]=o;
    if(o.isMesh){meshes.push(o);o.frustumCulled=false;o.castShadow=o.receiveShadow=true;const list=Array.isArray(o.material)?o.material:[o.material];for(const m of list)materials[m.name]=m;}
  });
  for(const name of ['Hips','Spine','Chest','Head','UpperArmL','ForearmL','FootL','ThighR','ShinR'])if(!bones[name])throw new Error('Rin model missing joint '+name);
  const faceMaterial=Object.values(materials).find(m=>m.name.startsWith('Rin_Face_'));
  if(!faceMaterial?.emissiveMap)throw new Error('Rin face texture is missing');
  const face=attachFace(faceMaterial,{modern,meshes}),driver=createRin({}, {motionOnly:true});
  for(const m of Object.values(materials))if(m!==faceMaterial&&!current.preserve_source_detail){
    m.onBeforeCompile=shader=>{shader.fragmentShader=shader.fragmentShader.replace('#include <roughnessmap_fragment>',T.ShaderChunk.roughnessmap_fragment+'\nroughnessFactor = max(roughnessFactor, 0.64);');};
    m.customProgramCacheKey=()=> 'rin-cloth-v3';
  }
  // A few dark iris/lash triangles were assigned to the original atlas by
  // the art pass. Share the live face material so they cannot remain open
  // during a blink. The offline manifest is tied to this exact GLB version.
  if(!modern){
  const response=await fetch('../design/native-face-surface.json');
  if(!response.ok)throw new Error('Rin facial surface manifest is missing');
  const surface=await response.json();
  const body=meshes.find(m=>m.material.name==='Rin_Original8K_SoftNormals');
  if(!body||body.geometry.index.count!==surface.body_index_count)throw new Error('Rin facial surface manifest does not match the model');
  const promoted=new Set(surface.promoted_triangles),originalIndex=body.geometry.index.array;
  const indices=new originalIndex.constructor(originalIndex.length);let cursor=0;
  for(let i=0;i<originalIndex.length;i+=3)if(!promoted.has(i/3)){indices[cursor++]=originalIndex[i];indices[cursor++]=originalIndex[i+1];indices[cursor++]=originalIndex[i+2];}
  const boundary=cursor;
  for(const triangle of promoted){for(let k=0;k<3;k++)indices[cursor++]=originalIndex[triangle*3+k];}
  body.geometry.setIndex(new T.BufferAttribute(indices,1));body.geometry.clearGroups();
  body.geometry.addGroup(0,boundary,0);body.geometry.addGroup(boundary,indices.length-boundary,1);
  body.material=[body.material,faceMaterial];
  }
  driver.root.updateMatrixWorld(true);
  // The original choreography named sides from the viewer; Blender uses the
  // character's anatomical sides. Swap limb names at this boundary.
  const pairs={Hips:'Hips',Spine:'Spine',Chest:'Spine',Neck:'Neck',Head:'Head',ShoulderL:'Spine',ShoulderR:'Spine',UpperArmL:'ShoulderR',ForearmL:'ElbowR',HandL:'WristR',UpperArmR:'ShoulderL',ForearmR:'ElbowL',HandR:'WristL',ThighL:'HipR',ShinL:'KneeR',FootL:'AnkleR',ToesL:'AnkleR',ThighR:'HipL',ShinR:'KneeL',FootR:'AnkleL',ToesR:'AnkleL'};
  const bind=new Map(),oldBind=new Map(),corrections={};
  for(const [name,bone] of Object.entries(bones))bind.set(name,{p:bone.position.clone(),q:bone.quaternion.clone(),world:bone.getWorldQuaternion(new T.Quaternion()),worldP:root.worldToLocal(bone.getWorldPosition(new T.Vector3()))});
  for(const [name,bone] of Object.entries(driver.joints))oldBind.set(name,{inverseQ:bone.getWorldQuaternion(new T.Quaternion()).invert(),p:bone.getWorldPosition(new T.Vector3())});
  const life=createLivingRig(bones,bind);
  // The imported neutral pose has arms held away from the body. Bring each
  // chain toward the source rig's downward rest direction before animating.
  for(const side of ['L','R']){
    const direction=bind.get('Forearm'+side).worldP.clone().sub(bind.get('UpperArm'+side).worldP).normalize();
    corrections[side]=new T.Quaternion().slerp(new T.Quaternion().setFromUnitVectors(direction,new T.Vector3(0,-1,0)),.65);
  }
  const ordered=[];loaded.scene.traverse(o=>{if(o.isBone)ordered.push(o);});
  const skeletons=[...new Set(meshes.map(m=>m.skeleton))];
  const q=new T.Quaternion(),parentQ=new T.Quaternion(),rootQ=new T.Quaternion(),point=new T.Vector3(),delta=new T.Vector3(),scale=new T.Vector3();
  const secondaryQ=new T.Quaternion(),axisX=new T.Vector3(1,0,0),axisZ=new T.Vector3(0,0,1);
  const secondary={x:0,z:0,vx:0,vz:0,lastVelocity:0};
  const ikTarget=new T.Vector3(),ikHip=new T.Vector3(),ikKnee=new T.Vector3(),ikAxis=new T.Vector3(),ikPole=new T.Vector3(),ikUpper=new T.Vector3(),ikLower=new T.Vector3(),restDirection=new T.Vector3();
  const ikEndQ=new T.Quaternion(),ikWorldQ=new T.Quaternion(),ikParentQ=new T.Quaternion();
  const legData={};
  let ikWeight=1;
  const ikMapped=new Map(['ThighL','ShinL','FootL','ThighR','ShinR','FootR'].map(name=>[name,new T.Quaternion()]));
  for(const [side,oldSide]of [['L','R'],['R','L']]){
    const upper=bind.get('Thigh'+side),lower=bind.get('Shin'+side),end=bind.get('Foot'+side);
    legData[side]={oldSide,a:upper.worldP.distanceTo(lower.worldP)*2,b:lower.worldP.distanceTo(end.worldP)*2,offset:end.worldP.clone().multiplyScalar(2).sub(oldBind.get('Ankle'+oldSide).p),plant:false,anchorX:0,anchorZ:0,correctionX:0,correctionZ:0,lastDesktopX:null};
  }
  function orient(bone,direction,rest){
    ikWorldQ.setFromUnitVectors(rest,direction).multiply(bind.get(bone.name).world);
    bone.parent.matrixWorld.decompose(point,ikParentQ,scale);ikParentQ.invert();bone.quaternion.copy(ikParentQ.multiply(ikWorldQ));
    bone.updateMatrix();bone.matrixWorld.multiplyMatrices(bone.parent.matrixWorld,bone.matrix);
  }
  function plantedLegs(state,dt){
    // Solve with Rin's actual segment lengths. Copying the prototype's knee
    // angles left a proportion mismatch and vertical pumping at each step.
    for(const side of ['L','R']){
      const data=legData[side],upper=bones['Thigh'+side],lower=bones['Shin'+side],end=bones['Foot'+side],old=driver.joints['Ankle'+data.oldSide];
      old.matrixWorld.decompose(ikTarget,ikEndQ,scale);
      ikEndQ.multiply(oldBind.get('Ankle'+data.oldSide).inverseQ).multiply(bind.get('Foot'+side).world).premultiply(rootQ);
      delta.copy(data.offset).applyQuaternion(driver.root.quaternion);ikTarget.add(delta).multiplyScalar(.5).applyMatrix4(root.matrixWorld);
      // During stance the boot stays at a fixed desktop point while the
      // window travels past it. Release that lock smoothly into the swing.
      const travelling=(action==='walk'||action==='run')&&state.travelling!==false&&Array.isArray(state.position);
      const desktopX=travelling?state.position[0]*4.1/(state.bodyHeight||440):0;
      const phase=(driver.gaitPhase()+(side==='L'?.5:0))%1;
      if(data.lastDesktopX!==null&&Math.abs(desktopX-data.lastDesktopX)>1.2)data.plant=false;
      if(travelling&&phase<(action==='run'?.38:.62)){
        if(!data.plant){data.anchorX=ikTarget.x+desktopX+data.correctionX;data.anchorZ=ikTarget.z+data.correctionZ;data.plant=true;}
        data.correctionX=data.anchorX-desktopX-ikTarget.x;data.correctionZ=data.anchorZ-ikTarget.z;
      }else{
        data.plant=false;const decay=Math.exp(-dt/.10);data.correctionX*=decay;data.correctionZ*=decay;
      }
      data.lastDesktopX=travelling?desktopX:null;
      ikTarget.x+=data.correctionX;ikTarget.z+=data.correctionZ;
      ikHip.setFromMatrixPosition(upper.matrixWorld);ikAxis.copy(ikTarget).sub(ikHip);
      const d=clamp(ikAxis.length(),Math.abs(data.a-data.b)+.0001,data.a+data.b-.0001);ikAxis.normalize();
      const along=(data.a*data.a-data.b*data.b+d*d)/(2*d),height=Math.sqrt(Math.max(0,data.a*data.a-along*along));
      ikPole.set(0,0,1).applyQuaternion(driver.root.quaternion).applyQuaternion(rootQ);ikPole.addScaledVector(ikAxis,-ikPole.dot(ikAxis)).normalize();
      ikKnee.copy(ikHip).addScaledVector(ikAxis,along).addScaledVector(ikPole,height);
      ikUpper.copy(ikKnee).sub(ikHip).normalize();ikLower.copy(ikTarget).sub(ikKnee).normalize();
      restDirection.copy(bind.get('Shin'+side).worldP).sub(bind.get('Thigh'+side).worldP).normalize();orient(upper,ikUpper,restDirection);
      lower.updateMatrix();lower.matrixWorld.multiplyMatrices(upper.matrixWorld,lower.matrix);
      restDirection.copy(bind.get('Foot'+side).worldP).sub(bind.get('Shin'+side).worldP).normalize();orient(lower,ikLower,restDirection);
      lower.matrixWorld.decompose(point,ikParentQ,scale);end.quaternion.copy(ikParentQ.invert().multiply(ikEndQ));end.updateMatrix();end.matrixWorld.multiplyMatrices(lower.matrixWorld,end.matrix);
    }
  }
  const waveNames=['UpperArmL','ForearmL','HandL'],waveTracks=new Map();
  for(const track of loaded.animations.find(a=>a.name==='Wave')?.tracks||[]){
    const name=track.name.replace(/\.quaternion$/,'');
    if(waveNames.includes(name)&&track.name.endsWith('.quaternion'))waveTracks.set(name,track.createInterpolant(new Float32Array(4)));
  }
  const wavePrevious=new Map(waveNames.map(name=>[name,bones[name].quaternion.clone()]));
  const waveOutgoing=new Map(waveNames.map(name=>[name,bones[name].quaternion.clone()]));
  let wasWaving=false,waveExit=1;
  const contact=new T.Vector3(),temp=new T.Vector3();
  const contactSamples={feet:[],seat:[],side:[]};
  let handSamples=[];
  // Skin a bounded set of actual sole/pelvis vertices, not every dense vertex
  // on every frame. The points continue following the real skin weights.
  for(const mesh of meshes){mesh.skeleton.update();const p=mesh.geometry.attributes.position;for(let i=0;i<p.count;i+=19){
    mesh.getVertexPosition(i,temp);temp.applyMatrix4(mesh.matrixWorld);root.worldToLocal(temp);
    const v=temp;
    if(v.y<.018)contactSamples.feet.push([mesh,i]);
    if(v.y>.78&&v.y<.90&&Math.abs(v.x)<.13&&v.z<.015)contactSamples.seat.push([mesh,i]);
    if(v.y>.77&&v.y<.92&&v.x<-.12)contactSamples.side.push([mesh,i]);
    if(v.y>.80&&v.y<.87&&Math.abs(v.x)>.30)handSamples.push([mesh,i,bones[v.x>0?'HandL':'HandR']]);
  }}
  {const stride=Math.max(1,Math.ceil(handSamples.length/24));handSamples=handSamples.filter((_,i)=>i%stride===0);}
  for(const key of Object.keys(contactSamples)){const a=contactSamples[key],stride=Math.max(1,Math.ceil(a.length/32));contactSamples[key]=a.filter((_,i)=>i%stride===0);}
  for(const [key,samples]of Object.entries(contactSamples))if(!samples.length)throw new Error('Rin has no '+key+' support samples');
  let action='idle',elapsed=0,support=[1,0,0];
  // Where her soles rest when she stands, and how much of a jump is in progress (1 during a hop
  // or a celebratory bounce, fading out after it): see contactPoint.
  let groundY=null,jump=0;
  // Her companion is a separate small model. She loads and animates without it if it is missing.
  let companion=null;
  if(modern&&current.companion&&options.companion!==false){
    try{companion=await createCompanion(current.companion,{root,bones});}
    catch(error){console.warn('Rin companion unavailable: '+error);}
  }
  // A soft patch of shade under whatever is holding her up, so she sits on the desktop
  // instead of floating in front of it. It is a flat card behind her, never part of her.
  const shade=(()=>{
    const canvas=document.createElement('canvas');canvas.width=256;canvas.height=64;
    const context=canvas.getContext('2d'),fade=context.createRadialGradient(128,32,0,128,32,128);
    fade.addColorStop(0,'rgba(0,0,0,1)');fade.addColorStop(.45,'rgba(0,0,0,.55)');fade.addColorStop(1,'rgba(0,0,0,0)');
    context.setTransform(1,0,0,.25,0,24);context.fillStyle=fade;context.fillRect(0,-96,256,256);
    const mesh=new T.Mesh(new T.PlaneGeometry(1,.25),new T.MeshBasicMaterial({map:new T.CanvasTexture(canvas),transparent:true,depthWrite:false,opacity:0,toneMapped:false}));
    mesh.name='Rin_ContactShade';mesh.renderOrder=-1;mesh.frustumCulled=false;root.add(mesh);return mesh;
  })();
  const shadePoint=new T.Vector3();let shadeOpacity=0;
  function retarget(){
    driver.root.updateMatrixWorld(true);
    // Keep root yaw in the world delta. Applying it to the wrapper as well
    // would turn the imported model twice.
    root.updateMatrixWorld(true);root.matrixWorld.decompose(point,rootQ,scale);
    for(const bone of ordered){
      const name=bone.name,old=driver.joints[pairs[name]],base=bind.get(name);
      bone.position.copy(base.p);
      if(!old){bone.quaternion.copy(base.q);bone.updateMatrix();bone.matrixWorld.multiplyMatrices(bone.parent.matrixWorld,bone.matrix);continue;}
      old.matrixWorld.decompose(point,q,scale);q.multiply(oldBind.get(pairs[name]).inverseQ);
      const side=/^(UpperArm|Forearm|Hand)(L|R)$/.exec(name)?.[2];
      if(side)q.multiply(corrections[side]);
      q.multiply(base.world);
      q.premultiply(rootQ);
      bone.parent.matrixWorld.decompose(point,parentQ,scale);parentQ.invert();bone.quaternion.copy(parentQ.multiply(q));
      if(name==='Hips'){
        delta.copy(old.getWorldPosition(point)).sub(oldBind.get('Hips').p).multiplyScalar(.5);
        point.copy(base.worldP).add(delta);root.localToWorld(point);bone.position.copy(bone.parent.worldToLocal(point));
      }
      bone.updateMatrix();bone.matrixWorld.multiplyMatrices(bone.parent.matrixWorld,bone.matrix);
    }
  }
  function update(state,dt){
    action=clips.includes(state.action)?state.action:'idle';elapsed=state.elapsed||0;
    jump=action==='hop'||action==='celebrate'?1:state.snapPose?0:jump*Math.exp(-Math.max(0,dt)/.10);
    driver.update({...state,action},dt);retarget();
    const ikWanted=['idle','walk','run','wave','peek','pet','shrug','reach','stretch','yawn','celebrate','dance','hop'].includes(action)?1:0;
    ikWeight=state.snapPose?ikWanted:ikWeight+(ikWanted-ikWeight)*(1-Math.exp(-dt/ .16));
    if(modern&&ikWeight>.001){
      for(const [name,mapped]of ikMapped)mapped.copy(bones[name].quaternion);
      plantedLegs(state,dt);
      if(ikWeight<.999)for(const [name,mapped]of ikMapped){q.copy(bones[name].quaternion);bones[name].quaternion.copy(mapped).slerp(q,ikWeight);}
    }
    // Use the arm motion authored for this particular jacket/skeleton. The
    // supporting body still comes from the desktop director, including seated
    // and lying variants. The clip curves keep the waving elbow bent upward.
    const waving=['wave','sit_wave','lie_wave'].includes(action),fade=x=>{x=clamp(x,0,1);return x*x*(3-2*x);};
    if(wasWaving&&!waving){waveExit=0;for(const name of waveNames)waveOutgoing.get(name).copy(wavePrevious.get(name));}
    if(waving){const weight=fade(elapsed/.45)*fade((4-elapsed)/.45);for(const name of waveNames){const track=waveTracks.get(name);if(track){q.fromArray(track.evaluate(clamp(elapsed*.75,0,3)));bones[name].quaternion.slerp(q,weight);}}}
    else if(waveExit<.35){waveExit+=dt;for(const name of waveNames){q.copy(bones[name].quaternion);bones[name].quaternion.copy(waveOutgoing.get(name)).slerp(q,state.snapPose?1:fade(waveExit/.35));}}
    wasWaving=waving;for(const name of waveNames)wavePrevious.get(name).copy(bones[name].quaternion);
    if(modern&&current.preserve_source_detail){
      root.updateMatrixWorld(true);life.update({...state,action},dt,driver);
    }else if(modern){
      const velocity=clamp((state.velocity?.[0]||0)/Math.max(180,state.bodyHeight||440),-2,2);
      const acceleration=clamp((velocity-secondary.lastVelocity)/Math.max(.008,dt),-5,5);secondary.lastVelocity=velocity;
      const targetX=(action==='walk'?.018*Math.sin(elapsed*6):.003*Math.sin(elapsed*1.6))-.009*acceleration;
      const targetZ=-.018*velocity-.015*clamp(state.sway||0,-1,1);
      const count=Math.max(1,Math.ceil(dt/.012)),h=dt/count;
      for(let i=0;i<count;i++){secondary.vx+=(90*(targetX-secondary.x)-19*secondary.vx)*h;secondary.vz+=(90*(targetZ-secondary.z)-19*secondary.vz)*h;secondary.x+=secondary.vx*h;secondary.z+=secondary.vz*h;}
      for(const [name,amount]of [['HairSwayL',1],['HairSwayR',.9],['HairSwayBack',.7],['JacketHemL',.55],['JacketHemR',.55]]){
        const bone=bones[name],base=bind.get(name);if(!bone)continue;
        q.setFromAxisAngle(axisX,clamp(secondary.x*amount,-.09,.09));secondaryQ.setFromAxisAngle(axisZ,clamp(secondary.z*amount,-.09,.09));q.multiply(secondaryQ);
        secondaryQ.copy(base.world).invert().multiply(q).multiply(base.world);
        bone.quaternion.copy(base.q).multiply(secondaryQ);
      }
    }
    root.updateMatrixWorld(true);for(const skeleton of skeletons)skeleton.update();
    face.setExpression(driver.face.values,state.motion||{});
    const wanted=action.startsWith('lie')||action==='sleep'?[0,0,1]:action.startsWith('sit')||action==='inspect'||action==='floor_sit'?[0,1,0]:[1,0,0];
    if(action==='land'){const f=clamp((elapsed-.22)/.46,0,1);wanted[0]=1-f;wanted[state.landingPose==='lie'?2:1]=f;}
    const a=state.snapPose?1:1-Math.exp(-Math.max(0,dt)*8);support=support.map((v,i)=>v+(wanted[i]-v)*a);
    companion?.update({...state,action},dt);
    if(modern){
      const airborne=action==='fall'||action==='held'||state.grounded===false,wide=support[2]>.5?1.75:support[1]>.5?.74:.62;
      shadeOpacity=state.snapPose?(airborne?0:.20):shadeOpacity+((airborne?0:.20)-shadeOpacity)*(1-Math.exp(-Math.max(0,dt)*9));
      root.worldToLocal(shadePoint.copy(contactPoint()));bones.Hips.getWorldPosition(point);root.worldToLocal(point);
      // Keep the card facing the viewer and behind her even when the workshop turns her.
      const turn=root.rotation.y;shade.rotation.y=-turn;shade.position.set(point.x+.22*Math.sin(-turn),shadePoint.y+.012,-.22*Math.cos(turn));shade.scale.set(shade.scale.x+(wide-shade.scale.x)*(state.snapPose?1:a),1,1);shade.material.opacity=shadeOpacity;
    }
  }
  function minimum(samples){let y=Infinity;for(const [mesh,index]of samples){mesh.getVertexPosition(index,temp);temp.applyMatrix4(mesh.matrixWorld);y=Math.min(y,temp.y);}return y;}
  function contactPoint(){
    // The host keeps this point on whatever holds her up. While she jumps that is the ground she
    // left, not her soles: following them would lower her window by exactly the height of the
    // jump, and she would never be seen to leave the ground.
    const soles=minimum(contactSamples.feet),feet=groundY===null?soles:soles+(Math.min(soles,groundY)-soles)*jump;
    const seat=minimum(contactSamples.seat),side=Math.min(minimum(contactSamples.side),soles);
    return contact.set(0,feet*support[0]+seat*support[1]+side*support[2],0);
  }
  function diagnostics(){
    const sample=[];for(const name of ['Hips','Head','HandL','HandR','FootL','FootR'])sample.push(...bones[name].getWorldPosition(point));
    const vertices=[];for(const mesh of meshes){for(let i=0;i<mesh.geometry.attributes.position.count;i+=Math.max(1,Math.floor(mesh.geometry.attributes.position.count/25))){mesh.getVertexPosition(i,point);point.applyMatrix4(mesh.matrixWorld);vertices.push(...point);}}
    const textures=new Set();for(const m of Object.values(materials))for(const name of ['map','normalMap','roughnessMap','metalnessMap','emissiveMap'])if(m[name])textures.add(m[name]);
    const textureBytes=[...textures].reduce((n,t)=>n+(t.image?.width||0)*(t.image?.height||0)*4*4/3,0);
    const geometryBytes=meshes.reduce((sum,m)=>sum+Object.values(m.geometry.attributes).reduce((n,a)=>n+a.array.byteLength,0)+m.geometry.index.array.byteLength+Object.values(m.geometry.morphAttributes).flat().reduce((n,a)=>n+a.array.byteLength,0),0);
    const handVertices=[];for(const [mesh,index,hand]of handSamples){mesh.getVertexPosition(index,point);point.applyMatrix4(mesh.matrixWorld);hand.worldToLocal(point);handVertices.push(...point);}
    const bodyRotations={};for(const name of ['Hips','Chest','Head','UpperArmL','UpperArmR'])bodyRotations[name]=bones[name].getWorldQuaternion(q).toArray();
    return {model:modern?current.name:'Rin face v2 master',asset:modelUrl,action,elapsed,gaitPhase:driver.gaitPhase(),face:{...face.values},life:life.diagnostics(),companion:companion?.diagnostics()||null,parts:meshes.map(m=>m.name),joints:sample,bodyRotations,handVertices,vertices,finite:[...sample,...vertices,...handVertices,...contactPoint()].every(Number.isFinite),contact:contactPoint().toArray(),triangles:meshes.reduce((n,m)=>n+m.geometry.index.count/3,0),jointCount:Object.keys(bones).length,morphs:meshes.flatMap(m=>Object.keys(m.morphTargetDictionary||{})),estimatedTextureMiB:Math.round(textureBytes/1048576),geometryMiB:Math.round(geometryBytes/104857.6)/10,sourceClips:loaded.animations.map(a=>a.name),actions:[...clips],facialControls:modern?'6 geometry shapes plus live facial material':'runtime material; not GLB morph targets'};
  }
  update({action:'idle',elapsed:0,snapPose:true,motion:{}},1/60);
  groundY=minimum(contactSamples.feet);
  function samplePose(){const out={};for(const[name,bone]of Object.entries(bones))out[name]={p:bone.position.toArray(),q:bone.quaternion.toArray(),s:bone.scale.toArray(),world:bone.getWorldPosition(point).multiplyScalar(.5).toArray()};return out;}
  return {root,bones,materials,face,palette:{},update,contactPoint,diagnostics,samplePose,sourceUrl:modelUrl,sourceClips:loaded.animations,kind:'native'};
}
