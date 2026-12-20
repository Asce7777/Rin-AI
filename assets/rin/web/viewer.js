import * as T from 'three';
import { GLTFExporter } from './vendor/examples/jsm/exporters/GLTFExporter.js';
import { createRin,clips,palette } from './character.js';
import { createNativeRin } from './native-character.js';
import { AnimationClock } from './animation-clock.js';
const parameters=new URLSearchParams(location.search),workshop=parameters.has('workshop');
// The Control Center's model panel: no desktop host behind it, so the page animates her itself.
const stage=parameters.has('stage');
let faceView=workshop&&parameters.get('view')==='face';
let handView=false;
const renderer=new T.WebGLRenderer({alpha:true,antialias:true,preserveDrawingBuffer:false,powerPreference:'high-performance'});
// Drawn a little above screen resolution: she is small on the desktop, and the extra samples keep hair and trim crisp.
renderer.setPixelRatio(Math.min(2.25,Math.max(1,devicePixelRatio)*1.34));renderer.setClearColor(0,0);renderer.outputColorSpace=T.SRGBColorSpace;
// The neutral curve keeps her painted colours (skin, navy, amber) where a filmic curve washed them toward white.
renderer.toneMapping=parameters.get('tone')==='aces'?T.ACESFilmicToneMapping:T.NeutralToneMapping;renderer.toneMappingExposure=Number(parameters.get('exposure'))||1.0;renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFShadowMap;
let bridge=null,character=null,state={action:'idle',elapsed:0,expression:'neutral',motion:{}},stamp=performance.now(),last=stamp,frameCount=0,statsAt=stamp,previewFrozen=false;
const channelReady=new Promise(resolve=>{if(typeof QWebChannel!=='undefined'&&typeof qt!=='undefined')new QWebChannel(qt.webChannelTransport,ch=>{bridge=ch.objects.bridge;resolve();});else resolve();});
let renderStats={fps:0,draw_calls:0,triangles:0};
const frameCosts=[];
const animationClock=new AnimationClock();let suspended=false,lastAnchor=null,anchorAt=0;
const scene=new T.Scene(),camera=new T.OrthographicCamera(-2.3,2.3,2.05,-2.05,.1,30);camera.position.set(0,1.95,10);camera.lookAt(0,1.95,0);
// A local studio reflection field gives metal, hair and leather a coherent
// response from every viewing angle. It never loads an external HDR image.
const studioCanvas=document.createElement('canvas');studioCanvas.width=512;studioCanvas.height=256;
const studioContext=studioCanvas.getContext('2d'),studioGradient=studioContext.createLinearGradient(0,0,0,256);
studioGradient.addColorStop(0,'#a8b5cf');studioGradient.addColorStop(.48,'#6e6b6a');studioGradient.addColorStop(1,'#4c3d36');studioContext.fillStyle=studioGradient;studioContext.fillRect(0,0,512,256);
for(const[x,y,w,h,color]of[[80,55,76,100,'#fff1d7'],[345,60,48,86,'#b4e5ef'],[220,12,100,35,'#e1e4ef']]){studioContext.fillStyle=color;studioContext.fillRect(x,y,w,h);}
const studioTexture=new T.CanvasTexture(studioCanvas);studioTexture.colorSpace=T.SRGBColorSpace;studioTexture.mapping=T.EquirectangularReflectionMapping;
const studioPmrem=new T.PMREMGenerator(renderer),studioEnvironment=studioPmrem.fromEquirectangular(studioTexture);scene.environment=studioEnvironment.texture;scene.environmentIntensity=.50;studioTexture.dispose();studioPmrem.dispose();
scene.add(new T.HemisphereLight('#f5efff','#b89c8a',1.5));let key=new T.DirectionalLight('#ffe6cd',2.7);key.position.set(-3,5,5);key.target.position.set(0,2,0);scene.add(key.target);key.castShadow=true;key.shadow.mapSize.set(2048,2048);Object.assign(key.shadow.camera,{left:-2.5,right:2.5,top:2.5,bottom:-2.5,near:.1,far:14});key.shadow.intensity=.46;key.shadow.radius=3.5;key.shadow.bias=-.0005;key.shadow.normalBias=.014;scene.add(key);let rim=new T.DirectionalLight('#8acfd4',2.0);rim.position.set(4,3,-2);scene.add(rim);
// A warm kicker from the other side: with the teal rim it gives her the two-tone edge of her palette.
const kicker=new T.DirectionalLight('#ffb878',1.1);kicker.position.set(-4.5,2.2,-2.5);scene.add(kicker);
const container=workshop?document.querySelector('#stage'):document.body;
if(workshop){document.querySelector('#studio').style.display='grid';document.querySelector('#angle').value=Number(parameters.get('angle'))||0;}
if(stage)document.body.classList.add('stage');
container.appendChild(renderer.domElement);
function resize(){const w=container.clientWidth,h=container.clientHeight;renderer.setSize(w,h,false);const zoom=handView?.12:faceView?.24:workshop?Math.max(1,1.15/(w/h)):stage?Math.max(1.04,.86/(w/h)):1,half=2.05*w/h*zoom;camera.position.x=handView?.59:0;camera.position.y=handView?1.81:faceView?3.20:1.95;camera.lookAt(camera.position.x,camera.position.y,0);camera.left=-half;camera.right=half;camera.top=2.05*zoom;camera.bottom=-2.05*zoom;camera.updateProjectionMatrix();}
new ResizeObserver(resize).observe(container);
document.querySelector('#framing').value=faceView?'face':'body';document.querySelector('#framing').onchange=e=>{faceView=e.target.value==='face';handView=e.target.value==='hand';resize();};
function disposeModel(model,object=model.root){const geometries=new Set(),textures=new Set();object.traverse(o=>{if(o.geometry)geometries.add(o.geometry);if(o.isSkinnedMesh)o.skeleton.dispose();});for(const m of Object.values(model.materials)){for(const v of Object.values(m))if(v?.isTexture)textures.add(v);m.dispose();}geometries.forEach(g=>g.dispose());textures.forEach(t=>t.dispose());}
function prepareGeometry(object){
  const g=object.geometry,materials=Array.isArray(object.material)?object.material:[object.material];if(!materials.some(m=>m.map||m.normalMap))g.deleteAttribute('uv');g.normalizeNormals();
  const n=g.attributes.normal;if(n)for(let i=0;i<n.count;i++)if(n.getX(i)**2+n.getY(i)**2+n.getZ(i)**2<.5)n.setXYZ(i,0,1,0);
  if(materials.some(m=>m.normalMap)&&g.attributes.uv&&n){
    if(!g.index)g.setIndex(Array.from({length:g.attributes.position.count},(_,i)=>i));g.computeTangents();
    const tangent=g.attributes.tangent,normal=new T.Vector3(),axis=new T.Vector3(),t=new T.Vector3();
    for(let i=0;i<tangent.count;i++){
      t.fromBufferAttribute(tangent,i);normal.fromBufferAttribute(n,i);t.addScaledVector(normal,-t.dot(normal));
      if(!Number.isFinite(t.lengthSq())||t.lengthSq()<1e-10){axis.set(Math.abs(normal.x)<.8?1:0,Math.abs(normal.x)<.8?0:1,0);t.crossVectors(axis,normal);}
      t.normalize();tangent.setXYZW(i,t.x,t.y,t.z,tangent.getW(i)<0?-1:1);
    }
  }
}
function create(colors){if(character){scene.remove(character.root);disposeModel(character);}character=createRin(colors);character.root.traverse(o=>{if(o.isMesh){const materials=Array.isArray(o.material)?o.material:[o.material];const surface=materials.every(m=>!m.isMeshBasicMaterial&&!m.transparent);o.castShadow=surface;o.receiveShadow=surface;}});scene.add(character.root);}
// Explicit legacy selection is available for regression comparison. A failed
// imported model must never silently present the old prototype as Rin.
if(parameters.get('model')==='prototype')create();
else {
  document.querySelector('#status').textContent='Loading Rin and her full-resolution textures...';
  try{character=await createNativeRin({quality:parameters.get('quality')||'runtime'});scene.add(character.root);
    // Her own shadows: hair on her face, jacket on her shirt, arms across her body. ?shadows=0 turns them off for comparison.
    renderer.shadowMap.enabled=parameters.get('shadows')!=='0';}
  catch(error){document.querySelector('#status').textContent='Rin could not load: '+error;await channelReady;if(bridge)bridge.failed('Rin could not load: '+error);throw error;}
}
resize();
function notify(text){document.querySelector('#status').textContent=text;}
function setPaletteColor(key,color){if(!character.materials[key])return;character.materials[key].color.set(color);character.palette[key]=color;for(const material of Object.values(character.materials))if(material.userData.paletteKey===key)material.color.set(color);if(key==='eyes')character.face.setEyeColor?.(color);if(key==='skin')character.face.setSkinColor?.(color);}
window.rin={
  update(next){state=next;stamp=performance.now();animationClock.receive(next,stamp);},
  suspend(value){suspended=Boolean(value);},
  preview(next){if(workshop){state={...next,snapPose:true};previewFrozen=true;stamp=performance.now();}},
  configure(colors){for(const [key,color] of Object.entries(colors)){setPaletteColor(key,color);}if(workshop)colorControls();},
  diagnostics(){return {...(character.diagnostics?.()||{model:'prototype',action:state.action}),renderStats:{...renderStats},phase:state.phase||'idle'};},
  advanceReview(frame,dt=1/60){if(!workshop)return null;previewFrozen=true;state=frame;character.update(frame,dt);return character.diagnostics();},
  bakeReview(){
    if(!workshop||!character.samplePose)return null;
    previewFrozen=true;const result=[];
    for(const[action,name,duration,speed,loop]of [['idle','Rin_Idle',5.2,0,true],['walk','Rin_Walk',1.10,0,true],['run','Rin_Run',.68,0,true],['wave','Rin_Wave',4,0,false]]){
      // Warm the orientation and secondary springs before recording a cycle.
      for(let i=0;i<240;i++)character.update({action,elapsed:i/60,snapPose:true,bodyHeight:440,velocity:[speed,0],motion:{EyeOpenLeft:.92,EyeOpenRight:.92}},1/60);
      const frames=[],count=Math.round(duration*30);
      for(let i=0;i<=count;i++){const t=duration*i/count;character.update({action,elapsed:t,snapPose:true,bodyHeight:440,velocity:[speed,0],motion:{EyeOpenLeft:.92,EyeOpenRight:.92}},duration/count);frames.push({t,bones:character.samplePose()});}
      result.push({name,action,duration,loop,frames});
    }
    return result;
  },
  capture(background=null){
    renderer.render(scene,camera);
    if(!background)return renderer.domElement.toDataURL('image/png').split(',')[1];
    const canvas=document.createElement('canvas');canvas.width=renderer.domElement.width;canvas.height=renderer.domElement.height;
    const context=canvas.getContext('2d');context.fillStyle=background;context.fillRect(0,0,canvas.width,canvas.height);context.drawImage(renderer.domElement,0,0);
    return canvas.toDataURL('image/png').split(',')[1];
  },
  async export(){
    if(character.kind==='native'){
      if(bridge)bridge.copyNativeModel();
      else{const a=document.createElement('a');a.href=character.sourceUrl;a.download=character.sourceUrl.split('/').pop();a.click();}
      notify('Copied the studio GLB with its body clips and geometry shapes. Live facial materials and desktop gestures run in Rin.');
      return {source:character.sourceUrl,animations:character.sourceClips.map(a=>a.name),runtimeFacialControls:false};
    }
    try{notify('Baking animation clips and exporting...');const exportCharacter=createRin(character.palette),animations=exportCharacter.animations();
      const exportRoot=exportCharacter.root,geometries=[];
      const exportScene=new T.Scene();exportScene.name='Rin Observatory Technician';exportScene.add(exportRoot);
      // glTF skins live at scene roots; their joint hierarchy remains in Rin.
      for(const child of [...exportRoot.children])if(child.isSkinnedMesh)exportScene.add(child);
      exportScene.traverse(o=>{if(o.isMesh){prepareGeometry(o);geometries.push(o.geometry);}});
      let result;try{result=await new GLTFExporter().parseAsync(exportScene,{binary:true,animations,onlyVisible:true});}finally{disposeModel(exportCharacter,exportScene);}
      const bytes=new Uint8Array(result);let b64='';for(let i=0;i<bytes.length;i+=32768)b64+=String.fromCharCode(...bytes.subarray(i,i+32768));
      if(bridge)bridge.saveModel(btoa(b64));else{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([result],{type:'model/gltf-binary'}));a.download='rin-technician.glb';a.click();}
      notify(`Exported Rin with ${animations.length} motion clips.`);return {bytes:result.byteLength,animations:animations.map(a=>a.name)};
    }catch(e){notify(String(e));if(bridge)bridge.failed(String(e));throw e;}
  }
};
await channelReady;
if(bridge){if(character.diagnostics){const d=character.diagnostics();bridge.modelInfo(JSON.stringify({model:d.model,asset:d.asset,facialControls:d.facialControls,triangles:d.triangles}));}bridge.ready();}
for(const name of clips){const b=document.createElement('button');b.textContent=name;b.onclick=()=>{previewFrozen=false;window.rin.update({...state,action:name,elapsed:0});};document.querySelector('#poses').appendChild(b);}
for(const name of ['neutral','attentive','curious','amused','concerned','surprised','sleepy','proud','affectionate','excited']){const b=document.createElement('button');b.textContent=name;b.onclick=()=>{state.expression=name;};document.querySelector('#expressions').appendChild(b);}
function colorControls(){const el=document.querySelector('#colors');el.replaceChildren();if(character.kind==='native'){el.textContent='Studio costume materials, amber eyes and a separate expressive face. Full-detail authoring master preserved.';document.querySelector('#export').textContent='Copy studio GLB';return;}for(const name of ['jacket','lining','trim','hair','teal','eyes']){const label=document.createElement('label');label.textContent=name;const input=document.createElement('input');input.type='color';input.value=character.palette[name];input.oninput=()=>{setPaletteColor(name,input.value);if(bridge)bridge.savePalette(JSON.stringify(character.palette));};label.appendChild(input);el.appendChild(label);}}
colorControls();document.querySelector('#export').onclick=()=>window.rin.export();
window.addEventListener('error',e=>{notify(e.message);if(bridge)bridge.failed(e.message);});window.addEventListener('unhandledrejection',e=>{if(bridge)bridge.failed(String(e.reason));});
animationClock.receive(state,performance.now());
function frame(now){requestAnimationFrame(frame);const dt=Math.min(.08,(now-last)/1000);last=now;if(suspended)return;const started=performance.now(),t=previewFrozen?(state.elapsed||0):animationClock.sample(now);
  if(stage)direct(now,dt);
  character.update({...state,elapsed:t},dt);if(workshop)character.root.rotation.y=Number(document.querySelector('#angle').value)*Math.PI/180;
  if(stage)character.root.rotation.y=turn.angle+.16*Math.sin(now/5200);
  renderer.render(scene,camera);frameCount++;
  if(!workshop&&bridge&&character.contactPoint){const p=character.contactPoint().project(camera),anchor=(1-p.y)/2;if(Number.isFinite(anchor)&&anchor>.02&&anchor<1.15&&(lastAnchor===null||Math.abs(anchor-lastAnchor)>.0004||now-anchorAt>100)){bridge.contact(anchor);lastAnchor=anchor;anchorAt=now;}}
  if(!workshop&&bridge&&now-maskAt>(['idle','sleep','sit','lie'].includes(state.action)?200:100)){
    maskAt=now;
    const w=96,h=Math.min(128,Math.max(1,Math.round(w*container.clientHeight/container.clientWidth)));
    if(hitCanvas.width!==w||hitCanvas.height!==h){hitCanvas.width=w;hitCanvas.height=h;}
    hitContext.clearRect(0,0,w,h);hitContext.drawImage(renderer.domElement,0,0,w,h);
    const pixels=hitContext.getImageData(0,0,w,h).data,runs=[];
    for(let y=0;y<h;y++){let start=-1;for(let x=0;x<=w;x++){const solid=x<w&&pixels[(y*w+x)*4+3]>32;if(solid&&start<0)start=x;if(!solid&&start>=0){runs.push([y,start,x]);start=-1;}}}
    bridge.hitMask(JSON.stringify({w,h,runs}));
  }
  frameCosts.push(performance.now()-started);if(frameCosts.length>240)frameCosts.shift();
  if(now-statsAt>2000){const sorted=[...frameCosts].sort((a,b)=>a-b);renderStats={fps:frameCount*1000/(now-statsAt),draw_calls:renderer.info.render.calls,triangles:renderer.info.render.triangles,cpu_frame_median_ms:sorted[Math.floor(sorted.length*.5)]||0,cpu_frame_p95_ms:sorted[Math.floor(sorted.length*.95)]||0};if(bridge)bridge.metrics(JSON.stringify(renderStats));frameCount=0;statsAt=now;}
}
const hitCanvas=document.createElement('canvas'),hitContext=hitCanvas.getContext('2d',{willReadFrequently:true});let maskAt=0;
// Stage direction: mostly idle, with an occasional gesture so the panel shows her moving;
// drag to turn her, click to be greeted.
const turn={angle:0,velocity:0,dragging:false,x:0,moved:0},gestures=['wave','stretch','peek','shrug','hop','celebrate'];
let gestureAt=performance.now()+9000,gestureEnds=0,gestureIndex=0;
function gesture(name,now){state={...state,action:name,elapsed:0,phase:name==='wave'?'speaking':'idle'};animationClock.receive(state,now);gestureEnds=now+(name==='hop'?900:4000);gestureAt=gestureEnds+11000+Math.random()*7000;}
function direct(now,dt){
  if(gestureEnds&&now>=gestureEnds){gestureEnds=0;state={...state,action:'idle',elapsed:0,phase:'idle'};animationClock.receive(state,now);}
  else if(!gestureEnds&&now>=gestureAt){gesture(gestures[gestureIndex++%gestures.length],now);}
  if(!turn.dragging){turn.angle+=turn.velocity*dt;turn.velocity*=Math.exp(-dt*3.2);turn.angle+=(0-turn.angle)*(1-Math.exp(-dt*.35));}
  const hud=document.querySelector('#hud-fps');if(hud&&frameCount%30===0&&renderStats.fps)hud.textContent=`${Math.round(renderStats.fps)} FPS`;
}
if(stage){
  const canvas=renderer.domElement;canvas.style.cursor='grab';
  canvas.addEventListener('pointerdown',e=>{turn.dragging=true;turn.x=e.clientX;turn.moved=0;turn.velocity=0;canvas.setPointerCapture(e.pointerId);canvas.style.cursor='grabbing';});
  canvas.addEventListener('pointermove',e=>{if(!turn.dragging)return;const dx=e.clientX-turn.x;turn.x=e.clientX;turn.moved+=Math.abs(dx);turn.angle+=dx*.011;turn.velocity=dx*.011*60;});
  const release=e=>{if(!turn.dragging)return;turn.dragging=false;canvas.style.cursor='grab';if(turn.moved<4&&!gestureEnds)gesture('wave',performance.now());};
  canvas.addEventListener('pointerup',release);canvas.addEventListener('pointercancel',release);
  document.querySelector('#hud-model').textContent=(character.diagnostics?.().model||'Rin').toUpperCase();
}
requestAnimationFrame(frame);notify(character.kind==='native'?'Rin ready. Studio model, live face, and desktop gestures.':'Prototype renderer ready.');
