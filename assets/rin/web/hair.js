/* Rin's short, asymmetric layered cut. Locks are closed swept volumes with
   scalp-relative frames, tapered split ends and directional painted shading.
   Their fronts, profiles and backs are authored together, not billboard cards. */
import * as T from 'three';
const TAU=Math.PI*2,clamp=T.MathUtils.clamp;
const bell=(x,c,w)=>Math.exp(-(((x-c)/w)**2));

function fiberAtlas(){
  const canvas=document.createElement('canvas');canvas.width=512;canvas.height=1024;
  const ctx=canvas.getContext('2d');ctx.fillStyle='#d2cfdf';ctx.fillRect(0,0,512,1024);
  const grad=ctx.createLinearGradient(0,0,0,1024);
  for(const[p,c]of[[0,'rgba(35,29,51,.24)'],[.27,'rgba(35,29,51,.06)'],[.53,'rgba(255,240,255,.17)'],[.63,'rgba(255,240,255,.30)'],[.75,'rgba(255,240,255,.04)'],[1,'rgba(35,29,51,.18)']])grad.addColorStop(p,c);
  ctx.fillStyle=grad;ctx.fillRect(0,0,512,1024);
  for(let i=0;i<210;i++){
    const x=i*512/210,bend=2.5*Math.sin(i*9.7);
    ctx.strokeStyle=i%5?'rgba(22,18,39,.12)':'rgba(245,229,255,.23)';ctx.lineWidth=i%5?.50:.85;
    ctx.beginPath();ctx.moveTo(x,0);ctx.bezierCurveTo(x+bend,300,x-bend,710,x,1024);ctx.stroke();
  }
  const texture=new T.CanvasTexture(canvas);texture.colorSpace=T.SRGBColorSpace;texture.anisotropy=4;texture.name='RinLayeredHairFiberAtlas';return texture;
}

function sweptLock(points,width,depth,{normal=[0,0,1],phase=0,segments=48,projection=null}={}){
  const curve=new T.CatmullRomCurve3(points.map(p=>new T.Vector3(...p))),positions=[],normals=[],uv=[],colors=[],indices=[],sides=16;
  const guide=new T.Vector3(...normal).normalize(),priorAcross=new T.Vector3(1,0,0);
  for(let i=0;i<=segments;i++){
    const t=i/segments,p=curve.getPoint(t),tangent=curve.getTangent(t).normalize();
    if(projection){const z=projection.front(p.x+projection.origin.x,p.y+projection.origin.y);if(z!==null)p.z=Math.max(p.z,z+.030-projection.origin.z);}
    let across=new T.Vector3().crossVectors(tangent,guide);
    if(across.lengthSq()<.0001)across.copy(priorAcross);else across.normalize();
    if(i&&across.dot(priorAcross)<0)across.negate();priorAcross.copy(across);
    const outward=new T.Vector3().crossVectors(across,tangent).normalize();
    const taper=Math.max(.0006,Math.pow(Math.sin(Math.PI*t),.63)*(1-.26*t));
    for(let j=0;j<=sides;j++){
      const a=j/sides*TAU,side=Math.cos(a),front=Math.sin(a);
      // Wide convex faces have a fine central ridge, with fine, closed edges.
      const ridge=depth*(front<0?.55:1)*(1+.12*Math.cos(side*4+phase));
      const v=p.clone().addScaledVector(across,side*width*taper).addScaledVector(outward,front*ridge*taper);
      positions.push(v.x,v.y,v.z);uv.push(.5+side*.49,1-t);
      const edge=1-.32*Math.abs(side)**5,light=.79+.22*bell(t,.35+.035*Math.sin(phase),.13),fiber=.97+.025*Math.sin(side*37+phase+t*5);
      const value=clamp(edge*light*fiber,0,1);colors.push(value*.96,value*.95,value);
      if(i&&j){const b=i*(sides+1)+j;indices.push(b,b-sides-2,b-1,b,b-sides-1,b-sides-2);}
    }
  }
  const geometry=new T.BufferGeometry();geometry.setAttribute('position',new T.Float32BufferAttribute(positions,3));geometry.setAttribute('uv',new T.Float32BufferAttribute(uv,2));geometry.setAttribute('color',new T.Float32BufferAttribute(colors,3));geometry.setIndex(indices);geometry.computeVertexNormals();
  const n=geometry.attributes.normal;for(let i=0;i<=segments;i++){const a=i*(sides+1),b=a+sides,v=new T.Vector3().fromBufferAttribute(n,a).add(new T.Vector3().fromBufferAttribute(n,b)).normalize();n.setXYZ(a,v.x,v.y,v.z);n.setXYZ(b,v.x,v.y,v.z);}
  return geometry;
}

export function buildHair({head,joint,mesh,mats,ring,secondary,scalpFront}){
  mats.hair.map=fiberAtlas();mats.hair.vertexColors=true;mats.hair.roughness=.78;mats.hair.emissive=new T.Color('#1e1a2b');mats.hair.emissiveIntensity=.16;
  mats.hairUnder=new T.MeshStandardMaterial({color:mats.teal.color,map:mats.hair.map,vertexColors:true,roughness:.86});mats.hairUnder.userData.paletteKey='teal';
  const groups={};for(const[name,p]of Object.entries({HairFrontL:[-.10,.29,.13],HairFrontR:[.10,.29,.13],HairSideL:[-.23,.15,.02],HairSideR:[.23,.15,.02],HairBack:[0,.16,-.18]})){
    groups[name]=joint(name,head,p);secondary.push(groups[name]);
  }
  function lock(name,points,width,depth=.010,material='hair',group=head,normal=[0,0,1],phase=0){
    const fringe=name.startsWith('SweptFringeLock')||name.startsWith('FringeSplitTip');
    function envelopeFront(x,y){
      if(y>.390)return null;
      const level=clamp((y-.115)/.275,-1,1),radius=y>.115?Math.sqrt(Math.max(0,1-level*level)):1-.24*clamp((.115-y)/.315,0,1),rx=.254*radius;
      if(rx<.001||Math.abs(x)>=rx)return null;
      return -.040+.224*radius*Math.sqrt(Math.max(0,1-(x/rx)**2));
    }
    if(fringe)points=points.map(p=>{
      const front=envelopeFront(p[0],p[1]);
      return front===null?p:[p[0],p[1],front+.030+(name.startsWith('FringeSplitTip')?.005:0)];
    });
    const o=group.position,local=points.map(p=>group===head?p:[p[0]-o.x,p[1]-o.y,p[2]-o.z]);
    return mesh(group,name,sweptLock(local,width,depth,{normal,phase,projection:fringe?{front:envelopeFront,origin:o}:null}),material);
  }
  // A complete dark skull covering sits underneath every layer, including the
  // off-centre part. Only the lower cut edge is irregular; the crown is closed.
  const positions=[],uv=[],colors=[],indices=[],rows=48,sides=112;
  for(let j=0;j<=rows;j++)for(let i=0;i<=sides;i++){
    const a=i/sides*TAU,front=Math.cos(a),t=j/rows,frontLine=T.MathUtils.smoothstep(front,.05,.75);
    const rear=1-T.MathUtils.smoothstep(front,-.30,-.12);
    const lowerCut=T.MathUtils.lerp(-.196+.012*Math.sin(a*7),-.130+.005*Math.sin(a*7),rear);
    const bottom=T.MathUtils.lerp(lowerCut,.218+.018*Math.sin(a*3),frontLine);
    const y=.390+(bottom-.390)*t,level=clamp((y-.115)/.275,-1,1);
    const radius=y>.115?Math.sqrt(Math.max(0,1-level*level)):1-.24*clamp((.115-y)/.315,0,1);
    const x=Math.sin(a)*(.254+.010*Math.sin(a*3))*radius,z=-.040+Math.cos(a)*.224*radius;
    positions.push(x,y,z);uv.push(i/sides,1-t);colors.push(.82,.81,.86);
    if(i&&j){const b=j*(sides+1)+i;indices.push(b,b-sides-2,b-1,b,b-sides-1,b-sides-2);}
  }
  const cap=new T.BufferGeometry();cap.setAttribute('position',new T.Float32BufferAttribute(positions,3));cap.setAttribute('uv',new T.Float32BufferAttribute(uv,2));cap.setAttribute('color',new T.Float32BufferAttribute(colors,3));cap.setIndex(indices);cap.computeVertexNormals();mesh(head,'ClosedLayeredHairFoundation',cap,'hair');
  // Short teal nape feathers are nested behind the dark cut, not broad strips.
  for(let i=0;i<17;i++){
    const a=1.35+i/16*(TAU-2.70),sn=Math.sin(a),cs=Math.cos(a),side=sn<0?'L':'R',end=-.205-.024*Math.sin(i*2.4);
    const backEnd=-.216-.012*Math.sin(i*2.4);
    const points=cs<-.2?[[sn*.194,.020,cs*.165-.040],[sn*.193,-.105,cs*.164-.040],[sn*.202,-.145,cs*.172-.040],[sn*.227,backEnd+.024,cs*.205-.040],[sn*(.232+.008*Math.sin(i)),backEnd,cs*.215-.040]]:[[sn*.217,.100,cs*.195-.044],[sn*.247,.002,cs*.214-.036],[sn*.246,end+.043,cs*.232-.040],[sn*(.240+.012*Math.sin(i)),end,cs*.229-.040]];
    lock(`TealNapeFeather${i}`,points,.021,.006,'hairUnder',cs<-.2?groups.HairBack:groups[`HairSide${side}`],[sn,0,cs],i);
  }
  // Layers flow around the skull; their shoulder-length silhouette ends in
  // alternating inward and outward tapered kicks, with asymmetric overlap.
  for(let i=0;i<28;i++){
    const a=1.10+i/27*(TAU-2.20),sn=Math.sin(a),cs=Math.cos(a),side=sn<0?'L':'R',back=cs<-.18;
    const end=(back?-.145:-.085)+.026*Math.sin(i*2.31),kick=.018+.016*Math.sin(i*3.7),group=back?groups.HairBack:groups[`HairSide${side}`];
    const pts=[[.055+sn*.022,.379,-.034+cs*.018],[sn*.176+.016,.308,cs*.163-.044],[sn*.260,.143,cs*.230-.049],[sn*.272,end+.055,cs*.214-.041],[sn*(.278+kick),end+.015*Math.cos(i),cs*.224-.040]];
    lock(`TousledOuterLayer${i}`,pts,.035+(i%3)*.004,.009,'hair',group,[sn,.10,cs],i);
  }
  // Additional shorter crown layers break up the regular radial rows.
  for(let i=0;i<13;i++){
    const a=1.12+i/12*(TAU-2.24),sn=Math.sin(a),cs=Math.cos(a),side=sn<0?'L':'R';
    lock(`ShortCrownLayer${i}`,[[.065,.385,-.020],[sn*.148,.345,cs*.145-.036],[sn*.244,.225,cs*.215-.039],[sn*.284,.133+.025*Math.sin(i*2),cs*.226-.034]],.029,.008,'hair',cs<-.2?groups.HairBack:groups[`HairSide${side}`],[sn,.1,cs],i+.7);
  }
  // Deliberate off-centre part and descending diagonal fringe. The swept
  // locks overlap at their roots and become individual tips over the brow.
  const bangs=[
    {p:[[.069,.387,.020],[-.050,.337,.164],[-.167,.207,.220],[-.217,.112,.200],[-.221,.035,.174]],w:.052,d:.008},
    {p:[[.079,.385,.022],[.008,.321,.198],[-.080,.209,.242],[-.125,.129,.247],[-.151,.085,.237]],w:.048,d:.007},
    {p:[[.086,.384,.022],[.038,.311,.211],[-.015,.216,.249],[-.043,.154,.251],[-.068,.111,.243]],w:.041,d:.006},
    {p:[[.062,.386,.009],[-.102,.328,.138],[-.234,.177,.174],[-.269,.045,.111],[-.256,-.064,.109]],w:.046,d:.009},
    {p:[[.077,.386,.025],[.094,.310,.205],[.146,.235,.222],[.199,.176,.174],[.228,.117,.129]],w:.044,d:.007},
    {p:[[.084,.386,.009],[.158,.323,.157],[.222,.221,.173],[.252,.143,.122],[.258,.075,.090]],w:.039,d:.007},
    {p:[[.059,.389,-.003],[-.133,.339,.098],[-.245,.210,.118],[-.288,.104,.066],[-.302,.087,.041]],w:.035,d:.008}
  ];
  bangs.forEach((b,i)=>lock(`SweptFringeLock${i}`,b.p,b.w,b.d,'hair',groups[i===4||i===5?'HairFrontR':'HairFrontL'],[0,0,1],i));
  // Fine overlays follow those larger locks rather than radiating uniformly.
  for(let i=0;i<6;i++){
    const k=i%3,delta=(i<3?-1:1)*.012,base=bangs[k],pts=base.p.map((p,j)=>[p[0]+delta*(j/4),p[1]+.003,p[2]+.012]);
    pts[4][1]+=.012*Math.sin(i*2.1);pts[4][0]-=.008;
    lock(`FringeSplitTip${i}`,pts,.009+(i%2)*.003,.0035,'hair',groups.HairFrontL,[0,0,1],i);
  }
  // Airy cheek framing is short on the pinned side, longer on the swept side.
  for(const s of [-1,1]){
    const group=groups[`HairSide${s<0?'L':'R'}`];
    lock(`CheekFrame${s}`,[[s*.205,.245,.143],[s*.233,.130,.151],[s*.228,.006,.151],[s*(s<0?.195:.219),s<0?-.145:-.068,.135]],s<0?.023:.017,.008,'hair',group,[s*.3,0,1],s);
    for(let k=0;k<3;k++){
      const y=[.222,.098,-.018][k]+(s<0?.015:0);
      lock(`WispySilhouette${s}_${k}`,[[s*.207,y+.055,-.018],[s*.266,y+.015,.016],[s*(.300+k*.002),y-.028,.030],[s*(.318-k*.002),y-.014,.023]],.010-k*.0007,.0035,'hair',group,[s,.1,.35],k);
    }
    for(let k=0;k<3;k++)lock(`FineUnderhair${s}_${k}`,[[s*.263,.035-k*.022,.028],[s*.274,-.041-k*.020,.047],[s*.250,-.130-k*.013,.060],[s*(.211+k*.012),-.168-k*.010,.047]],.014,.004,'hairUnder',group,[s*.5,0,1],k);
  }
  lock('CrownCowlick',[[.021,.372,-.020],[.038,.424,-.040],[.101,.429,-.047],[.142,.392,-.032]],.011,.004,'hair',head,[0,0,1]);
  lock('CrownFineFlyaway',[[.016,.371,-.009],[-.030,.402,-.014],[-.072,.399,-.005],[-.092,.379,.017]],.006,.0028,'hair',head,[0,0,1]);
  const crescent=new T.Shape();crescent.moveTo(.032,.049);crescent.bezierCurveTo(-.024,.056,-.057,.015,-.039,-.025);crescent.bezierCurveTo(-.020,-.071,.029,-.060,.046,-.027);crescent.bezierCurveTo(-.008,-.049,-.024,.020,.032,.049);
  const clip=mesh(head,'CrescentHairClip',new T.ExtrudeGeometry(crescent,{depth:.006,bevelEnabled:true,bevelSize:.002,bevelThickness:.002,bevelSegments:5,curveSegments:40}),'hairClip');clip.scale.setScalar(.81);clip.position.set(.193,.218,.162);clip.rotation.set(.06,.70,-.24);
  ring(head,'HairClipRivet',[.213,.188,.160],.004,.0015,'trim');
}
