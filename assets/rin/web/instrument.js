/* Chamfered instrument chassis, segmented armor and recessed optical sensor.
   Repeated hardware is merged by material to keep the companion inexpensive. */
import * as T from 'three';
const TAU=Math.PI*2,rad=d=>d*Math.PI/180;
function section(profile,start=0,arc=TAU,segments=64){
  const positions=[],normals=[],uv=[],indices=[];
  for(let e=0;e<profile.length;e++){
    const a=profile[e],b=profile[(e+1)%profile.length],dr=b[0]-a[0],dz=b[1]-a[1],length=Math.hypot(dr,dz),offset=positions.length/3;
    for(let i=0;i<=segments;i++){
      const t=i/segments,angle=start+arc*t,c=Math.cos(angle),s=Math.sin(angle);
      for(const[j,p]of[a,b].entries()){positions.push(p[0]*c,p[0]*s,p[1]);normals.push(dz/length*c,dz/length*s,-dr/length);uv.push(t,j);}
      if(i<segments){const k=offset+i*2;indices.push(k,k+2,k+3,k,k+3,k+1);}
    }
  }
  if(arc<TAU-.001){
    const cr=profile.reduce((s,p)=>s+p[0],0)/profile.length,cz=profile.reduce((s,p)=>s+p[1],0)/profile.length;
    for(const end of[false,true]){
      const angle=start+(end?arc:0),c=Math.cos(angle),s=Math.sin(angle),sign=end?1:-1,offset=positions.length/3;
      positions.push(cr*c,cr*s,cz);normals.push(-s*sign,c*sign,0);uv.push(.5,.5);
      for(const p of profile){positions.push(p[0]*c,p[0]*s,p[1]);normals.push(-s*sign,c*sign,0);uv.push(p[0],p[1]);}
      for(let j=0;j<profile.length;j++){const a=offset+1+j,b=offset+1+(j+1)%profile.length;indices.push(offset,end?b:a,end?a:b);}
    }
  }
  const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(positions,3));g.setAttribute('normal',new T.Float32BufferAttribute(normals,3));g.setAttribute('uv',new T.Float32BufferAttribute(uv,2));g.setIndex(indices);return g;
}
function merge(parts){
  const p=[],n=[],uv=[],ix=[];
  for(const g of parts){const offset=p.length/3;p.push(...g.attributes.position.array);n.push(...g.attributes.normal.array);if(g.attributes.uv)uv.push(...g.attributes.uv.array);else for(let i=0;i<g.attributes.position.count;i++)uv.push(0,0);if(g.index)for(const value of g.index.array)ix.push(value+offset);else for(let i=0;i<g.attributes.position.count;i++)ix.push(offset+i);g.dispose();}
  const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(p,3));g.setAttribute('normal',new T.Float32BufferAttribute(n,3));g.setAttribute('uv',new T.Float32BufferAttribute(uv,2));g.setIndex(ix);g.computeBoundingSphere();return g;
}
function wedge(points,depth=.022,bevel=.003){
  const shape=new T.Shape();points.forEach((p,i)=>i?shape.lineTo(...p):shape.moveTo(...p));shape.closePath();
  const g=new T.ExtrudeGeometry(shape,{depth,steps:1,bevelEnabled:true,bevelSize:bevel,bevelThickness:bevel,bevelSegments:2,curveSegments:3});g.translate(0,0,-depth/2);return g;
}
export function buildInstrument({root,joint,mesh,mats,ell}){
  const instrument=joint('Instrument',root,[.72,2.65,-.06]);
  mats.instrumentFrame=new T.MeshStandardMaterial({color:'#292e34',metalness:.52,roughness:.56});
  mats.instrumentEdge=new T.MeshStandardMaterial({color:'#626661',metalness:.72,roughness:.44});
  mats.instrumentArmor=new T.MeshStandardMaterial({color:'#e6d5b9',metalness:.16,roughness:.43});
  mats.instrumentBrass=new T.MeshStandardMaterial({color:'#b9833f',metalness:.73,roughness:.36});
  mats.instrumentChannel=new T.MeshStandardMaterial({color:'#36656b',emissive:'#20515b',emissiveIntensity:.13,metalness:.48,roughness:.38});
  mats.glow.color.set('#45c9c9');mats.glow.emissive.set('#1bacae');mats.glow.emissiveIntensity=.72;mats.glow.roughness=.20;mats.glow.metalness=.12;
  mats.instrumentLensShade=new T.MeshStandardMaterial({color:'#123e49',metalness:.38,roughness:.23});
  mats.instrumentIndicator=new T.MeshStandardMaterial({color:'#ffbe6d',emissive:'#ff9b32',emissiveIntensity:1.4,roughness:.34});
  mats.instrumentGlint=new T.MeshBasicMaterial({color:'#d5fff3'});
  const chassis=[[.176,-.039],[.237,-.039],[.251,-.025],[.251,.025],[.239,.036],[.181,.036],[.174,.028],[.174,-.028]];
  mesh(instrument,'InstrumentChamferedChassis',section(chassis),'instrumentFrame');
  mesh(instrument,'InstrumentRearMetalRail',section([[.204,-.046],[.240,-.046],[.245,-.040],[.245,-.032],[.204,-.032]]),'instrumentEdge');
  const armorProfile=[[.200,-.021],[.249,-.021],[.259,-.010],[.259,.029],[.249,.049],[.205,.055],[.195,.043],[.195,-.010]];
  const armors=[],bridges=[],channels=[],screws=[],slots=[],gold=[],leds=[];
  for(const[start,arc]of[[16,80],[145,70],[255,74]]){
    armors.push(section(armorProfile,rad(start),rad(arc),Math.ceil(arc/3)));
    gold.push(section([[.250,.043],[.253,.039],[.254,.041],[.251,.045]],rad(start+9),rad(arc-18),Math.ceil((arc-18)/4)));
    for(const angle of[start+5,start+arc-5]){const a=rad(angle),r=.226,z=.055,screw=new T.CylinderGeometry(.0047,.0047,.0028,10,1);screw.rotateX(Math.PI/2);screw.translate(r*Math.cos(a),r*Math.sin(a),z);screws.push(screw);const slot=new T.BoxGeometry(.0058,.00095,.0006);slot.rotateZ(a+.35);slot.translate(r*Math.cos(a),r*Math.sin(a),z+.0017);slots.push(slot);}
  }
  const connectorProfile=[[.185,-.027],[.250,-.027],[.255,-.017],[.255,.039],[.245,.052],[.195,.052],[.185,.042]];
  for(const[i,sector]of[[104,33],[223,25],[337,34]].entries()){
    const[start,arc]=sector;bridges.push(section(connectorProfile,rad(start),rad(arc),Math.ceil(arc/3)));
    channels.push(section([[.171,-.024],[.177,-.024],[.181,-.016],[.181,.019],[.176,.025],[.171,.018]],rad(start-12),rad(arc+22),20));
    for(const angle of[start+2,start+arc-2])gold.push(section([[.202,.051],[.238,.051],[.238,.055],[.202,.055]],rad(angle),rad(1.3),2));
    if(i<2)for(const shift of[-4,4]){const a=rad(start+arc/2+shift),r=.230,led=new T.SphereGeometry(1,12,8);led.scale(.0052,.0072,.0028);led.rotateZ(a-Math.PI/2);led.translate(r*Math.cos(a),r*Math.sin(a),.055);leds.push(led);}
  }
  for(const[name,parts,mat]of[['IvoryArmorSectors',armors,'instrumentArmor'],['DarkServiceBridges',bridges,'instrumentFrame'],['RecessedTealChannels',channels,'instrumentChannel'],['BrassPlateEdgesAndLocks',gold,'instrumentBrass'],['ArmorFasteners',screws,'instrumentBrass'],['FastenerSlots',slots,'instrumentFrame'],['AmberStatusLights',leds,'instrumentIndicator']])mesh(instrument,'Instrument'+name,merge(parts),mat);
  const spokes=[],spokeRails=[];
  for(const angle of[120,235,355]){const a=rad(angle),spoke=wedge([[.073,-.018],[.183,-.024],[.191,-.011],[.185,.018],[.076,.014]],.022,.003);spoke.rotateZ(a);spoke.translate(0,0,-.008);spokes.push(spoke);const rail=wedge([[.094,-.014],[.170,-.018],[.172,-.013],[.094,-.009]],.005,.001);rail.rotateZ(a);rail.translate(0,0,.007);spokeRails.push(rail);}
  mesh(instrument,'InstrumentThreeStructuralSpokes',merge(spokes),'instrumentEdge');mesh(instrument,'InstrumentSpokeBrassInlays',merge(spokeRails),'instrumentBrass');
  const hubProfile=[[0,-.076],[.047,-.076],[.067,-.062],[.082,-.032],[.086,.018],[.078,.054],[.065,.074],[0,.074]],hub=new T.LatheGeometry(hubProfile.map(p=>new T.Vector2(...p)),48);hub.rotateX(Math.PI/2);mesh(instrument,'InstrumentTaperedSensorHousing',hub,'instrumentFrame');
  mesh(instrument,'InstrumentSensorMetalShoulder',section([[.069,.043],[.081,.038],[.083,.046],[.072,.067],[.065,.067]],0,TAU,48),'instrumentEdge');
  mesh(instrument,'InstrumentSensorBrassBezel',section([[.048,.071],[.066,.071],[.071,.076],[.069,.084],[.060,.090],[.048,.086]],0,TAU,48),'instrumentBrass');
  mesh(instrument,'InstrumentRecessedLensSurround',section([[.039,.078],[.057,.078],[.061,.086],[.057,.093],[.041,.093]],0,TAU,48),'instrumentLensShade');
  ell(instrument,'InstrumentLens',[0,0,.090],[.041,.041,.011],'glow');ell(instrument,'InstrumentLensGlint',[-.011,.014,.100],[.0065,.009,.0016],'instrumentGlint');
  mesh(instrument,'InstrumentRearSensorVent',section([[.027,-.077],[.045,-.077],[.048,-.073],[.027,-.073]],0,TAU,32),'instrumentChannel');
  for(const[key,paletteKey]of[['instrumentArmor','lining'],['instrumentBrass','trim'],['instrumentChannel','teal']]){mats[key].userData.paletteKey=paletteKey;mats[key].color.copy(mats[paletteKey].color);}
  return instrument;
}
