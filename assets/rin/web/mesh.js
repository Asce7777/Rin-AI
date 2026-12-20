/* Rin observatory technician: authored anatomical surfaces, tailored costume,
   coherent facial topology and layered swept hair. See design/character-spec.json. */
import * as T from 'three';
import {loft,strand,skinTube} from './sculpt.js';
import {buildHead} from './head.js';
import {buildBody} from './body.js';
import {buildInstrument} from './instrument.js';
export const palette={jacket:'#252a40',lining:'#e7d6bc',trim:'#cf8937',hair:'#363247',teal:'#417c83',skin:'#edbfa6',dark:'#34323b',eyes:'#b77a29',sole:'#292a30'};

export function buildRin(colors={}){
  const c={...palette,...colors},mats={};
  for(const [key,color]of Object.entries(c))mats[key]=new T.MeshStandardMaterial({color,roughness:key==='trim'?.39:.82,metalness:key==='trim'?.6:0});
  mats.jacket.side=T.DoubleSide;mats.lining.side=T.DoubleSide;
  mats.white=new T.MeshStandardMaterial({color:'#fff4e4',roughness:.6});mats.pupil=new T.MeshStandardMaterial({color:'#211720',roughness:.35});
  mats.glow=new T.MeshStandardMaterial({color:'#64dad6',emissive:'#22adaa',emissiveIntensity:.7,roughness:.3,metalness:.2});
  mats.blush=new T.MeshStandardMaterial({color:'#d88a83',transparent:true,opacity:.2,depthWrite:false});
  mats.mouth=new T.MeshStandardMaterial({color:'#824a4c',roughness:.9});
  mats.hairLight=new T.MeshStandardMaterial({color:'#393347',roughness:.67});
  mats.heart=new T.MeshStandardMaterial({color:'#d58d91',emissive:'#7b3d50',emissiveIntensity:.25,roughness:.6});
  const root=new T.Group();root.name='Rin';const joints={},bases=new Map(),face={eyes:[],irises:[],brows:[],cheeks:[],lashes:[]};
  function joint(name,parent,pos){const b=new T.Bone();b.name=name;b.position.set(...pos);parent.add(b);joints[name]=b;bases.set(name,{position:b.position.clone(),rotation:b.quaternion.clone()});return b;}
  function mesh(parent,name,geometry,material){const m=new T.Mesh(geometry,typeof material==='string'?mats[material]:material);m.name=name;parent.add(m);return m;}
  function ell(parent,name,pos,scale,material='jacket'){
    const size=Math.max(...scale),segments=size>.20?48:size>.08?32:size>.025?24:12;
    const m=mesh(parent,name,new T.SphereGeometry(1,segments,Math.round(segments*.67)),material);m.position.set(...pos);m.scale.set(...scale);return m;
  }
  function tube(parent,name,points,radius,material='trim'){return mesh(parent,name,new T.TubeGeometry(new T.CatmullRomCurve3(points.map(p=>new T.Vector3(...p))),32,radius,8,false),material);}
  function ring(parent,name,pos,radius,thickness,material='trim',arc=Math.PI*2){const m=mesh(parent,name,new T.TorusGeometry(radius,thickness,12,64,arc),material);m.position.set(...pos);return m;}
  function rounded(parent,name,pos,size,material='jacket',r=.02){
    const [w,h,d]=size,s=new T.Shape(),x=-w/2,y=-h/2,rr=Math.min(r,w*.45,h*.45);
    s.moveTo(x+rr,y);s.lineTo(x+w-rr,y);s.quadraticCurveTo(x+w,y,x+w,y+rr);s.lineTo(x+w,y+h-rr);s.quadraticCurveTo(x+w,y+h,x+w-rr,y+h);s.lineTo(x+rr,y+h);s.quadraticCurveTo(x,y+h,x,y+h-rr);s.lineTo(x,y+rr);s.quadraticCurveTo(x,y,x+rr,y);
    const bevel=Math.min(rr,d*.25),g=new T.ExtrudeGeometry(s,{depth:Math.max(.001,d-2*bevel),steps:1,bevelEnabled:true,bevelSize:bevel,bevelThickness:bevel,bevelSegments:5,curveSegments:10});g.center();
    const m=mesh(parent,name,g,material);m.position.set(...pos);return m;
  }
  function cloth(parent,name,rings,material='jacket',options={}){return mesh(parent,name,loft(rings,options),material);}
  const {hips,spine,neck}=buildBody({root,joint,mesh,mats,tube,rounded,cloth,ring,ell});
  const head=joint('Head',neck,[0,.34,0]);
  const sculptedHead=buildHead({head,joint,mesh,mats,ell,tube,ring});
  Object.assign(face,sculptedHead.face);
  const instrument=buildInstrument({root,joint,mesh,mats,ring,ell,tube,rounded});
  const stars=joint('EmotionStars',head,[0,.30,0]);
  for(let i=0;i<3;i++)ell(stars,`JoySparkle${i}`,[(i-1)*.25,.12-Math.abs(i-1)*.05,.05],[.015,.030,.008],'trim');
  stars.visible=false;
  const hearts=new T.Group();hearts.name='AffectionHearts';head.add(hearts);
  const heart=new T.Shape();heart.moveTo(0,-.035);heart.bezierCurveTo(-.10,.025,-.045,.10,0,.055);heart.bezierCurveTo(.045,.10,.10,.025,0,-.035);
  for(let i=0;i<3;i++){const h=mesh(hearts,`Heart${i}`,new T.ExtrudeGeometry(heart,{depth:.008,bevelEnabled:true,bevelSize:.003,bevelThickness:.003,bevelSegments:2,curveSegments:16}),'heart');h.scale.setScalar(.65);}
  hearts.visible=false;
  return {root,joints,bases,face,mats,hips,spine,head,instrument,stars,hearts,secondary:sculptedHead.secondary,palette:c};
}
