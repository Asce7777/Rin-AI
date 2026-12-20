/* Reference-driven head sculpt. The facial surface is sampled from authored
   anatomical sections; the eye aperture, lids and iris share one curved surface.
   No overlapping iris discs, mirrored sticker eyes, or spherical face primitive. */
import * as T from 'three';
import {buildHair} from './hair.js';

const clamp=T.MathUtils.clamp,gauss=(x,c,w)=>Math.exp(-(((x-c)/w)**2));
const sections=[
  [-.244,.003,.007,.002],[-.234,.037,.068,.012],[-.215,.073,.111,.009],
  [-.190,.108,.141,.004],[-.150,.148,.165,0],[-.103,.182,.183,-.005],
  [-.048,.218,.195,-.009],[.016,.236,.201,-.014],[.075,.242,.198,-.019],
  [.123,.246,.194,-.024],[.184,.238,.188,-.030],[.240,.218,.173,-.039],
  [.289,.181,.147,-.046],[.329,.121,.104,-.050],[.350,.040,.037,-.053],
  [.354,.002,.002,-.053]
];
function profile(y){
  const i=Math.max(0,Math.min(sections.length-2,sections.findIndex((r,n)=>n<sections.length-1&&y<=sections[n+1][0])));
  const a=sections[i],b=sections[i+1],t=clamp((y-a[0])/(b[0]-a[0]),0,1);
  return a.map((v,k)=>{
    if(!k)return y;
    const p=sections[Math.max(0,i-1)],n=sections[Math.min(sections.length-1,i+2)];
    const ma=(b[k]-p[k])/(b[0]-p[0])*(b[0]-a[0]),mb=(n[k]-a[k])/(n[0]-a[0])*(b[0]-a[0]);
    return (2*t**3-3*t*t+1)*v+(t**3-2*t*t+t)*ma+(-2*t**3+3*t*t)*b[k]+(t**3-t*t)*mb;
  });
}
function skinFront(x,y){
  const [,rx,rz,cz]=profile(y),u=clamp(x/rx,-.999,.999);
  let z=cz+rz*Math.pow(Math.max(0,1-u*u),.43);
  // Brow plane, orbital recess, malar pads, philtrum, muzzle and shaped chin.
  z+=.011*gauss(y,.115,.045)*(gauss(x,-.10,.075)+gauss(x,.10,.075));
  z-=.006*gauss(y,.052,.043)*(gauss(x,-.105,.067)+gauss(x,.105,.067));
  z+=.006*gauss(y,-.072,.055)*(gauss(x,-.13,.055)+gauss(x,.13,.055));
  z+=.007*gauss(y,-.140,.039)*gauss(x,0,.073);
  z+=.004*gauss(y,-.225,.03)*gauss(x,0,.075);
  // Integrated nasal bridge, tip, alae and columella rather than glued-on balls.
  z+=.009*gauss(x,0,.014)*gauss(y,.012,.075);
  z+=.010*gauss(x,0,.016)*gauss(y,-.044,.022);
  z+=.0012*(gauss(x,-.017,.009)+gauss(x,.017,.009))*gauss(y,-.059,.018);
  z-=.0015*gauss(x,0,.012)*gauss(y,-.090,.026);
  return z;
}
function facialSurface(skinColor){
  const p=[],col=[],idx=[],ny=128,ns=192,skin=new T.Color(skinColor).lerp(new T.Color('#ffffff'),.055);
  for(let iy=0;iy<=ny;iy++){
    const y=sections[0][0]+(sections.at(-1)[0]-sections[0][0])*iy/ny;
    const [,rx,rz,cz]=profile(y);
    for(let j=0;j<=ns;j++){
      const a=j/ns*Math.PI*2,x=Math.sin(a)*rx,front=Math.cos(a),z=front>=0?skinFront(x,y):cz+rz*front;
      p.push(x,y,z);
      const blush=(gauss(x,-.139,.055)+gauss(x,.139,.055))*gauss(y,-.049,.030)*Math.max(0,front);
      const shade=.035*gauss(y,-.24,.045)+.025*(1-Math.max(0,front));
      const c=skin.clone().lerp(new T.Color('#dc8c83'),blush*.37).multiplyScalar(1-shade);
      const facing=Math.max(0,front),eyeShadow=(gauss(x,-.108,.077)+gauss(x,.108,.077))*gauss(y,.104,.023)*facing;
      c.lerp(new T.Color('#bf8887'),eyeShadow*.18);
      const temples=(gauss(x,-.204,.055)+gauss(x,.204,.055))*gauss(y,.04,.13)*facing;
      c.lerp(new T.Color('#c4938c'),temples*.11);
      const noseWarm=gauss(x,0,.028)*gauss(y,-.048,.025)*facing;
      c.lerp(new T.Color('#e9a091'),noseWarm*.17);
      const lipShadow=gauss(x,0,.040)*gauss(y,-.136,.009)*facing;
      c.lerp(new T.Color('#c68e86'),lipShadow*.10);col.push(c.r,c.g,c.b);
      if(iy&&j){const b=iy*(ns+1)+j;idx.push(b,b-1,b-ns-2,b,b-ns-2,b-ns-1);}
    }
  }
  const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(p,3));g.setAttribute('color',new T.Float32BufferAttribute(col,3));g.setIndex(idx);g.computeVertexNormals();
  // Weld the shading across the sampled section seam without merging UVs.
  const n=g.attributes.normal;for(let y=0;y<=ny;y++){const a=y*(ns+1),b=a+ns,v=new T.Vector3(n.getX(a)+n.getX(b),n.getY(a)+n.getY(b),n.getZ(a)+n.getZ(b)).normalize();n.setXYZ(a,...v);n.setXYZ(b,...v);}
  return g;
}
function irisTexture(color){
  const canvas=document.createElement('canvas');canvas.width=canvas.height=512;
  const ctx=canvas.getContext('2d'),cx=256,cy=252,rx=127,ry=181;
  const sclera=ctx.createLinearGradient(0,0,0,512);sclera.addColorStop(0,'#bda2a5');sclera.addColorStop(.45,'#eee1da');sclera.addColorStop(1,'#fff3e6');ctx.fillStyle=sclera;ctx.fillRect(0,0,512,512);
  ctx.save();ctx.translate(cx,cy);ctx.scale(rx,ry);
  let g=ctx.createRadialGradient(0,.20,.06,0,0,1);g.addColorStop(0,'#ffd67d');g.addColorStop(.40,color);g.addColorStop(.72,'#b4742f');g.addColorStop(.89,'#70402a');g.addColorStop(.97,'#35262c');g.addColorStop(1,'#30242f');
  ctx.fillStyle=g;ctx.beginPath();ctx.arc(0,0,1,0,Math.PI*2);ctx.fill();
  for(let i=0;i<220;i++){
    const a=i*Math.PI*2/220,r=.38+.10*Math.sin(i*7.3),outer=.84+.07*Math.cos(i*2.17);
    ctx.strokeStyle=i%3?'rgba(248,189,89,.16)':'rgba(71,43,34,.24)';ctx.lineWidth=.009;
    ctx.beginPath();ctx.moveTo(Math.cos(a)*r,Math.sin(a)*r);ctx.quadraticCurveTo(Math.cos(a+.025)*.65,Math.sin(a+.025)*.65,Math.cos(a)*outer,Math.sin(a)*outer);ctx.stroke();
  }
  g=ctx.createLinearGradient(0,-1,0,1);g.addColorStop(0,'rgba(32,20,33,.96)');g.addColorStop(.43,'rgba(51,26,28,.53)');g.addColorStop(.80,'rgba(32,20,29,0)');ctx.fillStyle=g;ctx.beginPath();ctx.arc(0,0,1,0,Math.PI*2);ctx.fill();
  ctx.fillStyle='#30212a';ctx.beginPath();ctx.ellipse(0,-.09,.29,.38,0,0,Math.PI*2);ctx.fill();
  ctx.fillStyle='#fffdf3';ctx.beginPath();ctx.ellipse(-.29,-.40,.13,.17,-.35,0,Math.PI*2);ctx.fill();
  ctx.fillStyle='rgba(255,244,200,.90)';ctx.beginPath();ctx.arc(.32,.37,.075,0,Math.PI*2);ctx.fill();ctx.restore();
  const tex=new T.CanvasTexture(canvas);tex.colorSpace=T.SRGBColorSpace;tex.anisotropy=4;tex.name='HandAuthoredAmberIris';return tex;
}
function grid(nx,ny){const p=new Float32Array((nx+1)*(ny+1)*3),uv=new Float32Array((nx+1)*(ny+1)*2),idx=[];
  for(let y=0;y<=ny;y++)for(let x=0;x<=nx;x++){if(x&&y){const b=y*(nx+1)+x;idx.push(b,b-1,b-nx-2,b,b-nx-2,b-nx-1);}}
  const g=new T.BufferGeometry();g.setAttribute('position',new T.BufferAttribute(p,3));g.setAttribute('uv',new T.BufferAttribute(uv,2));g.setIndex(idx);return g;
}
export function buildHead({head,joint,mesh,mats,ell,tube,ring}){
  const face={eyes:[],irises:[],brows:[],cheeks:[],lashes:[]},secondary=[];
  mats.face=new T.MeshStandardMaterial({color:'#ffffff',vertexColors:true,roughness:.96,emissive:'#9a6552',emissiveIntensity:.16});
  mats.lid=new T.MeshStandardMaterial({color:'#dc9e8d',roughness:.95,side:T.DoubleSide});
  mats.lash=new T.MeshBasicMaterial({color:'#291f2b',side:T.DoubleSide});
  mats.lip=new T.MeshStandardMaterial({color:'#ba7774',roughness:.9,side:T.DoubleSide});
  mats.eye=new T.MeshBasicMaterial({map:irisTexture(mats.eyes.color.getStyle()),side:T.DoubleSide});
  let eyeColor=mats.eyes.color.getHexString();
  face.setEyeColor=color=>{const key=new T.Color(color).getHexString();if(key===eyeColor)return;eyeColor=key;const old=mats.eye.map;mats.eye.map=irisTexture(color);mats.eye.needsUpdate=true;old?.dispose();};
  mats.hairClip=new T.MeshStandardMaterial({color:'#edbc64',metalness:.38,roughness:.32});
  mats.hair.roughness=.78;
  const skinGeometry=facialSurface(mats.skin.color);mesh(head,'AnatomicalFaceSculpt',skinGeometry,'face');
  face.setSkinColor=color=>{const updated=facialSurface(color);skinGeometry.setAttribute('color',updated.getAttribute('color').clone());updated.dispose();};
  // A fine exported contour follows the actual sculpt; no screen-space effect.
  const contour=skinGeometry.clone(),cp=contour.attributes.position,cn=contour.attributes.normal;
  for(let i=0;i<cp.count;i++)cp.setXYZ(i,cp.getX(i)+cn.getX(i)*.0008,cp.getY(i)+cn.getY(i)*.0008,cp.getZ(i)+cn.getZ(i)*.0008);
  for(let i=0;i<contour.index.count;i+=3){const a=contour.index.getX(i+1);contour.index.setX(i+1,contour.index.getX(i+2));contour.index.setX(i+2,a);}
  contour.deleteAttribute('color');contour.computeVertexNormals();mats.faceContour=new T.MeshBasicMaterial({color:'#66505a'});mesh(head,'FineFacialSilhouette',contour,'faceContour');
  // Ears have a rolled helix, inner concha and earlobe, not an isolated sphere.
  for(const s of [-1,1]){
    const ear=new T.Shape();ear.moveTo(0,-.047);ear.bezierCurveTo(.034,-.030,.043,.048,.015,.061);ear.bezierCurveTo(-.014,.074,-.030,.023,-.019,-.012);ear.quadraticCurveTo(-.012,-.044,0,-.047);
    const g=new T.ExtrudeGeometry(ear,{depth:.017,bevelEnabled:true,bevelSize:.009,bevelThickness:.008,bevelSegments:4,curveSegments:24});
    const m=mesh(head,`SculptedEar${s}`,g,'skin');m.position.set(s*.226,-.012,-.007);m.scale.x=s;m.rotation.y=s*.26;
    tube(head,`EarHelix${s}`,[[s*.246,-.036,.016],[s*.264,.018,.020],[s*.245,.038,.026],[s*.244,-.010,.027]],.004,'lid');
    ell(head,`EarStud${s}`,[s*.248,-.045,.025],[.007,.007,.005],'trim');
  }
  const eyeParts=[];
  for(const s of [-1,1]){
    const eye=joint(`Eye${s}`,head,[0,0,0]),lash=joint(`Lash${s}`,head,[0,0,0]),iris=joint(`Iris${s}`,eye,[0,0,0]);
    const white=mesh(iris,`CurvedAlmondEye${s}`,grid(40,14),'eye');
    const top=mesh(lash,`SculptedUpperLid${s}`,grid(40,2),'lid'),bottom=mesh(lash,`SculptedLowerLid${s}`,grid(40,2),'lid');
    const lashes=mesh(lash,`TaperedLashRibbon${s}`,grid(40,1),'lash');
    const wing=mesh(lash,`OuterLashWing${s}`,grid(12,1),'lash');
    const crease=mesh(lash,`UpperLidCrease${s}`,grid(40,1),'lid');
    const brow=joint(`Brow${s}`,head,[0,0,0]);
    const browMesh=mesh(brow,`TaperedBrow${s}`,grid(30,1),'lash');
    const lowerLash=mesh(lash,`FineLowerLash${s}`,grid(40,1),'lash');
    const tips=Array.from({length:2},(_,k)=>mesh(lash,`IndividualOuterLash${s}_${k}`,grid(8,1),'lash'));
    eyeParts.push({s,white,top,bottom,lashes,wing,crease,browMesh,lowerLash,tips});
    face.eyes.push(eye);face.irises.push(iris);face.lashes.push(lash);face.brows.push(brow);
  }
  const mouthBone=joint('Mouth',head,[0,0,0]);
  face.mouth=mesh(mouthBone,'ShapedMouthInterior',grid(32,8),'mouth');
  face.lip=mesh(mouthBone,'SculptedLowerLip',grid(32,2),'lip');
  const upperLip=mesh(mouthBone,'SculptedUpperLip',grid(32,1),'lip');
  const teeth=mesh(mouthBone,'UpperTeeth',grid(28,2),'white');
  function point(g,i,x,y,z,u=0,v=0){g.attributes.position.setXYZ(i,x,y,z);g.attributes.uv.setXY(i,u,v);}
  function finish(g){g.attributes.position.needsUpdate=true;g.attributes.uv.needsUpdate=true;g.computeVertexNormals();g.computeBoundingSphere();}
  face.setExpression=({leftOpen=1,rightOpen=1,mouthOpen=0,smile=0,surprised=false,sad=false,sleepy=false,gazeX=0,gazeY=0,browLift=0,browTilt=0}={})=>{
    for(const e of eyeParts){
      const {s,white,top,bottom,lashes,wing,crease,browMesh,lowerLash,tips}=e,open=clamp(s<0?leftOpen:rightOpen,.003,1.13);
      for(let ix=0;ix<=40;ix++){
        const t=ix/40,q=t*2-1,x=s*(.107+q*.078),curve=Math.pow(Math.sin(Math.PI*t),.72);
        const baseline=.044+q*.010,upper=baseline+.036*curve*open,lower=baseline-.023*curve*open;
        for(let j=0;j<=14;j++){
          const y=lower+(upper-lower)*j/14,z=skinFront(x,y)+.005+.004*curve*Math.sin(Math.PI*j/14);
          point(white.geometry,j*41+ix,x,y,z,.5+s*q*.5-clamp(gazeX,-1,1)*.055,.5+(y-.062)/.114-clamp(gazeY,-1,1)*.045);
        }
        for(let j=0;j<=2;j++){
          let y=upper+j/2*.007*curve;point(top.geometry,j*41+ix,x,y,skinFront(x,y)+.006+.003*(1-j/2)*curve);
          y=lower-j/2*.0038*curve;point(bottom.geometry,j*41+ix,x,y,skinFront(x,y)+.006);
        }
        for(let j=0;j<=1;j++){
          const thick=(.0022+.0088*t)*curve,y=upper+j*thick;
          point(lashes.geometry,j*41+ix,x,y,skinFront(x,y)+.0105);
          const yl=lower-j*.0015*curve*T.MathUtils.smoothstep(t,.4,1);point(lowerLash.geometry,j*41+ix,x,yl,skinFront(x,yl)+.008);
          const yc=upper+.014*curve+j*.0007*curve;point(crease.geometry,j*41+ix,x,yc,skinFront(x,yc)+.002);
        }
      }
      for(let i=0;i<=12;i++){
        const t=i/12,x=s*(.171+.030*t),y=.055+.018*open*(1-t)+.017*t;
        for(let j=0;j<2;j++){const yy=y+j*.007*(1-t);point(wing.geometry,j*13+i,x,yy,skinFront(x,yy)+.013);}
      }
      for(let k=0;k<2;k++)for(let i=0;i<=8;i++)for(let j=0;j<2;j++){
        const t=i/8,lidT=.88+k*.065,q=lidT*2-1,curve=Math.pow(Math.sin(Math.PI*lidT),.72);
        const x=s*(.107+q*.078+t*(.017-k*.004)),y=.044+q*.010+.036*curve*open+t*(.014-k*.002)+j*.0028*(1-t),z=skinFront(x,y)+.012+k*.0005;
        point(tips[k].geometry,j*9+i,x,y,z);
      }
      for(const m of [white,top,bottom,lashes,wing,crease,lowerLash,...tips])finish(m.geometry);
      // Expression brows follow the skull instead of rotating a displaced sticker.
      for(let i=0;i<=30;i++){
        const t=i/30,q=t*2-1,x=s*(.107+q*.069),inner=1-t;
        const y=.122+.013*Math.sin(Math.PI*t)+q*.004+browLift*.025+(sad?inner*.018:0)+browTilt*q*.013*s;
        for(let j=0;j<2;j++){const yy=y+j*(.003+.004*Math.sin(Math.PI*t));point(browMesh.geometry,j*31+i,x,yy,skinFront(x,yy)+.004);}
      }finish(browMesh.geometry);
      white.visible=open>.012;
    }
    const openness=clamp(mouthOpen+(surprised?.20:0),0,1),width=.041+smile*.008;
    for(let i=0;i<=32;i++){
      const t=i/32,q=t*2-1,x=q*width,curve=Math.pow(Math.sin(Math.PI*t),.7);
      const mid=-.119+(.003+smile*.010-(sad?.007:0))*q*q;
      const top=mid+.002*curve+openness*.009*curve,bottom=mid-(.001+openness*.033)*curve;
      for(let j=0;j<=8;j++){const y=bottom+(top-bottom)*j/8;point(face.mouth.geometry,j*33+i,x,y,skinFront(x,y)+.002);}
      for(let j=0;j<=2;j++){const y=bottom-j/2*.0035*curve;point(face.lip.geometry,j*33+i,x,y,skinFront(x,y)+.003);}
      for(let j=0;j<=1;j++){const cupid=.0015*gauss(q,0,.18)-.001*gauss(Math.abs(q),.30,.15),y=top+j*.0024*curve+cupid;point(upperLip.geometry,j*33+i,x,y,skinFront(x,y)+.003);}
    }
    for(const m of [face.mouth,face.lip,upperLip])finish(m.geometry);
    teeth.visible=openness>.15;
    for(let i=0;i<=28;i++)for(let j=0;j<=2;j++){
      const t=i/28,q=t*2-1,x=q*width*.85,curve=Math.pow(Math.sin(Math.PI*t),.7),y=-.117+smile*.008*q*q-j/2*Math.min(.008,openness*.018)*curve;
      point(teeth.geometry,j*29+i,x,y,skinFront(x,y)+.004);
    }finish(teeth.geometry);
  };
  face.setExpression();
  buildHair({head,joint,mesh,mats,ring,secondary,scalpFront:skinFront});
  return {face,secondary};
}
