/* Geometry-free reference skeleton for the shared desktop choreography. */
import * as T from 'three';
export function buildMotionRig(colors={}) {
  const root=new T.Group(),joints={},bases=new Map();
  function joint(name,parent,p){const b=new T.Bone();b.name=name;b.position.fromArray(p);parent.add(b);joints[name]=b;bases.set(name,{position:b.position.clone(),rotation:b.quaternion.clone()});return b;}
  const hips=joint('Hips',root,[0,1.87,0]),spine=joint('Spine',hips,[0,.13,0]);
  const neck=joint('Neck',spine,[0,.87,0]),head=joint('Head',neck,[0,.34,0]);
  for(const [side,s] of [['L',-1],['R',1]]){
    const arm=joint('Shoulder'+side,spine,[s*.405,.71,0]),elbow=joint('Elbow'+side,arm,[s*.012,-.43,0]);
    const wrist=joint('Wrist'+side,elbow,[0,-.43,0]);
    for(let i=0;i<4;i++)joint('Finger'+side+i,wrist,[s*(i-1.5)*.027,-.134+Math.abs(i-1.5)*.007,.012]);
    const hip=joint('Hip'+side,hips,[s*.174,-.12,0]),knee=joint('Knee'+side,hip,[0,-.72,0]);
    joint('Ankle'+side,knee,[0,-.70,0]);
  }
  const instrument=joint('Instrument',root,[.72,2.65,-.06]),stars=new T.Group(),hearts=new T.Group();
  head.add(stars,hearts);
  const face={values:{},setExpression(value){this.values=value;}};
  return {root,joints,bases,hips,spine,neck,head,instrument,stars,hearts,face,palette:{...colors},mats:{glow:{emissiveIntensity:.45}}};
}
