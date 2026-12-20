/* Continuous distance-driven cadence. Position packets establish phase;
   velocity advances between packets, avoiding repeated/stepped leg poses. */
export class GaitClock {
  constructor(){this.reset();}
  reset(){this.x=null;this.age=0;this.target=0;this.phase=0;this.speed=0;this.error=0;}
  sample(state,dt,coefficient,fallback){
    if(state.travelling===false){this.reset();return fallback;}
    if(!Array.isArray(state.position))return fallback;
    const x=state.position[0],height=state.bodyHeight||440;
    this.age+=dt;
    let wanted=Number.isFinite(state.velocity?.[0])?Math.abs(state.velocity[0]):this.speed;
    if(this.x!==null){
      const travel=Math.abs(x-this.x);
      if(travel>=height*.30){this.target=this.phase;this.error=0;this.age=0;}
      else if(travel>1e-8){this.target+=travel*coefficient;if(!Number.isFinite(state.velocity?.[0]))wanted=travel/Math.max(dt,this.age);this.age=0;}
    }
    this.x=x;
    if(!Number.isFinite(state.velocity?.[0])&&this.age>.15)wanted=0;
    this.speed+=(wanted-this.speed)*(1-Math.exp(-dt/.06));
    const rate=this.speed*coefficient;
    this.error+=(this.target-this.phase-this.error)*(1-Math.exp(-dt/.20));
    const correction=Math.max(-rate*.15,Math.min(rate*.15,this.error*3));
    this.phase+=Math.max(0,rate+correction)*dt;
    return ((this.phase%1)+1)%1;
  }
}
