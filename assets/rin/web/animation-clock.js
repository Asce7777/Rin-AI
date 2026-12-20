/* Keep animation time monotonic across independently scheduled Qt/RAF frames.
   Small transport jitter is corrected gradually, not as a backward pose step. */
export class AnimationClock {
  constructor(){this.action=null;this.time=0;this.target=0;this.received=0;this.last=0;}
  receive(frame,now){
    const elapsed=Math.max(0,Number(frame.elapsed)||0);
    if(frame.action!==this.action||Math.abs(elapsed-this.time)>.5){this.action=frame.action;this.time=elapsed;this.last=now;}
    this.target=elapsed;this.received=now;
  }
  sample(now){
    const dt=Math.max(0,Math.min(.08,(now-this.last)/1000));this.last=now;
    const desired=this.target+Math.max(0,(now-this.received)/1000);
    const correction=Math.max(-dt*.12,Math.min(dt*.12,(desired-this.time)*dt*3));
    this.time+=dt+correction;return this.time;
  }
}
