/* Pure timing regression, including delayed/repeated desktop packets. */
const fs=require('node:fs'),assert=require('node:assert/strict');
(async()=>{
  const source=fs.readFileSync('assets/rin/web/gait-clock.js','utf8');
  const {GaitClock}=await import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'));
  const coefficient=.62*4.1/(440*.8*Math.sin(Math.PI*.42)),clock=new GaitClock(),steps=[];
  let prior=0,position=0,lastPacket=0;
  for(let i=0;i<1200;i++){
    // Uneven 20-30Hz packets rendered continuously at 60Hz.
    if(i%7===0||i%7===3){position=i*3;lastPacket=i;}
    const phase=clock.sample({position:[position,900],velocity:[180,0],bodyHeight:440},1/60,coefficient,0);
    const delta=(phase-prior+1)%1;if(i>240)steps.push(delta);prior=phase;
    assert(Number.isFinite(phase)&&phase>=0&&phase<1);
  }
  const mean=steps.reduce((a,b)=>a+b,0)/steps.length,variation=Math.sqrt(steps.reduce((a,b)=>a+(b-mean)**2,0)/steps.length)/mean;
  assert(steps.every(x=>x>0),'Gait froze between packets');assert(variation<.025,'Cadence jitters with packet arrivals');
  assert(Math.abs(mean-180/60*coefficient)<.0001,'Cadence lost distance synchronization');
  const before=clock.phase;clock.sample({position:[9000,900],velocity:[0,0],bodyHeight:440},1/60,coefficient,0);assert(clock.phase-before<.04,'Teleport advanced gait by a large step');
  clock.reset();assert.equal(clock.sample({elapsed:1},1/60,coefficient,.3),.3);
  assert.equal(clock.sample({position:[900,900],velocity:[0,0],travelling:false},1/60,coefficient,.6),.6,'Stationary preview must still animate');
  const report={ok:true,frames:1200,packet_rate_hz:'20–30',render_rate_hz:60,cadence_variation_percent:variation*100,mean_phase_step:mean,expected_phase_step:180/60*coefficient};
  fs.writeFileSync('docs/rin-v4-gait-clock-check.json',JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify(report));
})().catch(e=>{console.error(e);process.exitCode=1;});
