const fs=require('fs');
const html=fs.readFileSync(process.argv[2],'utf8');
const C=new Function(html.match(/<script id="core">([\s\S]*?)<\/script>/)[1]+';return {trackPitch,analysePitch,synthVoice,gridSpectrum,besselJ1,pullFromR,rng};')();
console.log('J1(1)',C.besselJ1(1).toFixed(4),'J1(1.84)',C.besselJ1(1.84).toFixed(4),'pull(0.44)',C.pullFromR(0.4401).toFixed(3));
// direct check of the quantizer theory: uniform x through S_a, grid D
const r=C.rng(5);
for(const [D,a] of [[100,0],[100,0.5],[100,1],[61.8,0.7]]){
  const cents=[];for(let u=0;u<60;u++){const base=-2600+900*r();for(let j=0;j<25;j++){const x=base+ (r()-0.5)*30;cents.push(x-a*(D/(2*Math.PI))*Math.sin(2*Math.PI*x/D));}cents.push(null);}
  const g=C.gridSpectrum(cents,1);console.log('theory D',D,'a',a,'->',g.status,g.found?'FOUND':'none','bestD',g.bestDelta.toFixed(1),'R',g.bestR.toFixed(3),'expect J1',C.besselJ1(a).toFixed(3),'pull',g.pull.toFixed(2),'p',g.p.toFixed(3));
}
const seeds=[1,2,3,4,5,6,7,8];
for(const kind of ['speech','free','vibrato','straight'])for(const retune of [null,0,30]){
  const out=[];let found=0,n=0;
  for(const s of seeds){const res=C.analysePitch(C.trackPitch(C.synthVoice(kind,retune,s,8,24000),24000));const g=res.grid;
    if(g.status==='ok'){n++;if(g.found)found++;out.push((g.found?'F':'-')+g.bestDelta.toFixed(0)+'/'+g.bestR.toFixed(2)+'/p'+g.p.toFixed(2)+'/'+res.verdict[0]);}else out.push(g.status);}
  console.log(kind,'retune',retune,'grid found',found+'/'+n,'|',out.join(' '));
}
