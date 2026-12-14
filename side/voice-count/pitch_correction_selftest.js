const fs=require('fs');
const html=fs.readFileSync(process.argv[2],'utf8');
const code=html.match(/<script id="core">([\s\S]*?)<\/script>/)[1];
const C=new Function(code+';return {trackPitch,analysePitch,synthVoice};')();
// tracker accuracy on steady tones
for(const [f,rate] of [[98,48000],[146.83,44100],[220,48000],[311.13,22050]]){
  const x=new Float32Array(rate*3);for(let i=0;i<x.length;i++){let v=0;for(let h=1;h<=10;h++)v+=Math.sin(2*Math.PI*h*f*i/rate)/h;x[i]=v*0.1;}
  const tr=C.trackPitch(x,rate);const c=tr.hz.filter(v=>v>0).map(v=>1200*Math.log2(v/f));
  const m=c.reduce((a,b)=>a+b,0)/c.length,sd=Math.sqrt(c.reduce((a,b)=>a+(b-m)*(b-m),0)/c.length);
  console.log('tone',f,'rate',rate,'bias',m.toFixed(2),'sd',sd.toFixed(2),'frames',c.length+'/'+tr.hz.length);
}
const seeds=[1,2,3,4,5,6];
for(const rate of [24000,48000])for(const kind of ['speech','vibrato','straight'])for(const retune of [null,0,30]){
  const out=[];
  for(const s of (rate===48000?seeds.slice(0,2):seeds)){
    const r=C.analysePitch(C.trackPitch(C.synthVoice(kind,retune,s,8,rate),rate));
    out.push(r.verdict+' near='+r.nearShare.toFixed(2)+' wob='+(r.wobble===null?'-':r.wobble.toFixed(1))+' holds='+r.holds.length);
  }
  console.log(rate,kind,'retune',retune,'\n   '+out.join('\n   '));
}
// silence and noise
const z=new Float32Array(24000*5);console.log('silence',C.analysePitch(C.trackPitch(z,24000)).verdict);
for(let i=0;i<z.length;i++)z[i]=Math.random()-0.5;console.log('noise',C.analysePitch(C.trackPitch(z,24000)).verdict);
