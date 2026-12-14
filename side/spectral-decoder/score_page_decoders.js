const fs=require('fs');
const html=fs.readFileSync(process.argv[2],'utf8');
const script=html.slice(html.indexOf('<script>')+8);
const core=script.slice(0,script.indexOf('// ---- joining slices'));
const C=new Function(core.replace('"use strict";','')+';return {analyse};')();
function load(name){const meta=JSON.parse(fs.readFileSync('./sets/'+name+'.json'));const buf=fs.readFileSync('./sets/'+name+'.f32');const all=new Float32Array(buf.buffer,buf.byteOffset,buf.length/4);
  return meta.items.map((it,i)=>({...it,audio:Float64Array.from(all.subarray(i*meta.samples_each,(i+1)*meta.samples_each)),rate:meta.rate}));}
function score(items,detector,ratio){const rows={};let t0=Date.now(),slices=0;
  for(const it of items){const r=C.analyse(it.audio,it.rate,6,detector,ratio);slices+=r.counts.length;const mid=r.pitches[Math.floor(r.pitches.length/2)];
    const row=rows[it.kind]||(rows[it.kind]={n:0,count:0,hit:0,total:0});row.n++;row.count+=r.sustained===it.f0.length;
    for(const t of it.f0){row.total++;row.hit+=mid.some(f=>Math.abs(1200*Math.log2(f/t))<=50);}}
  rows.ms_per_slice=((Date.now()-t0)/slices).toFixed(2);return rows;}
const fmt=r=>Object.entries(r).map(([k,v])=>typeof v==='object'?`${k}: count ${v.count}/${v.n}, pitches ${v.hit}/${v.total}`:`${k} ${v}`).join(' | ');
const dev=load('dev'),test=load('test');const grid=[0.3,0.4,0.5,0.6,0.7,0.8,0.9];const chosen={};
for(const d of ['synthesis','learned']){const tot={};for(const g of grid){const r=score(dev,d,g);tot[g]=['1','2','3','octave'].reduce((a,k)=>a+r[k].count,0);}
  chosen[d]=grid.reduce((a,g)=>tot[g]>tot[a]?g:a,grid[0]);console.log(d,'dev count-right by ratio',JSON.stringify(tot),'chosen',chosen[d]);}
console.log('TEST counter  :',fmt(score(test,'counter')));
for(const d of ['synthesis','learned'])console.log('TEST',d,chosen[d],':',fmt(score(test,d,chosen[d])));
