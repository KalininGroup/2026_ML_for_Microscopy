// Pruebas reproducibles. Ninguna de estas superficies es una medición experimental.
export const SAMPLES = ['grains', 'lattice', 'terraces'];
export function synthetic(name) {
  let rng = 127;
  const random = () => ((rng = (Math.imul(1664525,rng)+1013904223)>>>0)/4294967296);
  const grains = Array.from({length:140},()=>[random()*300-22,random()*300-22,0.35+random()*0.55]);
  return Float64Array.from({length:65536},(_,i)=>{
    const y = i >> 8, x = i & 255;
    const u = x+2*Math.sin(y/12)+Math.sin((x+y)/11);
    const v = y+1.3*Math.sin(x/10);
    let val;
    if (name === 'grains') {
      let near=Infinity, next=Infinity, color=0;
      for (const [a,b,tone] of grains) {
        const d=(a-u)**2+(b-v)**2;
        if (d<near) {next=near;near=d;color=tone;}
        else if (d<next) next=d;
      }
      val=0.08+color*Math.tanh((Math.sqrt(next)-Math.sqrt(near))/3.6);
    } else if (name==='lattice') {
      const a=(x+1.1*Math.sin(y/27))*Math.PI/6, b=y*Math.PI/6;
      val=0.08+0.87*Math.exp(0.8*(Math.cos(a)+2*Math.cos(a/2)*Math.cos(b*Math.sqrt(3)/2)-3));
    } else {
      const h=(u+v*0.4)/23+0.65*Math.sin(v/20);
      val=0.12+0.043*Math.floor(h)+0.18*Math.exp(-90*(h-Math.round(h))**2);
    }
    return Math.round(255*Math.max(0,Math.min(1,val+0.04*(random()-0.5))));
  });
}
export function pack(values) {
  const bytes=Buffer.alloc(values.length*8);
  for(let i=0;i<values.length;i++) bytes.writeDoubleLE(values[i],8*i);
  return bytes;
}
export function unpack(bytes) {
  if(bytes.length!==524288) throw new Error('Matriz dañada.');
  return Float64Array.from({length:65536},(_,i)=>bytes.readDoubleLE(8*i));
}
export function limits(a) {
  let lo=Infinity, hi=-Infinity;
  for(const v of a) if(Number.isFinite(v)){lo=Math.min(lo,v);hi=Math.max(hi,v);}
  return [lo,hi];
}
export const hide=(a,m)=>a.map((v,i)=>m[i]?NaN:v);
