// No network access. Preview and optional HDF5 use the same [y,x,z] indexing.
"use strict";
const DATA = JSON.parse(document.getElementById("copc").textContent);
const fullGrid = Array.from({length:3001}, (_,i)=>i);
const distance = k => k / 100;
const scale = c => c ? 1000 : 1; // nA → pA
const range200 = Array.from({length:200}, (_,i)=>i);
const lateral = range200.map(i=>i/10);

function unshuffle(b) {
  const count=b.length/4;
  const words=new Uint32Array(count);
  for (let i=0; i<count; i++)
    words[i]=b[i] | (b[count+i]<<8) | (b[2*count+i]<<16) | (b[3*count+i]<<24);
  return new Float32Array(words.buffer);
}

async function inflate(text) {
  const packed=Uint8Array.from(atob(text), c=>c.charCodeAt(0));
  const stream=new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

async function unpack(text) {
  const bytes=await inflate(text);
  if (bytes.length!==DATA.heights.length*200*200*4) throw Error("The embedded stack is incomplete.");
  return unshuffle(bytes);
}

class Preview {
  constructor(planes) { this.planes=planes; this.levels=DATA.heights; this.full=false; }
  plane(c,k) {
    const start=this.levels.indexOf(k)*40000;
    if (start<0) throw RangeError("Height not in preview");
    return this.planes[c].subarray(start,start+40000);
  }
  profile(c,x,y) {
    const key=(x===100 && y===100) ? "center" : (x===20 && y===20) ? "corner" : null;
    if (key) return {levels:fullGrid, values:DATA.channels[c][key]};
    return {levels:this.levels, values:this.levels.map((_,i)=>this.planes[c][40000*i+200*y+x])};
  }
  section(c,xz,fixed,levels) {
    return levels.map(k=>{
      const a=this.plane(c,k);
      return range200.map(i=>a[xz ? fixed*200+i : i*200+fixed]);
    });
  }
}

// A small LZF block decoder for this release's shuffled float32 chunks.
// The low five bits of a match token encode the high bits of a backward distance.
// Literal blocks and overlapping references are both allowed by the LZF format.
function decodeChunk(block) {
  const out=new Uint8Array(40*40*64*4);
  let src=0, dst=0;
  while (src<block.length) {
    const token=block[src++];
    if (token<32) {
      const n=token+1;
      if (src+n>block.length || dst+n>out.length) throw Error("Bad literal length");
      for (let j=0;j<n;j++) out[dst++]=block[src++];
    } else {
      let n=(token>>>5)+2;
      if (n===9) n+=block[src++];
      if (src>=block.length) throw Error("Truncated LZF block");
      const offset=1+(token%32)*256+block[src++];
      if (offset>dst || dst+n>out.length) throw Error("Bad LZF match");
      for (let j=0;j<n;j++,dst++) out[dst]=out[dst-offset];
    }
  }
  if (dst!==out.length) throw Error("Unexpected chunk size");
  return unshuffle(out);
}

// Only the exact file used by the exporter can use these physical byte offsets.
// Keep compressed bytes and an LRU of at most 128 decoded blocks (~50 MiB).
class Original {
  constructor(bytes) { this.bytes=bytes; this.cache=new Map(); this.full=true; this.levels=fullGrid; }
  static async open(file) {
    if (file.size!==DATA.size) throw Error("Wrong file size. Choose the original "+DATA.file+".");
    if (!globalThis.crypto?.subtle) throw Error("Use a current browser with local SHA-256 support.");
    const buf=await file.arrayBuffer();
    const digest=new Uint8Array(await crypto.subtle.digest("SHA-256",buf));
    const hash=Array.from(digest,b=>b.toString(16).padStart(2,"0")).join("");
    if (hash!==DATA.hash) throw Error("SHA-256 mismatch. Only the original Zenodo release is supported.");
    return new Original(new Uint8Array(buf));
  }
  tile(c,tx,ty,tz) {
    const slot=(ty*5+tx)*47+tz, id=c*1175+slot;
    let floats=this.cache.get(id);
    if (floats) this.cache.delete(id);
    else {
      const [offset,count]=DATA.channels[c].chunks[slot];
      floats=decodeChunk(this.bytes.subarray(offset,offset+count));
      if (this.cache.size>=128) this.cache.delete(this.cache.keys().next().value);
    }
    this.cache.set(id,floats);
    return floats;
  }
  plane(c,k) {
    const plane=new Float32Array(40000);
    for (let ty=0;ty<5;ty++) for (let tx=0;tx<5;tx++) {
      const a=this.tile(c,tx,ty,k>>6);
      for (let row=0;row<40;row++) {
        const first=(ty*40+row)*200+tx*40;
        for (let i=0;i<40;i++) plane[first+i]=a[(row*40+i)*64+(k%64)];
      }
    }
    return plane;
  }
  profile(c,x,y) {
    const values=new Float32Array(3001), at=((y%40)*40+(x%40))*64;
    for (let k=0;k<3001;k+=64) {
      const a=this.tile(c,Math.floor(x/40),Math.floor(y/40),k>>6);
      values.set(a.subarray(at,at+Math.min(64,3001-k)),k);
    }
    return {levels:fullGrid, values};
  }
  section(c,xz,fixed,levels) {
    const f=Math.floor(fixed/40), r=fixed%40;
    return levels.map(k=>{
      const row=new Array(200);
      for (let t=0;t<5;t++) {
        const a=this.tile(c,xz?t:f,xz?f:t,k>>6);
        for (let j=0;j<40;j++) row[t*40+j]=a[(xz ? r*40+j : j*40+r)*64+(k%64)];
      }
      return row;
    });
  }
}
