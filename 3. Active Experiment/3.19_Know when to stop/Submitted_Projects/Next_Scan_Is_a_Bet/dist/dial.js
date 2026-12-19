import * as T from './vendor/three.module.js';
export async function mountDial(canvas){
 let gl,svg=false;
 try { gl=new T.WebGLRenderer({canvas,alpha:true,antialias:true,powerPreference:'low-power'}); }
 catch (_) {
   const {SVGRenderer}=await import('./vendor/SVGRenderer.js');
   gl=new SVGRenderer(); svg=true; canvas.hidden=true;
   gl.domElement.setAttribute('aria-hidden','true');canvas.parentElement.append(gl.domElement);
 }
 canvas.parentElement.querySelector('.cssdial').hidden=true;
 canvas.parentElement.dataset.renderer=svg?'three-svg':'three-webgl';
 if(!svg){gl.setPixelRatio(Math.min(devicePixelRatio,2));gl.setSize(172,146,false);gl.setClearColor(0,0);
   gl.outputColorSpace=T.SRGBColorSpace;gl.toneMapping=T.ACESFilmicToneMapping;gl.toneMappingExposure=1.3;
 } else {gl.setSize(172,146);gl.setClearColor(new T.Color(0x16272e));gl.setQuality('low');}
 const stage=new T.Scene(), camera=new T.OrthographicCamera(-1.47,1.47,1.25,-1.25,.1,40);
 camera.position.set(0,0,8);camera.lookAt(0,0,0);
 stage.add(new T.HemisphereLight(0xe4ffff,0x53646f,2.3));
 const key=new T.DirectionalLight(0xffe9d3,4.6);key.position.set(-2,4,5);stage.add(key);
 const rim=new T.DirectionalLight(0x8fc9d9,2.2);rim.position.set(4,-1,2);stage.add(rim);
 const assembly=new T.Group();assembly.rotation.x=-.18;stage.add(assembly);
 const body=new T.Group();assembly.add(body);
 const mat=(color,metalness=.4,roughness=.42)=>svg?new T.MeshLambertMaterial({color}):new T.MeshStandardMaterial({color,metalness,roughness});
 function disc(parent,r,h,z,m){const mesh=new T.Mesh(new T.CylinderGeometry(r,r,h,svg?30:64,1),m);mesh.rotation.x=Math.PI/2;mesh.position.z=z;parent.add(mesh);}
 function torus(parent,r,t,z,m){const a=new T.Mesh(new T.TorusGeometry(r,t,svg?5:10,svg?32:80),m);a.position.z=z;parent.add(a);}
 disc(assembly,1.02,.10,-.10,mat(0x293b42));torus(assembly,1.01,.015,-.02,mat(0x738d91));
 disc(body,.80,.26,.06,mat(0x26373c));disc(body,.73,.06,.215,mat(0x425966));
 torus(body,.715,.014,.248,mat(0xa1b2ac,.25,.35));
 const grip=mat(0x61777e,.26,.48);
 for(let j=0;j<(svg?26:44);j++){const a=j*Math.PI*2/(svg?26:44);const m=new T.Mesh(new T.BoxGeometry(.035,.076,.18),grip);m.position.set(.762*Math.sin(a),.762*Math.cos(a),.04);m.rotation.z=-a;body.add(m);}
 const tick=new T.Mesh(new T.BoxGeometry(.075,.255,.038),new T.MeshBasicMaterial({color:0xffa260}));tick.position.set(0,.51,.258);body.add(tick);
 for(let j=0;j<=20;j++){const a=(-125+j*12.5)*Math.PI/180;const emph=j%5===0;const m=new T.Mesh(new T.BoxGeometry(emph?.027:.013,emph?.095:.058,.015),new T.MeshBasicMaterial({color:emph?0xedb58e:0x71858a}));m.position.set(1.14*Math.sin(a),1.14*Math.cos(a),.02);m.rotation.z=-a;assembly.add(m);}
 let current=0,target=0,raf=0;
 function run(){current+=(target-current)*.24;body.rotation.z=current;gl.render(stage,camera);
 if(Math.abs(target-current)>.001){raf=requestAnimationFrame(run)}else{current=target;raf=0}}
 return degrees=>{target=-degrees*Math.PI/180;if(!raf)raf=requestAnimationFrame(run)};
}
